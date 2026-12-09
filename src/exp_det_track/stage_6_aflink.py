# src/exp_det_track/stage_6_aflink.py

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (
    AFLINK_ENABLED,
    AFLINK_MAX_GAP_FRAMES,
    AFLINK_MAX_DIST_PX,
    AFLINK_SCORE_THRESH,
    NEG_GRAPH_ENABLED,
    NEG_GRAPH_MIN_OVERLAP,
    PIPELINE_FORCE_RERUN,
    REID_APP_CONSUMER_ENABLED,
    JERSEY_MODE,
    REID_APP_SIM_FLOOR,
    REID_APP_UNMASKED_FALLBACK,
    REID_APP_UNMASKED_FLOOR,
    REID_APP_EMBED_BACKEND,
    REID_BACKEND_WEIGHT,
    REID_WEIGHT_REGISTRY,
    REID_BPBREID_OCCDUKE8_PATH,
    AFLINK_APP_LEAD_ENABLED,
    AFLINK_APP_STAB_GATE_PX,
    AFLINK_APP_MAX_GAP_FRAMES,
    REID_CROP_GATE_ENABLED,
    REID_CROP_GATE_MIN_KEPT,
    REID_EMBED_MODE,
    STAGE5_SPLIT_ENABLED,
    SPLIT_RESTITCH_ENABLED,
    SPLIT_RESTITCH_FLOOR,
    SPLIT_RESTITCH_MAX_GAP,
    STAGE6_MULTICUT_ENABLED,
    MULTICUT_FLOOR,
    AFLINK_GEOM_REQUIRE_APP,
    LEVER_LOG_ENABLED,
    LEVER_LOG_FILENAME,
    SWIN6_RELINK_ENABLED,
    SWIN6_RELINK_MAX_GAP,
    SWIN6_RELINK_MAX_SPEED,
    SWIN6_RELINK_SIM_THRESH,
    SWIN6_RELINK_MIN_APP_COUNT,
    SWIN6_RELINK_W_APP,
    SWIN6_RELINK_W_SPATIAL,
    SWIN6_RELINK_W_TEMPORAL,
    SWIN6_QUALITY_GATED_ENABLED,
    SWIN6_QUALITY_MIN_THRESH,
    SWIN6_QUALITY_FLOOR,
    SWIN6_QUALITY_W_PART,
    SWIN6_QUALITY_W_SCALE,
    SWIN6_QUALITY_W_CONF,
    SWIN6_QUALITY_W_VOL,
    SWIN6_QUALITY_H_MIN_THRESH,
    SWIN6_QUALITY_H_TARGET,
    SWIN6_QUALITY_VOL_SAT,
)
from src.exp_det_track.utils import (
    pipeline_logger,
    get_checkpoint_dir,
    validate_schema,
)
from src.exp_det_track.postprocess.aflink import run_aflink, run_aflink_appearance_lead
from src.exp_det_track.postprocess.multicut import run_multicut_merge
from src.exp_det_track.postprocess.swin6_relink import swin6_offline_relink
from src.exp_det_track.postprocess.lineage import (
    LINEAGE_SCHEMA_VERSION,
    LineageArtifactRef,
    STAGE_6_LINEAGE_FILENAME,
    Stage6ComponentRecord,
    Stage6EdgeRecord,
    Stage6LineageManifest,
    assert_unique_track_frame,
    atomic_write_json,
    compute_file_sha256,
    resolve_job_id_from_dir,
)
from src.exp_det_track.postprocess.reid_appearance import (
    build_track_appearance,
    load_embeddings,
    load_crop_gate,
)

_log = pipeline_logger(__name__)

STAGE_INPUT_FILENAME  = "stage_5_tracks_merged.parquet"
# Stage 5c (Phase-1 #2) purity split writes this between Stage-5 and Stage-6. When STAGE5_SPLIT_ENABLED and
# the file exists, Stage 6 reads it INSTEAD of stage_5 so the connector re-stitches pure fragments and the
# neg-graph is rebuilt on pure tracklets. Same schema as stage_5 (split only relabels track_id). When the
# split is OFF (or the file is absent) Stage 6 reads stage_5 exactly as before => byte-identical.
STAGE_5C_FILENAME     = "stage_5c_tracks_split.parquet"
STAGE_OUTPUT_FILENAME = "stage_6_tracks_stitched.parquet"
# §4b appearance consumer reads the standard Stage-2b output (same experiment dir). To make it arm E,
# the pipeline must have run Stage 2b with REID_BACKEND=bpbreid_occduke8 (8-part). Filename is the
# single source in stage_2b_embed.STAGE_OUTPUT_FILENAME; duplicated here to avoid importing that
# torch-heavy module at Stage 6.
STAGE_2B_FILENAME = "stage_2b_embeddings.parquet"
# G2 (REID_EMBED_MODE=sampled): the Stage-5b tracklet-sampled producer emits this instead. Same per-crop
# schema (frame_id/det_idx/embedding/part_visibility/embed_valid) so load_embeddings is byte-identical;
# only fewer rows (K sampled crops per track). REID_EMBED_MODE="all" (default) reads STAGE_2B_FILENAME =>
# the appearance path is byte-identical to a pre-G2 build.
STAGE_5B_FILENAME = "stage_5b_embeddings.parquet"



def run(
    exp_id: Optional[str] = None,
    force_rerun: Optional[bool] = None,
    aflink_enabled: Optional[bool] = None,
    max_gap: Optional[int] = None,
    max_dist_px: Optional[float] = None,
    score_thresh: Optional[float] = None,
    swin6_relink_enabled: Optional[bool] = None,
    quality_gated: Optional[bool] = None,
    quality_min_thresh: Optional[float] = None,
    quality_floor: Optional[float] = None,
    diagnostics_out: Optional[List[Any]] = None,
) -> Path:
    # --- Resolve parameters (CLI args > config defaults) ---
    _swin6_relink = swin6_relink_enabled if swin6_relink_enabled is not None else SWIN6_RELINK_ENABLED
    _quality_gated = quality_gated if quality_gated is not None else SWIN6_QUALITY_GATED_ENABLED
    _q_min_thresh = quality_min_thresh if quality_min_thresh is not None else SWIN6_QUALITY_MIN_THRESH
    _q_floor = quality_floor if quality_floor is not None else SWIN6_QUALITY_FLOOR
    _enabled     = aflink_enabled if aflink_enabled is not None else AFLINK_ENABLED
    _max_gap     = max_gap        if max_gap        is not None else AFLINK_MAX_GAP_FRAMES
    _max_dist    = max_dist_px    if max_dist_px    is not None else float(AFLINK_MAX_DIST_PX)
    _score       = score_thresh   if score_thresh   is not None else AFLINK_SCORE_THRESH

    ckpt_dir  = get_checkpoint_dir(exp_id)
    # Input resolution: prefer the Stage-5c purity-split output when the split is enabled AND it exists;
    # otherwise read Stage-5 unchanged (byte-identical to a pre-5c build).
    _split_path = ckpt_dir / STAGE_5C_FILENAME
    if STAGE5_SPLIT_ENABLED and _split_path.exists():
        in_path = _split_path
        _log.info("[Stage 6] Reading Stage-5c split output (STAGE5_SPLIT_ENABLED): %s", in_path.name)
    else:
        in_path = ckpt_dir / STAGE_INPUT_FILENAME
    out_path  = ckpt_dir / STAGE_OUTPUT_FILENAME

    # --- Checkpoint skip logic ---
    should_force = force_rerun if force_rerun is not None else PIPELINE_FORCE_RERUN
    if out_path.exists() and not should_force:
        _log.info(
            "[Stage 6] Checkpoint found -- skipping AFLink. Delete %s to re-run.",
            out_path,
        )
        return out_path

    # --- Input validation ---
    if not in_path.exists():
        raise FileNotFoundError(
            f"[Stage 6] Stage 5 output not found: {in_path}. "
            "Run stage_5_merge_tracks.py first."
        )

    _log.info("[Stage 6] Starting Stage 6 offline tracklet association pass.")
    _log.info(
        "[Stage 6] Config: SWIN6_RELINK_ENABLED=%s  AFLINK_ENABLED=%s  max_gap=%d  max_dist_px=%.1f  score_thresh=%.2f",
        _swin6_relink, _enabled, _max_gap, _max_dist, _score,
    )
    _log.info(
        "[Stage 6] Config: NEG_GRAPH_ENABLED=%s  NEG_GRAPH_MIN_OVERLAP=%d (§4a veto)",
        NEG_GRAPH_ENABLED, NEG_GRAPH_MIN_OVERLAP,
    )
    _log.info(
        "[Stage 6] Config: REID_APP_CONSUMER_ENABLED=%s  JERSEY_MODE=%s  "
        "REID_APP_SIM_FLOOR=%.4f (§4b arm-E appearance)",
        REID_APP_CONSUMER_ENABLED, JERSEY_MODE, REID_APP_SIM_FLOOR,
    )
    _log.info(
        "[Stage 6] Config: AFLINK_APP_LEAD_ENABLED=%s  AFLINK_APP_STAB_GATE_PX=%.1f  "
        "AFLINK_APP_MAX_GAP_FRAMES=%d (G1 arm-4b appearance-led connector)",
        AFLINK_APP_LEAD_ENABLED, AFLINK_APP_STAB_GATE_PX, AFLINK_APP_MAX_GAP_FRAMES,
    )
    _log.info(
        "[Stage 6] Config: AFLINK_GEOM_REQUIRE_APP=%s (Lever-2: refuse blind geometric merges)",
        AFLINK_GEOM_REQUIRE_APP,
    )
    t_start = time.perf_counter()

    # --- Load stage 5 output ---
    in_df = pd.read_parquet(in_path)
    assert_unique_track_frame(in_df, "Stage 6 Input (Stage 5)")

    n_input_tracks = in_df["track_id"].nunique()
    in_track_ids = sorted(int(t) for t in in_df["track_id"].unique().tolist())
    composed_id_map: Dict[int, int] = {tid: tid for tid in in_track_ids}
    methods_applied: List[str] = []
    edges_accepted_raw: List[Dict[str, Any]] = []
    edges_rejected_raw: List[Dict[str, Any]] = []
    _app_enabled = False
    _app_lead_enabled = False
    _multicut_enabled = False
    _part_vis_all_zero_warning = False

    _log.info(
        "[Stage 6] Loaded stage 5: %d rows, %d unique tracks",
        len(in_df), n_input_tracks,
    )

    if _swin6_relink:
        _log.info("[Stage 6] Combination 3: Swin6 offline tracklet re-linking ENABLED.")
        emb_by_key = None
        crop_gate_by_key = None
        emb_path = ckpt_dir / (STAGE_5B_FILENAME if REID_EMBED_MODE == "sampled" else STAGE_2B_FILENAME)
        if emb_path.exists():
            emb_df = pd.read_parquet(emb_path)
            emb_by_key = load_embeddings(emb_df)
            if "part_visibility" in emb_df.columns and "embed_valid" in emb_df.columns:
                valid_pv = emb_df.loc[emb_df["embed_valid"].astype(bool), "part_visibility"]
                if len(valid_pv) > 0:
                    _part_vis_all_zero_warning = bool(
                        all(float(np.asarray(v, dtype=np.float32).sum()) <= 0.0 for v in valid_pv.iloc[: min(100, len(valid_pv))])
                    )
                    if _part_vis_all_zero_warning:
                        _log.warning(
                            "[Stage 6][APP] Swin6 part_visibility vectors are all zeros on sampled valid rows; "
                            "visibility masks cannot weight body parts (unmasked fallback behavior applies if enabled)."
                        )
            if REID_CROP_GATE_ENABLED:
                crop_gate_by_key = load_crop_gate(emb_df)
            _log.info("[Stage 6][SWIN6-RELINK] Loaded %d embeddings from %s", len(emb_by_key), emb_path.name)
        else:
            _log.warning("[Stage 6][SWIN6-RELINK] Embeddings not found at %s. Running without appearance evidence.", emb_path)

        out_df, stats = swin6_offline_relink(
            df=in_df,
            emb_by_key=emb_by_key,
            enabled=True,
            max_gap=SWIN6_RELINK_MAX_GAP,
            max_speed=SWIN6_RELINK_MAX_SPEED,
            sim_thresh=SWIN6_RELINK_SIM_THRESH,
            min_app_count=SWIN6_RELINK_MIN_APP_COUNT,
            w_app=SWIN6_RELINK_W_APP,
            w_spatial=SWIN6_RELINK_W_SPATIAL,
            w_temporal=SWIN6_RELINK_W_TEMPORAL,
            crop_gate=crop_gate_by_key,
            quality_gated=_quality_gated,
            quality_min_thresh=_q_min_thresh,
            quality_floor=_q_floor,
            quality_w_part=SWIN6_QUALITY_W_PART,
            quality_w_scale=SWIN6_QUALITY_W_SCALE,
            quality_w_conf=SWIN6_QUALITY_W_CONF,
            quality_w_vol=SWIN6_QUALITY_W_VOL,
            quality_h_min_thresh=SWIN6_QUALITY_H_MIN_THRESH,
            quality_h_target=SWIN6_QUALITY_H_TARGET,
            quality_vol_sat=SWIN6_QUALITY_VOL_SAT,
            diagnostics_out=diagnostics_out,
            log=_log,
        )
        methods_applied.append("swin6_offline_relink")
        if len(out_df) == len(in_df):
            # Reconstruct exact Stage 5 -> Stage 6 relabel via composite key mapping
            key_to_out = {
                (int(f), int(d)): int(t)
                for f, d, t in zip(out_df["frame_id"], out_df["src_det_idx"], out_df["track_id"])
            }
            for old_t, f, d in zip(in_df["track_id"], in_df["frame_id"], in_df["src_det_idx"]):
                composed_id_map[int(old_t)] = key_to_out.get((int(f), int(d)), int(old_t))
    elif not _enabled:
        _log.warning(
            "[WARNING] AFLINK_ENABLED=false and SWIN6_RELINK_ENABLED=false — stitching skipped. "
            "Copying stage 5 output unchanged to stage 6 path."
        )
        out_df = in_df.copy()
        methods_applied.append("passthrough_disabled")
        stats = {
            "n_tracks_before": n_input_tracks,
            "n_candidates"   : 0,
            "n_accepted"     : 0,
            "n_tracks_after" : n_input_tracks,
            "n_app_vetoed"   : 0,
        }
    else:
        # --- appearance consumer resolution (default-off ⇒ motion-only, byte-identical) ---
        # Two distinct appearance paths share this Stage-6 call site (see config §4b / G1):
        #   * §4b VETO consumer (REID_APP_CONSUMER_ENABLED / V1)  -> passed INTO run_aflink; blocks bad
        #     geometric stitches (ranking tiebreak + absolute floor-gate).
        #   * G1 arm-4b PROPOSER (AFLINK_APP_LEAD_ENABLED)        -> an ADDITIVE pass AFTER run_aflink;
        #     appearance proposes stitches geometry structurally cannot score (X1).
        # Both are gated on BOTH their flag AND the casual domain: in JERSEY_MODE appearance is at chance
        # for same-kit teammates (session-24), so each force-disables even if its flag is on.
        _app_enabled      = REID_APP_CONSUMER_ENABLED and not JERSEY_MODE   # §4b VETO consumer (V1)
        _app_lead_enabled = AFLINK_APP_LEAD_ENABLED   and not JERSEY_MODE   # G1 arm-4b PROPOSER
        _multicut_enabled = STAGE6_MULTICUT_ENABLED   and not JERSEY_MODE   # WS-merge constrained multicut
        _track_app = None
        if REID_APP_CONSUMER_ENABLED and JERSEY_MODE:
            _log.warning(
                "[Stage 6][APP] REID_APP_CONSUMER_ENABLED=true but JERSEY_MODE=true -> arm-E "
                "appearance FORCE-DISABLED (at chance for same-jersey teammates). Motion-only."
            )
        if AFLINK_APP_LEAD_ENABLED and JERSEY_MODE:
            _log.warning(
                "[Stage 6][APP-LEAD] AFLINK_APP_LEAD_ENABLED=true but JERSEY_MODE=true -> arm-4b "
                "appearance-led connector FORCE-DISABLED (same-kit at chance, session-24). Motion-only."
            )
        if STAGE6_MULTICUT_ENABLED and JERSEY_MODE:
            _log.warning(
                "[Stage 6][MULTICUT] STAGE6_MULTICUT_ENABLED=true but JERSEY_MODE=true -> WS-merge "
                "multicut FORCE-DISABLED (same-kit appearance at chance, session-24). No merge pass."
            )

        # Shared arm-E embedding load: read the Stage-2b parquet ONCE if EITHER appearance path is on
        # (no second model load — Stage 2b already produced the embeddings). Both the V1 veto and the G1
        # proposer consume this same emb_by_key.
        emb_by_key = None
        crop_gate_by_key = None   # G1 crop-gate map; stays None unless REID_CROP_GATE_ENABLED + columns present
        if _app_enabled or _app_lead_enabled or _multicut_enabled:
            # (B9 / LG1) Loud license guard: the default arm-E backend (bpbreid_occduke8) resolves to the
            # Occluded-Duke checkpoint, which is CC BY-NC-SA 4.0 (repo-B D002). Warn on ANY appearance-ON run
            # whose arm-E weight is that non-commercial checkpoint. Production-ON is FORBIDDEN until the #8
            # retrain replaces it (LG1). This is config-driven — the embeddings parquet does not record the
            # producing checkpoint, so we resolve the intended arm-E backend's registered weight path.
            _armE_key  = REID_BACKEND_WEIGHT.get(REID_APP_EMBED_BACKEND, REID_APP_EMBED_BACKEND)
            _armE_ckpt = REID_WEIGHT_REGISTRY.get(_armE_key, {}).get("path", "")
            if Path(_armE_ckpt).name == Path(REID_BPBREID_OCCDUKE8_PATH).name:
                _log.warning(
                    "[Stage 6][APP][LG1] NON-COMMERCIAL WEIGHTS (CC BY-NC-SA 4.0) — evaluation only; "
                    "not for production. arm-E backend=%s -> %s. Production-ON forbidden until the #8 "
                    "in-domain retrain replaces this checkpoint.",
                    REID_APP_EMBED_BACKEND, Path(_armE_ckpt).name,
                )
            # G2: read whichever producer the mode selects. "all" (default) -> Stage-2b (byte-identical);
            # "sampled" -> Stage-5b tracklet-sampled embeddings (same per-crop schema, fewer rows).
            if REID_EMBED_MODE == "sampled":
                emb_path = ckpt_dir / STAGE_5B_FILENAME
                _log.info("[Stage 6][APP] REID_EMBED_MODE=sampled -> reading Stage-5b embeddings: %s", emb_path.name)
            elif REID_EMBED_MODE == "all":
                emb_path = ckpt_dir / STAGE_2B_FILENAME
            else:
                raise RuntimeError(
                    f"[Stage 6][APP] LOUD-FAIL: unknown REID_EMBED_MODE='{REID_EMBED_MODE}'. "
                    f"Expected 'all' (Stage 2b) or 'sampled' (Stage 5b)."
                )
            if not emb_path.exists():
                raise FileNotFoundError(
                    f"[Stage 6][APP] appearance consumer enabled but embeddings not found: {emb_path} "
                    f"(REID_EMBED_MODE={REID_EMBED_MODE}). For 'all' run Stage 2b; for 'sampled' run "
                    f"Stage 5b — both with REID_EMBED_ENABLED=1 and the swin6 backend before the "
                    f"appearance consumer, or disable it (REID_APP_CONSUMER_ENABLED=0 / "
                    f"AFLINK_APP_LEAD_ENABLED=0)."
                )
            emb_df = pd.read_parquet(emb_path)
            emb_by_key = load_embeddings(emb_df)
            if "part_visibility" in emb_df.columns and "embed_valid" in emb_df.columns:
                valid_pv = emb_df.loc[emb_df["embed_valid"].astype(bool), "part_visibility"]
                if len(valid_pv) > 0:
                    _part_vis_all_zero_warning = bool(
                        all(float(np.asarray(v, dtype=np.float32).sum()) <= 0.0 for v in valid_pv.iloc[: min(100, len(valid_pv))])
                    )
                    if _part_vis_all_zero_warning:
                        _log.warning(
                            "[Stage 6][APP] Swin6 part_visibility vectors are all zeros on sampled valid rows; "
                            "visibility masks cannot weight body parts (unmasked fallback behavior applies if enabled)."
                        )

            # --- G1 crop-quality gate (Stage-6 half): drop low-quality crops per track under the X3
            #     min-kept floor. Active only when REID_CROP_GATE_ENABLED and the Stage-2b parquet
            #     actually carries the gate columns; otherwise crop_gate=None => byte-identical path. ---
            if REID_CROP_GATE_ENABLED:
                crop_gate_by_key = load_crop_gate(emb_df)
                if crop_gate_by_key is None:
                    _log.warning(
                        "[Stage 6][CROP-GATE] REID_CROP_GATE_ENABLED=1 but the Stage-2b embeddings at %s "
                        "have NO crop-gate columns — re-run Stage 2b with REID_CROP_GATE_ENABLED=1 to "
                        "produce them. Proceeding WITHOUT the crop gate (byte-identical).",
                        emb_path,
                    )
                else:
                    _log.info(
                        "[Stage 6][CROP-GATE] ON: %d embed-valid crops carry quality flags; per-track "
                        "min_kept floor=%d (X3).", len(crop_gate_by_key), REID_CROP_GATE_MIN_KEPT,
                    )

        if _app_enabled:
            _track_app, app_stats = build_track_appearance(
                in_df, emb_by_key, log=_log,
                crop_gate=crop_gate_by_key, min_kept=REID_CROP_GATE_MIN_KEPT,
            )
            _log.info(
                "[Stage 6][APP] arm-E §4b consumer ON: floor=%.4f  tracks_with_app=%d/%d  "
                "abstain=%d  dets_used=%d  dets_gated(<REID_MIN_BBOX_H)=%d",
                REID_APP_SIM_FLOOR, app_stats["n_with_app"], app_stats["n_tracks"],
                app_stats["n_abstain"], app_stats["n_dets_used"], app_stats["n_dets_gated"],
            )

        if _app_enabled and REID_APP_UNMASKED_FALLBACK:
            _log.info(
                "[Stage 6][APP] Lever-1 Part A: REID_APP_UNMASKED_FALLBACK=ON "
                "(unmasked_floor=%.4f) — on a masked-NaN abstain with descriptors on both sides, the "
                "unmasked cosine gates the veto instead of ceding to geometry.",
                REID_APP_UNMASKED_FLOOR,
            )
        out_df, stats = run_aflink(
            df                    = in_df,
            max_gap               = _max_gap,
            max_dist_px           = _max_dist,
            score_thresh          = _score,
            neg_graph_enabled     = NEG_GRAPH_ENABLED,
            neg_graph_min_overlap = NEG_GRAPH_MIN_OVERLAP,
            app_enabled           = _app_enabled,
            track_app             = _track_app,
            app_floor             = REID_APP_SIM_FLOOR,
            unmasked_fallback     = _app_enabled and REID_APP_UNMASKED_FALLBACK,
            unmasked_floor        = REID_APP_UNMASKED_FLOOR,
            geom_require_app      = _app_enabled and AFLINK_GEOM_REQUIRE_APP,
        )
        methods_applied.append("aflink_appearance_veto" if _app_enabled else "aflink_geometric")
        geom_map = stats.get("aflink_id_map") or {}
        if geom_map:
            composed_id_map = {k: int(geom_map.get(v, v)) for k, v in composed_id_map.items()}
        edges_accepted_raw.extend(stats.get("aflink_accepted_details", []))
        edges_rejected_raw.extend(stats.get("aflink_rejected_details", []))

        # --- G1 / arm-4b appearance-LED proposer (additive, runs AFTER the geometric stitch) ---
        # Appearance PROPOSES tracklet stitches ranked by arm-E cosine >= REID_APP_SIM_FLOOR; geometry
        # only VETOES via the generous raw-distance GATE (AFLINK_APP_STAB_GATE_PX). NO neg-graph /
        # temporal-overlap veto, NO lambda-blend (all three measured monotone-worse — X1 §3/§6). Track
        # descriptors are rebuilt from the POST-geometric-relabel out_df so a merged track's arm-E
        # aggregate covers all its members. Default-OFF ⇒ this block is skipped and out_df stays
        # byte-identical to the geometric result.
        if _app_lead_enabled:
            _lead_track_app, lead_app_stats = build_track_appearance(
                out_df, emb_by_key, log=_log,
                crop_gate=crop_gate_by_key, min_kept=REID_CROP_GATE_MIN_KEPT,
            )
            _log.info(
                "[Stage 6][APP-LEAD] arm-4b proposer ON: floor=%.4f  GATE=%.1fpx  max_gap=%d  "
                "tracks_with_app=%d/%d  abstain=%d  dets_used=%d  dets_gated=%d",
                REID_APP_SIM_FLOOR, AFLINK_APP_STAB_GATE_PX, AFLINK_APP_MAX_GAP_FRAMES,
                lead_app_stats["n_with_app"], lead_app_stats["n_tracks"],
                lead_app_stats["n_abstain"], lead_app_stats["n_dets_used"], lead_app_stats["n_dets_gated"],
            )
            # --- scoped-#1: split-provenance re-stitch (loosened floor/gap ONLY for split-derived pairs) ---
            # Active only when SPLIT_RESTITCH_ENABLED AND the split ran (provenance sidecar present). When
            # off/absent, the scoped args stay None ⇒ the proposer is byte-identical to the pre-scoped path.
            _split_ids = None
            _forbidden = None
            _r_floor = _r_gap = None
            if SPLIT_RESTITCH_ENABLED and STAGE5_SPLIT_ENABLED:
                _prov_path = ckpt_dir / "stage_5c_split_provenance.json"
                if _prov_path.exists():
                    import json as _json
                    _prov = _json.loads(_prov_path.read_text())
                    _split_ids = set(int(x) for x in _prov.get("split_derived_ids", []))
                    _forbidden = set(frozenset(int(x) for x in p) for p in _prov.get("forbidden_pairs", []))
                    _r_floor, _r_gap = SPLIT_RESTITCH_FLOOR, SPLIT_RESTITCH_MAX_GAP
                    _log.info(
                        "[Stage 6][APP-LEAD] SPLIT_RESTITCH ON: %d split-derived ids, floor=%.4f, "
                        "max_gap=%d, %d forbidden pairs (scoped to split-provenance pairs only).",
                        len(_split_ids), _r_floor, _r_gap, len(_forbidden),
                    )
                else:
                    _log.warning(
                        "[Stage 6][APP-LEAD] SPLIT_RESTITCH_ENABLED=1 but no provenance sidecar at %s — "
                        "scoped re-stitch INERT (general floor/ceiling). Run Stage 5c with the split ON first.",
                        _prov_path,
                    )
            out_df, lead_stats = run_aflink_appearance_lead(
                df        = out_df,
                track_app = _lead_track_app,
                app_floor = REID_APP_SIM_FLOOR,
                gate_px   = AFLINK_APP_STAB_GATE_PX,
                max_gap   = AFLINK_APP_MAX_GAP_FRAMES,
                split_derived_ids = _split_ids,
                forbidden_pairs   = _forbidden,
                restitch_floor    = _r_floor,
                restitch_max_gap  = _r_gap,
            )
            # Merge proposer counters (distinct n_app_lead_* keys) and advance the final track count.
            # Reported SEPARATELY from the V1 veto's n_app_vetoed so the two effects are not conflated.
            stats.update(lead_stats)
            stats["n_tracks_after"] = lead_stats["n_app_lead_after"]
            methods_applied.append("aflink_app_lead")
            lead_map = lead_stats.get("app_lead_id_map") or {}
            if lead_map:
                composed_id_map = {k: int(lead_map.get(v, v)) for k, v in composed_id_map.items()}
            edges_accepted_raw.extend(lead_stats.get("app_lead_accepted_details", []))
            edges_rejected_raw.extend(lead_stats.get("app_lead_rejected_details", []))
            _log.info(
                "[Stage 6][APP-LEAD] geometric-after=%d -> appearance-led-after=%d (proposer merged %d) "
                "| eligible=%d accepted=%d floor_rej=%d gate_rej=%d abstain=%d",
                lead_stats["n_app_lead_before"], lead_stats["n_app_lead_after"],
                lead_stats["n_app_lead_before"] - lead_stats["n_app_lead_after"],
                lead_stats["n_app_lead_eligible"], lead_stats["n_app_lead_accepted"],
                lead_stats["n_app_lead_floor_rej"], lead_stats["n_app_lead_gate_rej"],
                lead_stats["n_app_lead_abstain"],
            )

        # --- WS-merge: constrained-multicut merge pass (additive, runs AFTER the AFLink connector) ---
        # A strictly-additive GAEC pass over the CURRENT partition (post-geometric + post-lead): contract
        # the highest-cosine arm-E edges (masked >= MULTICUT_FLOOR, Part-A unmasked fallback on abstain)
        # under a HARD co-present cannot-link (neg-graph). Only MERGES clusters, never splits. Recovers the
        # long re-entries the AFLink 60f ceiling structurally cannot (WS-research Component 3 = GO). Track
        # descriptors are rebuilt from out_df so a merged track's aggregate covers all members. Default-OFF
        # => this block is skipped and out_df stays byte-identical to the connector result.
        if _multicut_enabled:
            _mc_track_app, _mc_app_stats = build_track_appearance(
                out_df, emb_by_key, log=_log,
                crop_gate=crop_gate_by_key, min_kept=REID_CROP_GATE_MIN_KEPT,
            )
            _log.info(
                "[Stage 6][MULTICUT] WS-merge ON: floor=%.4f  unmasked_fallback=%s  "
                "tracks_with_app=%d/%d  abstain=%d",
                MULTICUT_FLOOR, REID_APP_UNMASKED_FALLBACK,
                _mc_app_stats["n_with_app"], _mc_app_stats["n_tracks"], _mc_app_stats["n_abstain"],
            )
            out_df, mc_stats = run_multicut_merge(
                df                    = out_df,
                track_app             = _mc_track_app,
                floor                 = MULTICUT_FLOOR,
                neg_graph_min_overlap = NEG_GRAPH_MIN_OVERLAP,
                unmasked_fallback     = REID_APP_UNMASKED_FALLBACK,
                log_                  = _log,
            )
            stats.update(mc_stats)
            stats["n_tracks_after"] = mc_stats["n_multicut_after"]
            methods_applied.append("gaec_multicut")
            mc_map = mc_stats.get("multicut_id_map") or {}
            if mc_map:
                composed_id_map = {k: int(mc_map.get(v, v)) for k, v in composed_id_map.items()}
            edges_accepted_raw.extend(mc_stats.get("multicut_accepted_details", []))
            edges_rejected_raw.extend(mc_stats.get("multicut_rejected_details", []))
            _log.info(
                "[Stage 6][MULTICUT] connector-after=%d -> multicut-after=%d (merged %d clusters via "
                "%d contracted edges; co-present cannot-link=%d, 0 violations by construction).",
                mc_stats["n_multicut_before"], mc_stats["n_multicut_after"],
                mc_stats["n_multicut_before"] - mc_stats["n_multicut_after"],
                mc_stats["n_multicut_contracted"], mc_stats["n_multicut_cannot_link"],
            )

    elapsed = time.perf_counter() - t_start

    # --- 1b: per-lever attribution log (additive side-file; default-OFF ⇒ nothing is written) ---
    # Serialises the DECISION EDGES each lever produced, with the counterfactual sense needed to replay a
    # leave-one-out. Reads only stats that already exist — `out_df` is NOT touched here, so the stage_6
    # parquet is byte-identical whether this is ON or OFF. `attribute_levers.py` consumes this post-hoc.
    # `_enabled` guard: the AFLINK_ENABLED=false branch never defines _app_enabled/_multicut_enabled and
    # makes no lever decisions, so there is nothing to attribute (and reading those names would NameError).
    if LEVER_LOG_ENABLED and _enabled:
        import json as _json
        _levers = {
            # ADDITIVE levers: they CREATE merges. Leave-one-out = drop these edges and re-cluster.
            "aflink_geom": {
                "kind": "additive", "counterfactual": "would_not_merge",
                "edges": stats.get("aflink_accepted_edges", []),
            },
            # The G1 arm-4b PROPOSER. Omitting it left 15 of AFLink's 57 merges (137->80) unattributed —
            # caught by reconciling the edge count against the cluster delta, which is exactly the check
            # `attribute_levers.py` runs. `app_lead_accepted_pairs` was already exported by run_aflink_
            # appearance_lead; it just was not mapped here.
            "app_lead_4b": {
                "kind": "additive", "counterfactual": "would_not_merge",
                "edges": [(int(a), int(b)) for a, b in stats.get("app_lead_accepted_pairs", [])],
            },
            "multicut": {
                "kind": "additive", "counterfactual": "would_not_merge",
                # multicut edges are (cost, a, b) — normalise to (a, b, cost) like the others
                "edges": [(a, b, c) for c, a, b in stats.get("multicut_contracted_edges", [])],
            },
            # PREVENTIVE levers: they BLOCK merges. Leave-one-out = ADD these edges back, then re-score
            # HARM (the whole point of a veto is that its counterfactual is a merge that would have happened).
            "app_veto_4b": {
                "kind": "preventive", "counterfactual": "would_merge",
                "edges": stats.get("aflink_app_vetoed_edges", []),
            },
            "lever2_geom_require_app": {
                "kind": "preventive", "counterfactual": "would_merge",
                "edges": stats.get("aflink_geom_refused_edges", []),
            },
        }
        _payload = {
            "schema_version": 1,
            "stage": 6,
            # The flag state each lever ran under — an edge list is meaningless without knowing whether the
            # lever was even enabled (an empty list from an OFF lever != an OFF-by-measurement result).
            "flags": {
                "REID_APP_CONSUMER_ENABLED" : bool(_app_enabled),
                "AFLINK_GEOM_REQUIRE_APP"   : bool(AFLINK_GEOM_REQUIRE_APP),
                "AFLINK_APP_LEAD_ENABLED"   : bool(_app_lead_enabled),
                "STAGE6_MULTICUT_ENABLED"   : bool(_multicut_enabled),
                "MULTICUT_FLOOR"            : float(MULTICUT_FLOOR),
                "REID_APP_SIM_FLOOR"        : float(REID_APP_SIM_FLOOR),
            },
            "n_tracks_before": stats.get("n_tracks_before"),
            "n_tracks_after" : stats.get("n_tracks_after"),
            "levers"         : _levers,
            "counts"         : {k: v for k, v in stats.items() if isinstance(v, (int, float))},
        }
        _lever_log_path = ckpt_dir / LEVER_LOG_FILENAME
        _lever_log_path.write_text(_json.dumps(_payload, indent=2))
        _log.info(
            "[Stage 6][LEVER-LOG] wrote %s — aflink_geom=%d edges, multicut=%d, app_veto_4b=%d, lever2=%d",
            _lever_log_path,
            len(_levers["aflink_geom"]["edges"]), len(_levers["multicut"]["edges"]),
            len(_levers["app_veto_4b"]["edges"]), len(_levers["lever2_geom_require_app"]["edges"]),
        )
        _log.info(
            "[Stage 6][LEVER-LOG]   app_lead_4b=%d edges", len(_levers["app_lead_4b"]["edges"]),
        )

    # --- Type casting: ensure consistent column types ---
    # (run_aflink returns a copy so this is safe)
    out_df = out_df.astype({
        "frame_id":   "int64",
        "track_id":   "int64",
        "x1":         "float32",
        "y1":         "float32",
        "x2":         "float32",
        "y2":         "float32",
        "conf":       "float32",
        "box_source": "str",
        "src_det_idx": "int64",
    })

    # --- Enforce column order (identical to stage 5 schema) ---
    out_df = out_df[["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "box_source", "src_det_idx"]]


    # Gate 1: No NaN values — would corrupt downstream stages
    nan_count = int(out_df.isnull().sum().sum())
    if nan_count > 0:
        raise RuntimeError(
            f"[Stage 6] CRITICAL: {nan_count} NaN values in output DataFrame. "
            "AFLink remap introduced null values. Investigate _resolve_chains()."
        )
    _log.info("[Stage 6] Gate 1 PASSED: nan_count=%d", nan_count)

    # Gate 2: No negative coordinates (stage 5 already clamped these; none expected here)
    neg_coord_count = int(
        ((out_df[["x1", "y1", "x2", "y2"]] < 0).any(axis=1)).sum()
    )
    if neg_coord_count > 0:
        # [WARNING] Clamp rather than fail — conservative defensive coding
        _log.warning(
            "[WARNING] %d rows have negative coordinates in stage 6 output "
            "(unexpected after stage 5 clamping). Clamping to 0.",
            neg_coord_count,
        )
        out_df["x1"] = out_df["x1"].clip(lower=0.0).astype("float32")
        out_df["y1"] = out_df["y1"].clip(lower=0.0).astype("float32")
        out_df["x2"] = out_df["x2"].clip(lower=0.0).astype("float32")
        out_df["y2"] = out_df["y2"].clip(lower=0.0).astype("float32")
    _log.info("[Stage 6] Gate 2 PASSED: negative_coords=%d (after clamp if any)", neg_coord_count)

    # Gate 3: Track count must not increase (stitching only reduces or keeps equal)
    n_out_tracks = out_df["track_id"].nunique()
    if n_out_tracks > n_input_tracks:
        raise RuntimeError(
            f"[Stage 6] CRITICAL: Output track count ({n_out_tracks}) > "
            f"input track count ({n_input_tracks}). "
            "AFLink must only merge tracks, never create new ones."
        )
    _log.info(
        "[Stage 6] Gate 3 PASSED: tracks_before=%d  tracks_after=%d  (reduction=%d)",
        n_input_tracks, n_out_tracks, n_input_tracks - n_out_tracks,
    )

    # Gate 4: box_source column preserved and unchanged
    box_source_values = out_df["box_source"].unique().tolist()
    if set(box_source_values) != {"original"}:
        # [INFO] Not a failure — but log if unexpected values crept in
        _log.info(
            "[INFO] box_source values found: %s (expected only 'original' at stage 6)",
            sorted(box_source_values),
        )
    else:
        _log.info("[Stage 6] Gate 4 PASSED: box_source values: %s", box_source_values)

    # Gate 5: Row count must be identical (no rows added or dropped by AFLink)
    if len(out_df) != len(in_df):
        raise RuntimeError(
            f"[Stage 6] CRITICAL: Output row count ({len(out_df)}) != "
            f"input row count ({len(in_df)}). "
            "AFLink only remaps track_ids; it must not add or drop rows."
        )
    _log.info("[Stage 6] Gate 5 PASSED: row_count unchanged (%d rows)", len(out_df))

    # Gate 6 (Prompt 02 Mandatory Integrity Invariant): UNIQUE(track_id, frame_id)
    integrity_diag = assert_unique_track_frame(out_df, "Stage 6")
    _log.info(
        "[Stage 6] Gate 6 PASSED: duplicate_track_frame_groups=%d  duplicate_track_frame_excess_rows=%d",
        integrity_diag["duplicate_track_frame_groups"],
        integrity_diag["duplicate_track_frame_excess_rows"],
    )

    # --- Schema validation ---
    validate_schema(out_df, "stage_6")

    if _enabled:
        if n_out_tracks > 40:
            _log.warning(
                "[WARNING] %d tracks after AFLink (ideally 20–40 for 300-frame clip). "
                "Consider lowering AFLINK_SCORE_THRESH (%.2f) or raising "
                "AFLINK_MAX_GAP_FRAMES (%d) / AFLINK_MAX_DIST_PX (%.1f).",
                n_out_tracks, _score, _max_gap, _max_dist,
            )
        elif n_out_tracks < 10:
            _log.warning(
                "[WARNING] Only %d tracks after AFLink — may be over-linking. "
                "Consider raising AFLINK_SCORE_THRESH (%.2f).",
                n_out_tracks, _score,
            )

    _log.info(
        "[Stage 6] Complete: rows=%d  tracks_before=%d  candidates=%d  "
        "accepted=%d  app_vetoed=%d  tracks_after=%d  elapsed=%.2fs",
        len(out_df),
        stats["n_tracks_before"],
        stats["n_candidates"],
        stats["n_accepted"],
        stats.get("n_app_vetoed", 0),
        stats["n_tracks_after"],
        elapsed,
    )

    # --- Write Parquet ---
    out_df.to_parquet(out_path, index=False)
    _log.info(
        "[Stage 6] Written: %s  (%d rows, %d tracks, %.2f MB)",
        out_path, len(out_df), n_out_tracks, out_path.stat().st_size / 1e6,
    )

    # --- Write structured Stage 6 lineage sidecar (stage_6_lineage.json) ---
    comp_members: Dict[int, List[int]] = {}
    for s5_tid, s6_tid in composed_id_map.items():
        comp_members.setdefault(int(s6_tid), []).append(int(s5_tid))

    method_label = "+".join(methods_applied) if methods_applied else "aflink_geometric"
    component_records = [
        Stage6ComponentRecord(
            output_track_id=int(s6_tid),
            source_stage_5_track_ids=sorted(members),
            method=method_label if len(members) > 1 else "singleton",
            is_merged=len(members) > 1,
        )
        for s6_tid, members in sorted(comp_members.items())
    ]

    lineage_manifest = Stage6LineageManifest(
        schema_version=LINEAGE_SCHEMA_VERSION,
        job_id=resolve_job_id_from_dir(ckpt_dir, fallback_exp_id=exp_id),
        inputs={
            "stage_5": LineageArtifactRef(
                relative_path=STAGE_INPUT_FILENAME,
                sha256=compute_file_sha256(in_path),
                row_count=int(len(in_df)),
                unique_track_count=int(n_input_tracks),
            )
        },
        output=LineageArtifactRef(
            relative_path=STAGE_OUTPUT_FILENAME,
            sha256=compute_file_sha256(out_path),
            row_count=int(len(out_df)),
            unique_track_count=int(n_out_tracks),
        ),
        methods_applied=methods_applied,
        appearance_policy={
            "jersey_mode": bool(JERSEY_MODE),
            "reid_app_consumer_enabled": bool(_app_enabled),
            "aflink_app_lead_enabled": bool(_app_lead_enabled),
            "stage6_multicut_enabled": bool(_multicut_enabled),
            "swin6_relink_enabled": bool(_swin6_relink),
            "part_visibility_all_zero_warning": bool(_part_vis_all_zero_warning),
        },
        edges_accepted=[Stage6EdgeRecord(**e) for e in edges_accepted_raw],
        edges_rejected=[Stage6EdgeRecord(**e) for e in edges_rejected_raw],
        components=component_records,
        source_to_output_map={str(k): int(v) for k, v in sorted(composed_id_map.items())},
        integrity=integrity_diag,
        counts={
            "stage_5_input_tracks": int(n_input_tracks),
            "stage_6_output_tracks": int(n_out_tracks),
            "edges_accepted": int(len(edges_accepted_raw)),
            "edges_rejected": int(len(edges_rejected_raw)),
            "duplicate_track_frame_groups": int(integrity_diag["duplicate_track_frame_groups"]),
            "duplicate_track_frame_excess_rows": int(integrity_diag["duplicate_track_frame_excess_rows"]),
        },
    )
    lineage_path = ckpt_dir / STAGE_6_LINEAGE_FILENAME
    atomic_write_json(lineage_path, lineage_manifest.model_dump(mode="json"))
    _log.info("[Stage 6] Lineage sidecar written -> %s (%d components)", lineage_path, len(component_records))

    return out_path



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Stage 6: Heuristic AFLink offline tracklet stitching. "
            "Reads stage_5_tracks_merged.parquet, writes stage_6_tracks_stitched.parquet."
        )
    )
    parser.add_argument(
        "--exp-id", default=None,
        help="Experiment ID (default: from config PIPELINE_EXP_ID)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-run even if checkpoint exists",
    )
    parser.add_argument(
        "--disable-aflink", action="store_true",
        help="Disable AFLink (pass-through: copy stage 5 output unchanged)",
    )
    parser.add_argument(
        "--max-gap", type=int, default=None,
        help=f"Max temporal gap in frames (default: AFLINK_MAX_GAP_FRAMES={AFLINK_MAX_GAP_FRAMES})",
    )
    parser.add_argument(
        "--max-dist-px", type=float, default=None,
        help=f"Max centroid distance in pixels (default: AFLINK_MAX_DIST_PX={AFLINK_MAX_DIST_PX})",
    )
    parser.add_argument(
        "--score-thresh", type=float, default=None,
        help=f"Min link score threshold (default: AFLINK_SCORE_THRESH={AFLINK_SCORE_THRESH})",
    )
    args = parser.parse_args()

    out = run(
        exp_id         = args.exp_id,
        force_rerun    = args.force or None,
        aflink_enabled = (False if args.disable_aflink else None),
        max_gap        = args.max_gap,
        max_dist_px    = args.max_dist_px,
        score_thresh   = args.score_thresh,
    )
    print(f"Stage 6 complete -> {out}")

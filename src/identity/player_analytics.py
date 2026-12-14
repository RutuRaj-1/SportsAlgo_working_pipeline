"""Phase J: Player-level & team-level match analytics without frame double counting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.storage.local_store import LocalStorageService, StorageNotFoundError, _utc_now, get_local_store
from .canonical_mapping import (
    _canonical_source_label,
    compute_chronological_segment_gaps,
    summarize_canonical_tracklet_states,
)
from .human_review import IdentityDecisionState, get_job_decision_state_map
from .reference_index import load_player_reference_features
from .roster_manager import RosterManager
from .tracklet_layer import make_tracklet_id

ANALYTICS_SCHEMA_VERSION = "1.0.0"


def _coalesce_frame_intervals(sorted_frames: List[int]) -> Tuple[List[Dict[str, int]], List[Dict[str, int]]]:
    if not sorted_frames:
        return [], []
    intervals: List[Dict[str, int]] = []
    gaps: List[Dict[str, int]] = []
    start = sorted_frames[0]
    prev = sorted_frames[0]
    for f in sorted_frames[1:]:
        if f == prev + 1:
            prev = f
        else:
            intervals.append({"start_frame": int(start), "end_frame": int(prev), "frame_count": int(prev - start + 1)})
            gaps.append({"prev_frame": int(prev), "next_frame": int(f), "missing_frames": int(f - prev - 1)})
            start = f
            prev = f
    intervals.append({"start_frame": int(start), "end_frame": int(prev), "frame_count": int(prev - start + 1)})
    return intervals, gaps


def compute_player_analytics(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
    timeline_bin_frames: int = 30,
) -> Dict[str, Any]:
    """
    Compute verified per-tracklet & per-player match analytics from stage_9_final.parquet
    and human-verified review decisions.
    Strictly uses set-union of observed frame IDs across associated tracklets to eliminate double counting.
    """
    st = store or get_local_store()
    st.get_job(job_id, match_id=match_id)
    out_dir = st.get_job_output_dir(match_id, job_id)
    s9_path = out_dir / "stage_9_final.parquet"
    idx_path = out_dir / "identity" / "tracklets_index.json"
    if not s9_path.is_file() or not idx_path.is_file():
        raise StorageNotFoundError(
            f"Required tracking outputs or tracklets_index.json missing for match '{match_id}' job '{job_id}'."
        )

    df_s9 = pd.read_parquet(s9_path)
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    video_meta = st.get_video_metadata(match_id)
    fps = float(video_meta.fps) if (video_meta and video_meta.fps and video_meta.fps > 0) else None

    roster = RosterManager(st).read_roster(match_id)
    teams_by_id = {t.team_id: t for t in roster.teams}
    players_by_id = {p.player_id: p for p in roster.players}
    dec_by_trk = get_job_decision_state_map(match_id, job_id, store=st)
    cand_summary_path = out_dir / "identity" / "player_candidates" / "candidates_summary.json"
    cand_by_trk: Dict[str, Dict[str, Any]] = {}
    if cand_summary_path.is_file():
        cs = json.loads(cand_summary_path.read_text(encoding="utf-8"))
        cand_by_trk = {p["tracklet_id"]: p for p in cs.get("tracklet_proposals", [])}

    ref_features_by_player = load_player_reference_features(match_id, job_id, store=st)

    # Extract per-tracklet frame sets and bbox summary directly from Parquet
    frames_by_trk: Dict[str, set[int]] = {}
    for orig_tid, grp in df_s9.groupby("track_id", sort=True):
        frames_by_trk[make_tracklet_id(int(orig_tid))] = {int(f) for f in grp["frame_id"].tolist()}

    all_observed_frames = sorted({int(f) for f in df_s9["frame_id"].tolist()})
    max_frame_observed = max(all_observed_frames) if all_observed_frames else 0
    min_frame_observed = min(all_observed_frames) if all_observed_frames else 0

    per_tracklet: List[Dict[str, Any]] = []
    assigned_tracklets_by_player: Dict[str, List[Dict[str, Any]]] = {}

    confirmed_or_manual_count = 0
    rejected_count = 0
    unknown_count = 0
    deferred_count = 0
    unreviewed_count = 0
    unresolved_count = 0

    for trk in idx_data.get("tracklets", []):
        trk_id = trk["tracklet_id"]
        dec = dec_by_trk.get(trk_id)
        if dec:
            state = dec["lifecycle_state"]
        elif trk_id in cand_by_trk and cand_by_trk[trk_id].get("candidates"):
            state = IdentityDecisionState.CANDIDATE_AVAILABLE.value
        else:
            state = IdentityDecisionState.UNREVIEWED.value

        if state in {IdentityDecisionState.CONFIRMED.value, IdentityDecisionState.MANUALLY_ASSIGNED.value}:
            confirmed_or_manual_count += 1
        elif state == IdentityDecisionState.REJECTED.value:
            rejected_count += 1
            unresolved_count += 1
        elif state == IdentityDecisionState.UNKNOWN.value:
            unknown_count += 1
            unresolved_count += 1
        elif state == IdentityDecisionState.DEFERRED.value:
            deferred_count += 1
            unresolved_count += 1
        else:
            unreviewed_count += 1
            unresolved_count += 1

        emb_prov = trk.get("embedding_provenance") or {}
        app_status = str(emb_prov.get("appearance_status") or "UNKNOWN")
        ev_warnings: List[str] = []
        if app_status not in {"STRONG", "UNKNOWN"}:
            ev_warnings.append(f"Appearance quality: {app_status}")
        if emb_prov.get("visibility_mask_all_zero_warning"):
            ev_warnings.append("ALL_ZERO_UNAVAILABLE")

        entry = {
            "tracklet_id": trk_id,
            "original_track_id": trk["original_track_id"],
            "first_frame": trk["first_frame"],
            "last_frame": trk["last_frame"],
            "first_observed_s": trk["first_timestamp_s"],
            "last_observed_s": trk["last_timestamp_s"],
            "unique_observed_frames": trk["unique_observed_frames"],
            "observation_count": trk["observation_count"],
            "genuine_observation_count": trk.get("genuine_observation_count", trk["observation_count"]),
            "observed_duration_s": trk["observed_duration_s"],
            "first_to_last_span_s": trk["first_to_last_span_s"],
            "internal_gap_count": trk["internal_gap_count"],
            "total_gap_frames": trk["total_gap_frames"],
            "gap_intervals": trk["gap_intervals"],
            "bbox_stats": trk["bbox_stats"],
            "appearance_coverage_ratio": emb_prov.get("embedding_coverage_ratio", 0.0),
            "appearance_status": app_status,
            "evidence_warnings": ev_warnings,
            "decision_state": state,
            "decision_action": dec.get("action") if dec else None,
            "canonical_source": _canonical_source_label(dec.get("action")) if dec else None,
            "review_id": dec.get("review_id") if dec else None,
            "reviewer": dec.get("reviewer") if dec else None,
            "reviewed_at": dec.get("timestamp") if dec else None,
            "assigned_player_id": dec.get("assigned_player_id") if dec else None,
            "assigned_player_name": dec.get("assigned_player_name") if dec else None,
        }
        per_tracklet.append(entry)

        if state in {IdentityDecisionState.CONFIRMED.value, IdentityDecisionState.MANUALLY_ASSIGNED.value}:
            pid = (dec or {}).get("assigned_player_id")
            if pid:
                assigned_tracklets_by_player.setdefault(pid, []).append(entry)

    # Per-player aggregation with STRICT union-of-frames (no double counting on overlapping tracklets!)
    per_player: List[Dict[str, Any]] = []
    team_frame_sets: Dict[str, set[int]] = {t.team_id: set() for t in roster.teams}
    team_player_counts: Dict[str, int] = {t.team_id: 0 for t in roster.teams}

    for pid, trk_list in sorted(assigned_tracklets_by_player.items()):
        plr = players_by_id.get(pid)
        team_id = plr.team_id if plr else (trk_list[0].get("assigned_team_id") or "unknown")
        team_obj = teams_by_id.get(team_id)
        team_name = team_obj.team_name if team_obj else team_id

        union_frames: set[int] = set()
        overlap_pairs: List[Dict[str, Any]] = []
        raw_frame_sum = 0
        for idx_i, trk_i in enumerate(trk_list):
            fset_i = frames_by_trk.get(trk_i["tracklet_id"], set())
            raw_frame_sum += len(fset_i)
            union_frames |= fset_i
            for trk_j in trk_list[idx_i + 1 :]:
                fset_j = frames_by_trk.get(trk_j["tracklet_id"], set())
                shared = sorted(fset_i & fset_j)
                if shared:
                    overlap_pairs.append(
                        {
                            "tracklet_a": trk_i["tracklet_id"],
                            "tracklet_b": trk_j["tracklet_id"],
                            "overlap_frames": len(shared),
                            "first_overlap_frame": shared[0],
                            "last_overlap_frame": shared[-1],
                        }
                    )

        sorted_union = sorted(union_frames)
        intervals, gaps = _coalesce_frame_intervals(sorted_union)
        first_f = sorted_union[0]
        last_f = sorted_union[-1]
        span_frames = last_f - first_f + 1

        observed_dur_s = round(len(sorted_union) / fps, 3) if fps else None
        span_dur_s = round(span_frames / fps, 3) if fps else None
        first_s = round(first_f / fps, 3) if fps else None
        last_s = round(last_f / fps, 3) if fps else None

        # Enrich intervals with timestamps only if verified FPS exists
        intervals_enriched = [
            {
                **iv,
                "start_s": round(iv["start_frame"] / fps, 3) if fps else None,
                "end_s": round(iv["end_frame"] / fps, 3) if fps else None,
                "observed_duration_s": round(iv["frame_count"] / fps, 3) if fps else None,
            }
            for iv in intervals
        ]
        gaps_enriched = [
            {
                **gp,
                "gap_duration_s": round(gp["missing_frames"] / fps, 3) if fps else None,
            }
            for gp in gaps
        ]

        team_frame_sets.setdefault(team_id, set()).update(union_frames)
        team_player_counts[team_id] = team_player_counts.get(team_id, 0) + 1

        statuses = {dec_by_trk[t["tracklet_id"]]["lifecycle_state"] for t in trk_list if t["tracklet_id"] in dec_by_trk}
        ver_status = "CONFIRMED" if statuses == {IdentityDecisionState.CONFIRMED.value} else "MANUALLY_ASSIGNED_OR_MIXED"

        ordered_segments = sorted(
            [
                {
                    "tracklet_id": t["tracklet_id"],
                    "original_track_id": t["original_track_id"],
                    "first_frame": t["first_frame"],
                    "last_frame": t["last_frame"],
                    "first_observed_s": t["first_observed_s"],
                    "last_observed_s": t["last_observed_s"],
                    "observed_duration_s": t["observed_duration_s"],
                    "genuine_observation_count": t["genuine_observation_count"],
                    "appearance_status": t["appearance_status"],
                    "evidence_warnings": t["evidence_warnings"],
                    "decision_state": t["decision_state"],
                    "action": t["decision_action"],
                    "canonical_source": t["canonical_source"],
                    "review_id": t["review_id"],
                    "reviewer": t["reviewer"],
                    "timestamp": t["reviewed_at"],
                }
                for t in trk_list
            ],
            key=lambda seg: (int(seg["first_frame"]), int(seg["last_frame"]), int(seg["original_track_id"])),
        )
        observed_segment_gaps = compute_chronological_segment_gaps(ordered_segments, fps=fps)
        jersey_str = f"#{plr.jersey_number}" if (plr and plr.jersey_number) else ""
        pname = plr.player_name if plr else (trk_list[0].get("assigned_player_name") or pid)
        src_track_ids = [s["original_track_id"] for s in ordered_segments]

        per_player.append(
            {
                "player_id": pid,
                "player_name": pname,
                "jersey_number": plr.jersey_number if plr else None,
                "team_id": team_id,
                "team_name": team_name,
                "roster_status": plr.status if plr else "unknown",
                "associated_tracklets_count": len(ordered_segments),
                "associated_tracklet_ids": [s["tracklet_id"] for s in ordered_segments],
                "associated_original_track_ids": src_track_ids,
                "associated_tracklets": ordered_segments,
                "observed_segment_gaps": observed_segment_gaps,
                "summary_line": f"{pname} {jersey_str} -> Tracklets {src_track_ids}".strip(),
                "total_unique_observed_frames": len(sorted_union),
                "raw_sum_frames_before_dedup": raw_frame_sum,
                "overlapping_tracklet_pairs": overlap_pairs,
                "observed_player_duration_s": observed_dur_s,
                "first_observed_frame": first_f,
                "last_observed_frame": last_f,
                "first_observed_time_s": first_s,
                "last_observed_time_s": last_s,
                "first_to_last_observation_span_frames": span_frames,
                "first_to_last_observation_span_s": span_dur_s,
                "observed_intervals": intervals_enriched,
                "tracklet_gaps": gaps_enriched,
                "reference_features_available": len(ref_features_by_player.get(pid, [])) > 0,
                "reference_features_count": len(ref_features_by_player.get(pid, [])),
                "verification_status": ver_status,
                "time_on_pitch_estimated": False,
                "terminology_note": (
                    "Observed Player Duration equals unique video frames observed divided by verified FPS; "
                    "not equivalent to total time on pitch."
                ),
            }
        )

    # Team-level observed coverage
    team_coverage: List[Dict[str, Any]] = []
    total_video_frames_observed = len(all_observed_frames)
    for t in roster.teams:
        t_frames = team_frame_sets.get(t.team_id, set())
        team_coverage.append(
            {
                "team_id": t.team_id,
                "team_name": t.team_name,
                "side": t.side,
                "verified_players_count": team_player_counts.get(t.team_id, 0),
                "unique_frames_with_verified_player": len(t_frames),
                "observed_duration_s": round(len(t_frames) / fps, 3) if fps else None,
                "frame_coverage_pct": round((len(t_frames) / max(total_video_frames_observed, 1)) * 100.0, 2)
                if total_video_frames_observed > 0
                else 0.0,
            }
        )

    # Timeline visibility bins
    visibility_timeline: List[Dict[str, Any]] = []
    if all_observed_frames and timeline_bin_frames > 0:
        b = min_frame_observed
        while b <= max_frame_observed:
            b_end = b + timeline_bin_frames - 1
            active_pids = [
                p["player_id"]
                for p in per_player
                if any(iv["start_frame"] <= b_end and iv["end_frame"] >= b for iv in p["observed_intervals"])
            ]
            active_trks = [
                t["tracklet_id"]
                for t in per_tracklet
                if t["first_frame"] <= b_end and t["last_frame"] >= b
            ]
            visibility_timeline.append(
                {
                    "start_frame": b,
                    "end_frame": b_end,
                    "start_s": round(b / fps, 3) if fps else None,
                    "end_s": round(b_end / fps, 3) if fps else None,
                    "observed_tracklet_count": len(active_trks),
                    "verified_player_count": len(active_pids),
                    "verified_player_ids": active_pids,
                }
            )
            b += timeline_bin_frames

    total_trks = len(per_tracklet)
    review_completion_pct = round((confirmed_or_manual_count / total_trks) * 100.0, 2) if total_trks else 0.0

    # Canonical mapping summary (aligned across tracking + human decisions, never inflating candidate counts)
    canonical_summary = summarize_canonical_tracklet_states(
        idx_data.get("tracklets", []),
        dec_by_trk,
        cand_by_trk,
        active_player_ids={p["player_id"] for p in per_player},
    )

    # Embedding coverage summary across job tracklets
    total_valid_embs = sum(t["embedding_provenance"]["valid_embedding_count"] for t in idx_data.get("tracklets", []))
    total_genuine_obs = sum(t["genuine_observation_count"] for t in idx_data.get("tracklets", []))

    analytics = {
        "schema_version": ANALYTICS_SCHEMA_VERSION,
        "match_id": match_id,
        "job_id": job_id,
        "generated_at": _utc_now(),
        "fps_verified": fps,
        "fps_available": fps is not None,
        "video_observed_frame_range": {"min_frame": min_frame_observed, "max_frame": max_frame_observed, "unique_frames": total_video_frames_observed},
        "summary": {
            "total_tracklets": total_trks,
            "eligible_tracklets": canonical_summary["eligible_tracklets"],
            "verified_tracklets": confirmed_or_manual_count,
            "verified_mapped_tracklets": canonical_summary["verified_mapped_tracklets"],
            "unassigned_tracklets": canonical_summary["unassigned_tracklets"],
            "pending_identity_review_tracklets": canonical_summary["pending_identity_review_tracklets"],
            "candidate_available_tracklets": canonical_summary["candidate_available_tracklets"],
            "rejected_tracklets": rejected_count,
            "unknown_tracklets": unknown_count,
            "deferred_tracklets": deferred_count,
            "reassigned_tracklets": canonical_summary["reassigned_tracklets"],
            "unreviewed_tracklets": unreviewed_count,
            "unresolved_tracklets": unresolved_count,
            "review_completion_pct": review_completion_pct,
            "verified_players_count": len(per_player),
            "unique_verified_canonical_players": len(per_player),
            "verified_tracklet_coverage": canonical_summary["verified_tracklet_coverage"],
            "verified_tracklet_coverage_pct": canonical_summary["verified_tracklet_coverage_pct"],
            "tracklets_per_canonical_player": canonical_summary["tracklets_per_canonical_player"],
            "overall_embedding_coverage_pct": round((total_valid_embs / max(total_genuine_obs, 1)) * 100.0, 2) if total_genuine_obs else 0.0,
        },
        "per_player": per_player,
        "per_tracklet": per_tracklet,
        "team_coverage": team_coverage,
        "visibility_timeline": visibility_timeline,
        "metric_integrity": {
            "time_on_pitch_supported": False,
            "ground_truth_accuracy_available": False,
            "unsupported_metrics": [
                "estimated_total_time_on_pitch",
                "substitution_entry_exit_inference",
                "distance_covered_meters",
                "sprint_speed_mps",
                "calibrated_identity_accuracy_idf1_hota",
            ],
            "note": (
                "Observed Player Duration counts unique frames where tracking detected the player. "
                "First-to-Last Span includes un-observed gaps. Neither represents true time on pitch."
            ),
        },
    }

    analytics_dir = out_dir / "identity" / "analytics"
    analytics_dir.mkdir(parents=True, exist_ok=True)
    (analytics_dir / "player_analytics.json").write_text(json.dumps(analytics, indent=2), encoding="utf-8")
    return analytics

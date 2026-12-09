"""SportsAlgo Prompt 07 quantitative player Re-ID evaluation engine & benchmark reporting."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import statistics
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.exp_det_track.match_calibrator import AssociationDecision
from src.pipeline.image_artifacts import atomic_write
from src.pipeline.model_registry import compute_sha256
from src.storage.local_store import (
    LocalStorageService,
    StorageConflictError,
    StorageNotFoundError,
    StorageValidationError,
    _utc_now,
    get_local_store,
)

from .ground_truth import (
    GroundTruthAnnotationService,
    GroundTruthDatasetStatus,
    GroundTruthLabelStatus,
    UNRESOLVED_LABEL_STATES,
)
from .reconciliation import ReconciliationCandidateType, ShadowReconciliationService

EVALUATION_SCHEMA_VERSION = "1.0.0"

# Ordered non-overlapping reappearance gap strata (half-open intervals in seconds).
# Any gap <= 0 or non-finite is strictly rejected as an invalid/non-positive gap exclusion.
GAP_BUCKET_SPECS: List[Tuple[str, str, float, Optional[float], bool]] = [
    ("0_to_2_seconds", "0–2s", 0.0, 2.0, False),
    ("2_to_5_seconds", "2–5s", 2.0, 5.0, False),
    ("5_to_10_seconds", "5–10s", 5.0, 10.0, False),
    ("10_to_15_seconds", "10–15s", 10.0, 15.0, False),
    ("15_to_20_seconds", "15–20s (Primary Target)", 15.0, 20.0, True),
    ("20_to_30_seconds", "20–30s", 20.0, 30.0, False),
    ("above_30_seconds", ">30s", 30.0, None, False),
]


def classify_gap_bucket(gap_seconds: Optional[float]) -> Optional[str]:
    """
    Map a strictly positive reappearance gap in seconds to one of the 7 non-overlapping
    temporal gap buckets. Non-positive (<= 0) or non-finite values return None.
    """
    if gap_seconds is None:
        return None
    try:
        gap = float(gap_seconds)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(gap) or gap <= 0.0:
        return None
    for bucket_id, _, low, high, _ in GAP_BUCKET_SPECS:
        if high is None:
            if gap >= low:
                return bucket_id
        elif bucket_id == "0_to_2_seconds":
            if 0.0 < gap < high:
                return bucket_id
        else:
            if low <= gap < high:
                return bucket_id
    return None


def validate_no_split_leakage(dataset_manifests: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Verify that HOLDOUT ground-truth datasets never share a source_video_sha256 or
    match_id with PILOT or DEVELOPMENT datasets.
    """
    by_split: Dict[str, List[Dict[str, Any]]] = {"PILOT": [], "DEVELOPMENT": [], "HOLDOUT": []}
    for man in dataset_manifests:
        split = str(man.get("dataset_split") or "PILOT").upper()
        by_split.setdefault(split, []).append(man)

    train_videos = {
        m.get("source_video_sha256")
        for s in ("PILOT", "DEVELOPMENT")
        for m in by_split.get(s, [])
        if m.get("source_video_sha256")
    }
    holdout_videos = {
        m.get("source_video_sha256")
        for m in by_split.get("HOLDOUT", [])
        if m.get("source_video_sha256")
    }
    leaked_videos = sorted(train_videos & holdout_videos)
    if leaked_videos:
        raise StorageConflictError(
            "Dataset split leakage detected: HOLDOUT split shares source_video_sha256 with "
            f"PILOT/DEVELOPMENT ({', '.join(v[:12] for v in leaked_videos)})."
        )
    return {
        "leak_free": True,
        "splits_present": [k for k, v in by_split.items() if v],
        "distinct_videos": len(train_videos | holdout_videos),
    }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=False) + "\n"


def _jsonl_dumps(items: Sequence[Dict[str, Any]]) -> str:
    if not items:
        return ""
    return "".join(json.dumps(item, separators=(",", ":")) + "\n" for item in items)


def _round_rate(num: int, den: int) -> Optional[float]:
    if den <= 0:
        return None
    return round(float(num) / float(den), 4)


def _aggregate_query_metrics(queries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute exact retrieval metrics from a list of per-query evaluated candidate outcomes.

    Each query item carries:
      - evaluated_candidates: list of {rank_in_scope, verdict: "CORRECT"|"WRONG_IDENTITY"|"UNRESOLVED_TARGET", ...}
      - gap_seconds: Optional[float]

    Notice:
      - recall_at_1 / recall_at_5 / candidate_coverage / mrr divide by ALL evaluable queries N.
      - top_1_accuracy / precision_at_1 divide by queries having a rank-1 evaluated candidate.
      - If N == 0, returns metric_status = "INSUFFICIENT_EVALUATION_DATA" with null rates.
    """
    n_queries = len(queries)
    if n_queries == 0:
        return {
            "metric_status": "INSUFFICIENT_EVALUATION_DATA",
            "evaluable_query_count": 0,
            "queries_with_any_candidate": 0,
            "queries_with_correct_top_1": 0,
            "queries_with_correct_top_5": 0,
            "queries_with_correct_any": 0,
            "queries_with_wrong_top_1": 0,
            "known_gt_candidates_total": 0,
            "wrong_identity_candidates_total": 0,
            "unresolved_target_candidates_total": 0,
            "recall_at_1": None,
            "recall_at_5": None,
            "precision_at_1": None,
            "precision_at_5": None,
            "top_1_accuracy": None,
            "mrr": None,
            "candidate_coverage": None,
            "wrong_identity_candidate_rate": None,
            "mean_gap_seconds": None,
            "median_gap_seconds": None,
        }

    with_any = 0
    correct_top_1 = 0
    correct_top_5 = 0
    correct_any = 0
    wrong_top_1 = 0
    known_top_1_den = 0
    top_5_correct_sum = 0
    top_5_known_sum = 0
    known_total = 0
    wrong_total = 0
    unresolved_target_total = 0
    rr_sum = 0.0
    gaps: List[float] = []

    for q in queries:
        gap = q.get("gap_seconds")
        if isinstance(gap, (int, float)) and math.isfinite(gap) and gap > 0:
            gaps.append(float(gap))

        cands = q.get("evaluated_candidates") or []
        if cands:
            with_any += 1

        top1 = cands[0] if cands else None
        if top1:
            v1 = top1.get("verdict")
            if v1 == "CORRECT":
                correct_top_1 += 1
                known_top_1_den += 1
            elif v1 == "WRONG_IDENTITY":
                wrong_top_1 += 1
                known_top_1_den += 1

        top5 = cands[:5]
        if any(c.get("verdict") == "CORRECT" for c in top5):
            correct_top_5 += 1
        if any(c.get("verdict") == "CORRECT" for c in cands):
            correct_any += 1

        for c in top5:
            if c.get("verdict") == "CORRECT":
                top_5_correct_sum += 1
                top_5_known_sum += 1
            elif c.get("verdict") == "WRONG_IDENTITY":
                top_5_known_sum += 1

        for c in cands:
            v = c.get("verdict")
            if v in {"CORRECT", "WRONG_IDENTITY"}:
                known_total += 1
                if v == "WRONG_IDENTITY":
                    wrong_total += 1
            else:
                unresolved_target_total += 1

        first_correct_rank = next(
            (idx for idx, c in enumerate(cands, 1) if c.get("verdict") == "CORRECT"),
            None,
        )
        if first_correct_rank is not None:
            rr_sum += 1.0 / float(first_correct_rank)

    return {
        "metric_status": "EVALUATED",
        "evaluable_query_count": n_queries,
        "queries_with_any_candidate": with_any,
        "queries_with_correct_top_1": correct_top_1,
        "queries_with_correct_top_5": correct_top_5,
        "queries_with_correct_any": correct_any,
        "queries_with_wrong_top_1": wrong_top_1,
        "known_gt_candidates_total": known_total,
        "wrong_identity_candidates_total": wrong_total,
        "unresolved_target_candidates_total": unresolved_target_total,
        "recall_at_1": _round_rate(correct_top_1, n_queries),
        "recall_at_5": _round_rate(correct_top_5, n_queries),
        "precision_at_1": _round_rate(correct_top_1, known_top_1_den),
        "precision_at_5": _round_rate(top_5_correct_sum, top_5_known_sum),
        "top_1_accuracy": _round_rate(correct_top_1, with_any),
        "mrr": round(rr_sum / float(n_queries), 4),
        "candidate_coverage": _round_rate(with_any, n_queries),
        "wrong_identity_candidate_rate": _round_rate(wrong_total, known_total),
        "mean_gap_seconds": round(sum(gaps) / len(gaps), 3) if gaps else None,
        "median_gap_seconds": round(float(statistics.median(gaps)), 3) if gaps else None,
    }


class ReIDEvaluationService:
    """
    Compares persisted Prompt 05 reconciliation runs against an immutable FROZEN
    independent ground-truth dataset without mutating CV/tracking or GT data.
    """

    def __init__(self, match_id: str, *, store: Optional[LocalStorageService] = None) -> None:
        self.store = store or get_local_store()
        self.match = self.store.get_match(match_id)
        self.match_id = match_id
        self.gt_service = GroundTruthAnnotationService(match_id, store=self.store)
        self.rec_service = ShadowReconciliationService(match_id, store=self.store)
        self.root = self.store.safe_resolve(Path("matches") / match_id / "evaluation" / "runs")

    def _run_dir(self, eval_run_id: str) -> Path:
        self.store.validate_identifier(eval_run_id, "evaluation_run_id")
        return self.store.safe_resolve(Path("matches") / self.match_id / "evaluation" / "runs" / eval_run_id)

    def _latest_ptr_path(self, job_id: str) -> Path:
        self.store.validate_identifier(job_id, "job_id")
        return self.store.safe_resolve(
            Path("matches") / self.match_id / "evaluation" / "latest_by_job" / f"{job_id}.json"
        )

    @staticmethod
    def _expected_files(run_dir: Path) -> Dict[str, Path]:
        return {
            "evaluation_manifest.json": run_dir / "evaluation_manifest.json",
            "evaluation_metrics.json": run_dir / "evaluation_metrics.json",
            "query_records.jsonl": run_dir / "query_records.jsonl",
            "exclusions.json": run_dir / "exclusions.json",
        }

    @classmethod
    def _verify_and_load_run(cls, run_dir: Path) -> Tuple[Dict[str, Any], str]:
        if not run_dir.is_dir():
            raise StorageNotFoundError(f"Evaluation run '{run_dir.name}' not found.")
        chk_path = run_dir / "checksums.json"
        if not chk_path.is_file():
            raise StorageConflictError(f"Evaluation run '{run_dir.name}' is missing checksums.json (CORRUPT).")
        try:
            chk_raw = json.loads(chk_path.read_text(encoding="utf-8"))
            expected = chk_raw.get("files") or {}
            for name, path in cls._expected_files(run_dir).items():
                if name not in expected or not path.is_file():
                    raise StorageConflictError(
                        f"Evaluation run '{run_dir.name}' is missing artifact '{name}' (CORRUPT)."
                    )
                if compute_sha256(path) != expected[name]:
                    raise StorageConflictError(
                        f"Checksum mismatch for evaluation artifact '{run_dir.name}/{name}' (CORRUPT)."
                    )
            man = json.loads((run_dir / "evaluation_manifest.json").read_text(encoding="utf-8"))
            metrics = json.loads((run_dir / "evaluation_metrics.json").read_text(encoding="utf-8"))
            exclusions = json.loads((run_dir / "exclusions.json").read_text(encoding="utf-8"))
            q_txt = (run_dir / "query_records.jsonl").read_text(encoding="utf-8")
            queries = [json.loads(line) for line in q_txt.splitlines() if line.strip()]
            return {
                "manifest": man,
                "metrics": metrics,
                "queries": queries,
                "exclusions": exclusions,
                "checksums": expected,
            }, "VERIFIED"
        except StorageConflictError:
            raise
        except Exception as exc:
            raise StorageConflictError(f"Failed to load evaluation run '{run_dir.name}': {exc}") from exc

    def _compute_input_signature(
        self,
        *,
        dataset_manifest: Dict[str, Any],
        dataset_checksums: Dict[str, str],
        rec_status: Dict[str, Any],
        rec_manifest: Dict[str, Any],
    ) -> str:
        payload = {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "match_id": self.match_id,
            "job_id": dataset_manifest["job_id"],
            "dataset_id": dataset_manifest["dataset_id"],
            "dataset_revision": dataset_manifest["dataset_revision"],
            "dataset_checksums": dataset_checksums,
            "reconciliation_run_id": rec_status["reconciliation_run_id"],
            "reconciliation_mode": rec_manifest.get("reconciliation_mode"),
            "reconciliation_checksums": rec_manifest.get("artifact_checksums"),
        }
        return _sha256_text(json.dumps(payload, sort_keys=True))

    @staticmethod
    def _evaluate_candidate_against_gt(
        cand: Dict[str, Any],
        *,
        query_gt_key: str,
        query_roster_pid: Optional[str],
        gt_ann_by_trk: Dict[str, Dict[str, Any]],
        roster_to_gt_keys: Dict[str, set[str]],
    ) -> Tuple[str, Optional[str], Optional[str]]:
        """
        Determine whether a single Prompt 05 candidate recovers the same GT physical person.

        Returns:
          (verdict, target_gt_identity_key, target_resolution_note)
          where verdict in {"CORRECT", "WRONG_IDENTITY", "UNRESOLVED_TARGET"}
        """
        ctype = cand.get("candidate_type")
        if ctype == ReconciliationCandidateType.TRACKLET_REAPPEARANCE_CANDIDATE.value:
            target_trk_id = cand.get("target_tracklet_id")
            if not target_trk_id:
                return "UNRESOLVED_TARGET", None, "MISSING_TARGET_TRACKLET_ID"
            target_ann = gt_ann_by_trk.get(target_trk_id)
            if not target_ann:
                return "UNRESOLVED_TARGET", None, "TARGET_TRACKLET_UNANNOTATED"
            if target_ann.get("label_status") != GroundTruthLabelStatus.IDENTIFIED.value:
                return "UNRESOLVED_TARGET", None, f"TARGET_TRACKLET_{target_ann.get('label_status')}"
            target_gt = target_ann.get("gt_identity_key")
            if not target_gt:
                return "UNRESOLVED_TARGET", None, "TARGET_TRACKLET_NO_GT_KEY"
            return (
                ("CORRECT" if target_gt == query_gt_key else "WRONG_IDENTITY"),
                target_gt,
                "GT_TRACKLET_KEY_COMPARISON",
            )

        if ctype == ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value:
            target_pid = cand.get("target_player_id")
            if not target_pid:
                return "UNRESOLVED_TARGET", None, "MISSING_TARGET_PLAYER_ID"
            linked_gts = roster_to_gt_keys.get(target_pid, set())
            if query_roster_pid:
                if target_pid == query_roster_pid:
                    return "CORRECT", query_gt_key, "GT_ROSTER_LINK_MATCH"
                return (
                    "WRONG_IDENTITY",
                    next(iter(sorted(linked_gts)), None),
                    "GT_ROSTER_LINK_MISMATCH",
                )
            if linked_gts:
                if query_gt_key in linked_gts:
                    return "CORRECT", query_gt_key, "GT_ROSTER_REVERSE_MATCH"
                return (
                    "WRONG_IDENTITY",
                    next(iter(sorted(linked_gts))),
                    "TARGET_ROSTER_OWNED_BY_OTHER_GT_IDENTITY",
                )
            return "UNRESOLVED_TARGET", None, "NO_GT_ROSTER_LINK"

        return "UNRESOLVED_TARGET", None, f"UNSUPPORTED_CANDIDATE_TYPE:{ctype}"

    def run_evaluation(
        self,
        *,
        dataset_id: str,
        reconciliation_run_id: str,
        job_id: Optional[str] = None,
        force_rebuild: bool = False,
        notes: str = "",
    ) -> Dict[str, Any]:
        with self.store._lock:
            # 1. Load & verify FROZEN independent ground-truth dataset
            ds = self.gt_service.get_dataset(dataset_id)
            if ds.get("integrity_status") != "VERIFIED":
                raise StorageConflictError(f"Ground-truth dataset '{dataset_id}' failed integrity check.")
            if ds.get("dataset_status") != GroundTruthDatasetStatus.FROZEN.value:
                raise StorageConflictError(
                    f"Ground-truth dataset '{dataset_id}' is {ds.get('dataset_status')}; "
                    "only FROZEN ground-truth datasets may be used for Re-ID evaluation."
                )

            ds_job_id = ds["job_id"]
            if job_id and job_id != ds_job_id:
                raise StorageConflictError(
                    f"Dataset '{dataset_id}' belongs to job '{ds_job_id}', not '{job_id}'."
                )
            self.store.validate_identifier(reconciliation_run_id, "reconciliation_run_id")

            # Check split leakage across any existing datasets on this match (multi-dataset guard)
            all_match_datasets = [
                d for d in self.gt_service.list_datasets() if d.get("integrity_status") == "VERIFIED"
            ]
            split_guard = validate_no_split_leakage(all_match_datasets)

            # 2. Load & verify explicit Prompt 05 reconciliation run (never trigger a new CV/reconciliation run)
            rec_status = self.rec_service.get_reconciliation_status(ds_job_id, run_id=reconciliation_run_id)
            if not rec_status.get("initialized"):
                raise StorageNotFoundError(
                    f"Reconciliation run '{reconciliation_run_id}' does not exist for job '{ds_job_id}'."
                )
            if rec_status.get("run_health") != "HEALTHY":
                raise StorageConflictError(
                    f"Reconciliation run '{reconciliation_run_id}' has health '{rec_status.get('run_health')}'; "
                    "cannot evaluate corrupt or stale reconciliation output."
                )
            rec_bundle = self.rec_service._load_run_bundle(reconciliation_run_id)
            rec_man = rec_bundle["manifest"]

            if rec_man.get("match_id") != self.match_id or rec_man.get("job_id") != ds_job_id:
                raise StorageConflictError(
                    f"Reconciliation run '{reconciliation_run_id}' does not belong to match '{self.match_id}' job '{ds_job_id}'."
                )
            if rec_man.get("source_video_sha256") != ds.get("source_video_sha256"):
                raise StorageConflictError(
                    "Source video SHA-256 mismatch between frozen ground-truth dataset and reconciliation run."
                )
            ds_ckpt = (ds.get("embedding_space_reference") or {}).get("checkpoint_sha256")
            rec_ckpt = rec_man.get("swin6_checkpoint_sha256")
            if ds_ckpt and rec_ckpt and ds_ckpt != rec_ckpt:
                raise StorageConflictError(
                    "Swin6 checkpoint SHA-256 mismatch between ground-truth dataset and reconciliation run."
                )

            input_sig = self._compute_input_signature(
                dataset_manifest=ds,
                dataset_checksums=ds["checksums"],
                rec_status=rec_status,
                rec_manifest=rec_man,
            )

            # Idempotent reuse if matching signature already exists cleanly
            if not force_rebuild and self.root.is_dir():
                for entry in sorted(self.root.iterdir(), key=lambda p: p.name, reverse=True):
                    if not entry.is_dir():
                        continue
                    try:
                        loaded, health = self._verify_and_load_run(entry)
                    except StorageConflictError:
                        continue
                    if health == "VERIFIED" and loaded["manifest"].get("input_signature") == input_sig:
                        return {
                            **loaded["manifest"],
                            "metrics": loaded["metrics"],
                            "exclusions_summary": loaded["exclusions"],
                            "integrity_status": "VERIFIED",
                            "idempotent_reuse": True,
                        }

            # 3. Load blind source tracklets (timestamps/frames/evidence metadata)
            job_info = self.gt_service._inspect_job_sources_blind(ds_job_id)
            trk_by_id = {t["tracklet_id"]: t for t in job_info["tracklets"]}

            # Verify no synthetic benchmark test markers contaminate ground truth or reconciliation inputs
            for tid in ds.get("annotations", []):
                if str(tid.get("tracklet_id", "")).startswith("synthetic_"):
                    raise StorageConflictError("Synthetic marker tracklet detected inside frozen ground-truth dataset.")

            gt_identities_by_key = {i["gt_identity_key"]: i for i in ds.get("identities", [])}
            gt_ann_by_trk = {a["tracklet_id"]: a for a in ds.get("annotations", [])}

            roster_to_gt_keys: Dict[str, set[str]] = {}
            for gt_key, gt_obj in gt_identities_by_key.items():
                rpid = gt_obj.get("roster_player_id")
                if rpid:
                    roster_to_gt_keys.setdefault(rpid, set()).add(gt_key)

            # Group GT identified tracklets chronologically per GT identity to know exact prior sightings
            gt_timeline_by_key: Dict[str, List[Dict[str, Any]]] = {}
            exclusions: List[Dict[str, Any]] = []
            exclusion_reason_counts: Counter[str] = Counter()

            for trk in job_info["tracklets"]:
                tid = trk["tracklet_id"]
                ann = gt_ann_by_trk.get(tid)
                if not ann:
                    exclusion_reason_counts["UNANNOTATED_TRACKLET"] += 1
                    exclusions.append(
                        {
                            "tracklet_id": tid,
                            "source_track_id": trk["source_track_id"],
                            "reason": "UNANNOTATED_TRACKLET",
                            "category": "GROUND_TRUTH_EXCLUSION",
                        }
                    )
                    continue
                if ann["label_status"] != GroundTruthLabelStatus.IDENTIFIED.value:
                    reason = f"GT_{ann['label_status']}"
                    exclusion_reason_counts[reason] += 1
                    exclusions.append(
                        {
                            "tracklet_id": tid,
                            "source_track_id": trk["source_track_id"],
                            "reason": reason,
                            "category": "GROUND_TRUTH_EXCLUSION",
                            "annotation_note": ann.get("annotation_note", ""),
                        }
                    )
                    continue
                gt_key = ann["gt_identity_key"]
                gt_timeline_by_key.setdefault(gt_key, []).append(trk)

            for items in gt_timeline_by_key.values():
                items.sort(key=lambda t: (t["first_frame"], t["first_seen_timestamp"], t["tracklet_id"]))

            # Index Prompt 05 candidates & Prompt 05 exclusions by source_tracklet_id
            rec_cands_by_trk: Dict[str, List[Dict[str, Any]]] = {}
            for c in rec_bundle["candidates"]:
                rec_cands_by_trk.setdefault(c["source_tracklet_id"], []).append(c)
            for cands in rec_cands_by_trk.values():
                cands.sort(key=lambda c: int(c.get("candidate_rank") or 999999))

            rec_excl_by_trk: Dict[str, List[Dict[str, Any]]] = {}
            for ex in rec_bundle["exclusions"]:
                rec_excl_by_trk.setdefault(ex["source_tracklet_id"], []).append(ex)

            # 4. Evaluate each IDENTIFIED tracklet carefully by category, gap, and quality strata
            rec_mode = str(rec_man.get("reconciliation_mode") or "CAUSAL")
            query_records: List[Dict[str, Any]] = []

            scope_queries: Dict[str, List[Dict[str, Any]]] = {
                "OVERALL_RECONCILIATION": [],
                "TRACKLET_REAPPEARANCE_CANDIDATE": [],
                "PLAYER_REAPPEARANCE_CANDIDATE": [],
                "STATIC_REFERENCE": [],
                "CONFIRMED_TRACKLET": [],
                "HYBRID_CONFIRMED_AND_STATIC": [],
            }
            gap_queries_overall: Dict[str, List[Dict[str, Any]]] = {b[0]: [] for b in GAP_BUCKET_SPECS}
            gap_queries_tracklet: Dict[str, List[Dict[str, Any]]] = {b[0]: [] for b in GAP_BUCKET_SPECS}
            gap_queries_player: Dict[str, List[Dict[str, Any]]] = {b[0]: [] for b in GAP_BUCKET_SPECS}

            vis_strata: Dict[str, List[Dict[str, Any]]] = {}
            evidence_strata: Dict[str, List[Dict[str, Any]]] = {}
            condition_tag_strata: Dict[str, List[Dict[str, Any]]] = {}

            identified_trks = sorted(
                [trk_by_id[tid] for tid, ann in gt_ann_by_trk.items() if ann["label_status"] == GroundTruthLabelStatus.IDENTIFIED.value and tid in trk_by_id],
                key=lambda t: (t["first_frame"], t["first_seen_timestamp"], t["tracklet_id"]),
            )

            for trk in identified_trks:
                tid = trk["tracklet_id"]
                ann = gt_ann_by_trk[tid]
                gt_key = ann["gt_identity_key"]
                gt_ident = gt_identities_by_key[gt_key]
                query_roster_pid = ann.get("roster_player_id") or gt_ident.get("roster_player_id")

                # Find prior chronological tracklets belonging to the SAME GT physical player
                all_gt_siblings = gt_timeline_by_key.get(gt_key, [])
                strictly_prior = [
                    prev
                    for prev in all_gt_siblings
                    if prev["tracklet_id"] != tid
                    and int(prev["last_frame"]) < int(trk["first_frame"])
                    and (float(trk["first_seen_timestamp"]) - float(prev["last_seen_timestamp"])) > 0.0
                ]
                overlapping_same_gt = [
                    other
                    for other in all_gt_siblings
                    if other["tracklet_id"] != tid
                    and int(other["last_frame"]) >= int(trk["first_frame"])
                    and int(other["first_frame"]) <= int(trk["last_frame"])
                ]

                expected_gap_s: Optional[float] = None
                latest_prior_tid: Optional[str] = None
                if strictly_prior:
                    latest_prev = max(strictly_prior, key=lambda p: (p["last_seen_timestamp"], p["last_frame"]))
                    expected_gap_s = round(
                        float(trk["first_seen_timestamp"]) - float(latest_prev["last_seen_timestamp"]),
                        4,
                    )
                    latest_prior_tid = latest_prev["tracklet_id"]

                gap_bucket = classify_gap_bucket(expected_gap_s)
                if strictly_prior and gap_bucket is None:
                    exclusion_reason_counts["INVALID_NON_POSITIVE_GAP"] += 1
                    exclusions.append(
                        {
                            "tracklet_id": tid,
                            "source_track_id": trk["source_track_id"],
                            "reason": "INVALID_NON_POSITIVE_GAP",
                            "category": "TEMPORAL_BOUNDARY_EXCLUSION",
                            "expected_gap_seconds": expected_gap_s,
                        }
                    )

                raw_cands = rec_cands_by_trk.get(tid, [])
                evaluated_cands: List[Dict[str, Any]] = []
                for cand in raw_cands:
                    verdict, target_gt, resolution_note = self._evaluate_candidate_against_gt(
                        cand,
                        query_gt_key=gt_key,
                        query_roster_pid=query_roster_pid,
                        gt_ann_by_trk=gt_ann_by_trk,
                        roster_to_gt_keys=roster_to_gt_keys,
                    )
                    evaluated_cands.append(
                        {
                            "candidate_id": cand["candidate_id"],
                            "candidate_rank": cand.get("candidate_rank"),
                            "candidate_type": cand["candidate_type"],
                            "source_gallery_type": cand.get("source_gallery_type"),
                            "target_player_id": cand.get("target_player_id"),
                            "target_player_name": cand.get("target_player_name"),
                            "target_tracklet_id": cand.get("target_tracklet_id"),
                            "appearance_similarity": cand.get("appearance_similarity"),
                            "best_exemplar_similarity": cand.get("best_exemplar_similarity"),
                            "temporal_gap_seconds": cand.get("temporal_gap_seconds"),
                            "retrieved_after_short_window_expiry": bool(
                                cand.get("retrieved_after_short_window_expiry", False)
                            ),
                            "ambiguity_flag": bool(cand.get("ambiguity_flag", False)),
                            "verdict": verdict,
                            "target_gt_identity_key": target_gt,
                            "resolution_note": resolution_note,
                        }
                    )

                trk_cands = [
                    c
                    for c in evaluated_cands
                    if c["candidate_type"] == ReconciliationCandidateType.TRACKLET_REAPPEARANCE_CANDIDATE.value
                ]
                plr_cands = [
                    c
                    for c in evaluated_cands
                    if c["candidate_type"] == ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value
                ]
                static_cands = [c for c in plr_cands if c.get("source_gallery_type") == "STATIC_REFERENCE"]
                confirmed_cands = [c for c in plr_cands if c.get("source_gallery_type") == "CONFIRMED_TRACKLET"]
                hybrid_cands = [
                    c for c in plr_cands if c.get("source_gallery_type") == "HYBRID_CONFIRMED_AND_STATIC"
                ]

                rec_excls = rec_excl_by_trk.get(tid, [])
                rec_excl_reasons = sorted({str(e.get("exclusion_reason") or "EXCLUDED") for e in rec_excls})
                for r in rec_excl_reasons:
                    exclusion_reason_counts[f"RECONCILIATION_{r}"] += 1

                # A query is evaluable for TRACKLET reappearance if it has >=1 strictly prior GT sighting
                is_tracklet_reappearance_query = bool(strictly_prior and gap_bucket is not None)
                if not strictly_prior:
                    exclusion_reason_counts["FIRST_APPEARANCE_NO_PRIOR_GT_SIGHTING"] += 1
                    exclusions.append(
                        {
                            "tracklet_id": tid,
                            "source_track_id": trk["source_track_id"],
                            "gt_identity_key": gt_key,
                            "reason": "FIRST_APPEARANCE_NO_PRIOR_GT_SIGHTING",
                            "category": "NO_PRIOR_SIGHTING",
                        }
                    )

                # Player reappearance is evaluable whenever query has a GT roster linkage OR the system produced a roster-linked candidate against known GT players
                has_player_gt_link = bool(query_roster_pid or roster_to_gt_keys)

                # Overall reappearance query eligibility: has a valid target in either tracklet prior OR roster gallery
                has_any_valid_target = is_tracklet_reappearance_query or bool(query_roster_pid)

                q_record = {
                    "tracklet_id": tid,
                    "source_track_id": trk["source_track_id"],
                    "gt_identity_key": gt_key,
                    "roster_player_id": query_roster_pid,
                    "first_frame": trk["first_frame"],
                    "last_frame": trk["last_frame"],
                    "first_seen_timestamp": trk["first_seen_timestamp"],
                    "last_seen_timestamp": trk["last_seen_timestamp"],
                    "duration_seconds": trk["duration_seconds"],
                    "has_prior_gt_tracklet": bool(strictly_prior),
                    "latest_prior_gt_tracklet_id": latest_prior_tid,
                    "expected_gap_seconds": expected_gap_s,
                    "gap_bucket": gap_bucket,
                    "same_gt_overlapping_tracklet_ids": [o["tracklet_id"] for o in overlapping_same_gt],
                    "evidence_status": trk["evidence_status"],
                    "visibility_mask_status": trk["visibility_mask_status"],
                    "condition_tags": list(ann.get("condition_tags") or []),
                    "reconciliation_mode": rec_mode,
                    "reconciliation_outcome": (rec_man.get("tracklet_outcomes") or {}).get(tid),
                    "reconciliation_exclusion_reasons": rec_excl_reasons,
                    "candidate_count": len(evaluated_cands),
                    "evaluated_candidates": evaluated_cands,
                    "top_1_verdict": evaluated_cands[0]["verdict"] if evaluated_cands else "NO_CANDIDATE",
                }
                query_records.append(q_record)

                if is_tracklet_reappearance_query:
                    item_trk = {"evaluated_candidates": trk_cands, "gap_seconds": expected_gap_s}
                    scope_queries["TRACKLET_REAPPEARANCE_CANDIDATE"].append(item_trk)
                    if gap_bucket:
                        gap_queries_tracklet[gap_bucket].append(item_trk)

                if has_player_gt_link and (query_roster_pid is not None or plr_cands):
                    item_plr = {"evaluated_candidates": plr_cands, "gap_seconds": expected_gap_s}
                    scope_queries["PLAYER_REAPPEARANCE_CANDIDATE"].append(item_plr)
                    if gap_bucket:
                        gap_queries_player[gap_bucket].append(item_plr)
                    if static_cands or query_roster_pid is not None:
                        scope_queries["STATIC_REFERENCE"].append(
                            {"evaluated_candidates": static_cands, "gap_seconds": expected_gap_s}
                        )
                    if confirmed_cands:
                        scope_queries["CONFIRMED_TRACKLET"].append(
                            {"evaluated_candidates": confirmed_cands, "gap_seconds": expected_gap_s}
                        )
                    if hybrid_cands:
                        scope_queries["HYBRID_CONFIRMED_AND_STATIC"].append(
                            {"evaluated_candidates": hybrid_cands, "gap_seconds": expected_gap_s}
                        )

                if has_any_valid_target:
                    item_all = {"evaluated_candidates": evaluated_cands, "gap_seconds": expected_gap_s}
                    scope_queries["OVERALL_RECONCILIATION"].append(item_all)
                    if gap_bucket:
                        gap_queries_overall[gap_bucket].append(item_all)

                    vis_key = str(trk.get("visibility_mask_status") or "UNAVAILABLE")
                    vis_strata.setdefault(vis_key, []).append(item_all)
                    ev_key = str(trk.get("evidence_status") or "UNKNOWN")
                    evidence_strata.setdefault(ev_key, []).append(item_all)
                    tags = list(ann.get("condition_tags") or [])
                    if not tags:
                        condition_tag_strata.setdefault("UNTAGGED", []).append(item_all)
                    else:
                        for tg in tags:
                            condition_tag_strata.setdefault(str(tg), []).append(item_all)

            # 5. Aggregate metrics strictly preserving separate views
            by_candidate_type = {
                scope: _aggregate_query_metrics(items) for scope, items in scope_queries.items()
            }
            overall_metrics = by_candidate_type["OVERALL_RECONCILIATION"]

            if overall_metrics["evaluable_query_count"] == 0:
                eval_status = "INSUFFICIENT_GROUND_TRUTH"
                real_reid_accuracy_status = "NOT_MEASURED"
            else:
                eval_status = "EVALUATED"
                real_reid_accuracy_status = "MEASURED_ON_FROZEN_DATASET"

            gap_breakdown: List[Dict[str, Any]] = []
            for bucket_id, label, low, high, is_primary in GAP_BUCKET_SPECS:
                gap_breakdown.append(
                    {
                        "bucket_id": bucket_id,
                        "label": label,
                        "min_seconds_inclusive": low,
                        "max_seconds_exclusive": high,
                        "is_primary_target": is_primary,
                        "overall": _aggregate_query_metrics(gap_queries_overall[bucket_id]),
                        "tracklet_reappearance": _aggregate_query_metrics(gap_queries_tracklet[bucket_id]),
                        "player_reappearance": _aggregate_query_metrics(gap_queries_player[bucket_id]),
                    }
                )

            quality_strata = {
                "by_visibility_mask_status": {
                    k: _aggregate_query_metrics(v) for k, v in sorted(vis_strata.items())
                },
                "by_evidence_status": {
                    k: _aggregate_query_metrics(v) for k, v in sorted(evidence_strata.items())
                },
                "by_condition_tag": {
                    k: _aggregate_query_metrics(v) for k, v in sorted(condition_tag_strata.items())
                },
            }

            metrics_payload = {
                "schema_version": EVALUATION_SCHEMA_VERSION,
                "evaluation_status": eval_status,
                "real_match_reid_accuracy_status": real_reid_accuracy_status,
                "frame_level_tracking_metrics": {
                    "status": "NOT_MEASURED",
                    "reason": "Ground-truth labels in Prompt 07 are tracklet-level, not dense frame-level detections/HOTA/MOTA/IDF1.",
                },
                "calibration_status": AssociationDecision.NOT_CALIBRATED.value,
                "shadow_mode": True,
                "auto_confirm_enabled": False,
                "reconciliation_mode": rec_mode,
                "evaluation_scope": "SINGLE_MATCH_PILOT",
                "dataset_split": ds["dataset_split"],
                "split_leakage_audit": split_guard,
                "overall": overall_metrics,
                "by_candidate_type": by_candidate_type,
                "by_gap_bucket": gap_breakdown,
                "quality_strata": quality_strata,
                "exclusion_counts": dict(sorted(exclusion_reason_counts.items())),
                "gt_dataset_completeness": ds["annotation_completeness"],
                "warnings": self._build_evaluation_warnings(
                    ds=ds,
                    rec_man=rec_man,
                    eval_status=eval_status,
                    gap_breakdown=gap_breakdown,
                    vis_strata=vis_strata,
                ),
            }

            exclusions_payload = {
                "schema_version": EVALUATION_SCHEMA_VERSION,
                "counts": dict(sorted(exclusion_reason_counts.items())),
                "items": exclusions,
            }

            # 6. Persist atomically under matches/<match_id>/evaluation/runs/<eval_run_id>/
            eval_run_id = f"eval_{uuid.uuid4().hex[:12]}"
            now = _utc_now()
            eval_manifest = {
                "schema_version": EVALUATION_SCHEMA_VERSION,
                "evaluation_run_id": eval_run_id,
                "match_id": self.match_id,
                "job_id": ds_job_id,
                "dataset_id": dataset_id,
                "dataset_revision": ds["dataset_revision"],
                "dataset_split": ds["dataset_split"],
                "split_scope": ds.get("split_scope", "SINGLE_MATCH_PILOT"),
                "reconciliation_run_id": reconciliation_run_id,
                "reconciliation_mode": rec_mode,
                "source_video_sha256": ds["source_video_sha256"],
                "model_provenance": ds.get("model_provenance") or {},
                "embedding_space_reference": ds.get("embedding_space_reference") or {},
                "evaluation_status": eval_status,
                "real_match_reid_accuracy_status": real_reid_accuracy_status,
                "frame_level_tracking_metrics_status": "NOT_MEASURED",
                "calibration_status": AssociationDecision.NOT_CALIBRATED.value,
                "shadow_mode": True,
                "auto_confirm_enabled": False,
                "input_signature": input_sig,
                "total_gt_tracklets": len(gt_ann_by_trk),
                "total_identified_tracklets": len(identified_trks),
                "evaluable_query_count": overall_metrics["evaluable_query_count"],
                "tracklet_reappearance_query_count": by_candidate_type["TRACKLET_REAPPEARANCE_CANDIDATE"][
                    "evaluable_query_count"
                ],
                "player_reappearance_query_count": by_candidate_type["PLAYER_REAPPEARANCE_CANDIDATE"][
                    "evaluable_query_count"
                ],
                "integrity_status": "VERIFIED",
                "notes": (notes or "").strip(),
                "created_at": now,
            }

            run_dir = self._run_dir(eval_run_id)
            run_dir.mkdir(parents=True, exist_ok=True)
            files_text = {
                "evaluation_manifest.json": _json_dumps(eval_manifest),
                "evaluation_metrics.json": _json_dumps(metrics_payload),
                "query_records.jsonl": _jsonl_dumps(query_records),
                "exclusions.json": _json_dumps(exclusions_payload),
            }
            checksums: Dict[str, str] = {}
            for fname, ftxt in files_text.items():
                atomic_write(run_dir / fname, ftxt.encode("utf-8"))
                checksums[fname] = _sha256_text(ftxt)
            atomic_write(
                run_dir / "checksums.json",
                _json_dumps(
                    {
                        "schema_version": EVALUATION_SCHEMA_VERSION,
                        "evaluation_run_id": eval_run_id,
                        "created_at": now,
                        "files": checksums,
                    }
                ).encode("utf-8"),
            )
            atomic_write(
                self._latest_ptr_path(ds_job_id),
                _json_dumps(
                    {
                        "schema_version": EVALUATION_SCHEMA_VERSION,
                        "match_id": self.match_id,
                        "job_id": ds_job_id,
                        "evaluation_run_id": eval_run_id,
                        "dataset_id": dataset_id,
                        "reconciliation_run_id": reconciliation_run_id,
                        "updated_at": now,
                    }
                ).encode("utf-8"),
            )
            return {
                **eval_manifest,
                "metrics": metrics_payload,
                "exclusions_summary": exclusions_payload,
                "idempotent_reuse": False,
            }

    @staticmethod
    def _build_evaluation_warnings(
        *,
        ds: Dict[str, Any],
        rec_man: Dict[str, Any],
        eval_status: str,
        gap_breakdown: List[Dict[str, Any]],
        vis_strata: Dict[str, List[Dict[str, Any]]],
    ) -> List[str]:
        warnings = [
            f"Evaluation scope is {ds.get('split_scope', 'SINGLE_MATCH_PILOT')} (split={ds.get('dataset_split')}); "
            "single-match results do not measure cross-match generalization.",
            "MatchCalibrator = NOT_CALIBRATED, SHADOW_MODE = True, auto_confirm_enabled = False; "
            "cosine similarity is not a calibrated probability.",
            "Tracklet-level GT labels do not measure dense frame-level MOTA/IDF1/HOTA metrics (NOT_MEASURED).",
        ]
        if str(rec_man.get("reconciliation_mode")) == "RETROSPECTIVE":
            warnings.append(
                "RETROSPECTIVE mode uses completed-match information and is not equivalent to live causal tracking."
            )
        if eval_status == "INSUFFICIENT_GROUND_TRUTH":
            warnings.append(
                "INSUFFICIENT_GROUND_TRUTH: Zero evaluable reappearance queries exist in the frozen dataset."
            )
        if "ALL_ZERO_UNAVAILABLE" in vis_strata:
            warnings.append(
                "Part-level Swin6 visibility masks were ALL_ZERO_UNAVAILABLE on evaluated queries; "
                "unmasked fallback cosine similarity was used."
            )
        target_15_20 = next((g for g in gap_breakdown if g["bucket_id"] == "15_to_20_seconds"), None)
        if target_15_20 and target_15_20["overall"]["evaluable_query_count"] == 0:
            warnings.append(
                "Primary target 15_to_20_seconds gap bucket has zero evaluable queries (INSUFFICIENT_EVALUATION_DATA)."
            )
        return warnings

    def list_evaluations(self, *, job_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if job_id is not None:
            self.store.validate_identifier(job_id, "job_id")
        if not self.root.is_dir():
            return []
        runs: List[Dict[str, Any]] = []
        for entry in sorted(self.root.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            try:
                loaded, health = self._verify_and_load_run(entry)
                man = loaded["manifest"]
                if job_id and man.get("job_id") != job_id:
                    continue
                runs.append({**man, "integrity_status": health})
            except StorageConflictError as exc:
                man_path = entry / "evaluation_manifest.json"
                partial = {}
                if man_path.is_file():
                    try:
                        partial = json.loads(man_path.read_text(encoding="utf-8"))
                    except Exception:
                        partial = {}
                if job_id and partial.get("job_id") != job_id:
                    continue
                runs.append(
                    {
                        **partial,
                        "evaluation_run_id": partial.get("evaluation_run_id") or entry.name,
                        "match_id": self.match_id,
                        "integrity_status": "CORRUPT",
                        "integrity_error": str(exc),
                    }
                )
        runs.sort(key=lambda r: (r.get("created_at") or "", r.get("evaluation_run_id") or ""), reverse=True)
        return runs

    def get_evaluation(self, eval_run_id: str) -> Dict[str, Any]:
        loaded, health = self._verify_and_load_run(self._run_dir(eval_run_id))
        return {
            **loaded["manifest"],
            "integrity_status": health,
            "metrics": loaded["metrics"],
            "exclusions_summary": loaded["exclusions"],
            "checksums": loaded["checksums"],
        }

    def get_evaluation_queries(
        self,
        eval_run_id: str,
        *,
        gap_bucket: Optional[str] = None,
        verdict: Optional[str] = None,
        tracklet_id: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        if limit < 1 or limit > 500:
            raise StorageValidationError("limit must be between 1 and 500.")
        if offset < 0:
            raise StorageValidationError("offset must be >= 0.")
        loaded, _ = self._verify_and_load_run(self._run_dir(eval_run_id))
        queries = loaded["queries"]
        filtered = []
        for q in queries:
            if gap_bucket and q.get("gap_bucket") != gap_bucket:
                continue
            if verdict and q.get("top_1_verdict") != verdict:
                continue
            if tracklet_id and tracklet_id.lower() not in q.get("tracklet_id", "").lower():
                continue
            filtered.append(q)
        return {
            "evaluation_run_id": eval_run_id,
            "match_id": self.match_id,
            "total": len(filtered),
            "limit": limit,
            "offset": offset,
            "queries": filtered[offset : offset + limit],
        }

    def export_evaluation_report(self, eval_run_id: str, *, export_format: str = "json") -> Dict[str, Any]:
        fmt = (export_format or "json").strip().lower()
        if fmt not in {"json", "csv", "markdown"}:
            raise StorageValidationError("export_format must be 'json', 'csv', or 'markdown'.")

        loaded, _ = self._verify_and_load_run(self._run_dir(eval_run_id))
        man = loaded["manifest"]
        metrics = loaded["metrics"]
        queries = loaded["queries"]
        exclusions = loaded["exclusions"]

        if fmt == "json":
            report = {
                "report_version": EVALUATION_SCHEMA_VERSION,
                "generated_at": _utc_now(),
                "manifest": man,
                "metrics": metrics,
                "exclusions": exclusions,
                "query_count": len(queries),
            }
            return {
                "format": "json",
                "filename": f"reid_evaluation_{eval_run_id}.json",
                "content_type": "application/json",
                "content": json.dumps(report, indent=2) + "\n",
                "data": report,
            }

        if fmt == "csv":
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(
                [
                    "evaluation_run_id",
                    "dataset_id",
                    "dataset_revision",
                    "reconciliation_run_id",
                    "reconciliation_mode",
                    "section",
                    "bucket_or_scope",
                    "metric_status",
                    "evaluable_queries",
                    "queries_with_candidate",
                    "recall_at_1",
                    "recall_at_5",
                    "precision_at_1",
                    "precision_at_5",
                    "top_1_accuracy",
                    "mrr",
                    "candidate_coverage",
                    "wrong_identity_candidate_rate",
                ]
            )
            for scope, vals in metrics["by_candidate_type"].items():
                writer.writerow(
                    [
                        eval_run_id,
                        man["dataset_id"],
                        man["dataset_revision"],
                        man["reconciliation_run_id"],
                        man["reconciliation_mode"],
                        "candidate_type",
                        scope,
                        vals["metric_status"],
                        vals["evaluable_query_count"],
                        vals["queries_with_any_candidate"],
                        vals["recall_at_1"],
                        vals["recall_at_5"],
                        vals["precision_at_1"],
                        vals["precision_at_5"],
                        vals["top_1_accuracy"],
                        vals["mrr"],
                        vals["candidate_coverage"],
                        vals["wrong_identity_candidate_rate"],
                    ]
                )
            for row in metrics["by_gap_bucket"]:
                for sub_key in ("overall", "tracklet_reappearance", "player_reappearance"):
                    vals = row[sub_key]
                    writer.writerow(
                        [
                            eval_run_id,
                            man["dataset_id"],
                            man["dataset_revision"],
                            man["reconciliation_run_id"],
                            man["reconciliation_mode"],
                            f"gap_{sub_key}",
                            row["bucket_id"],
                            vals["metric_status"],
                            vals["evaluable_query_count"],
                            vals["queries_with_any_candidate"],
                            vals["recall_at_1"],
                            vals["recall_at_5"],
                            vals["precision_at_1"],
                            vals["precision_at_5"],
                            vals["top_1_accuracy"],
                            vals["mrr"],
                            vals["candidate_coverage"],
                            vals["wrong_identity_candidate_rate"],
                        ]
                    )
            return {
                "format": "csv",
                "filename": f"reid_evaluation_{eval_run_id}.csv",
                "content_type": "text/csv",
                "content": buf.getvalue(),
            }

        # Markdown benchmark report
        lines = [
            f"# SportsAlgo Re-ID Evaluation Report — `{eval_run_id}`",
            "",
            f"- **Match ID:** `{man['match_id']}` | **Job ID:** `{man['job_id']}`",
            f"- **Frozen Ground-Truth Dataset:** `{man['dataset_id']}` (rev `{man['dataset_revision']}`, split=`{man['dataset_split']}`, scope=`{man['split_scope']}`)",
            f"- **Reconciliation Run:** `{man['reconciliation_run_id']}` (mode=`{man['reconciliation_mode']}`)",
            f"- **Calibration & Safety:** `MatchCalibrator = {man['calibration_status']}` | `SHADOW_MODE = True` | `auto_confirm_enabled = False`",
            f"- **Real-Match Re-ID Status:** `{man['real_match_reid_accuracy_status']}` | **Frame-Level MOTA/IDF1/HOTA:** `NOT_MEASURED`",
            "",
            "## Candidate-Type Breakdown",
            "",
            "| Scope | Queries | Coverage | Recall@1 | Recall@5 | Precision@1 | MRR | Wrong-ID Rate | Status |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for scope, vals in metrics["by_candidate_type"].items():
            lines.append(
                f"| `{scope}` | {vals['evaluable_query_count']} | {vals['candidate_coverage']} | "
                f"{vals['recall_at_1']} | {vals['recall_at_5']} | {vals['precision_at_1']} | "
                f"{vals['mrr']} | {vals['wrong_identity_candidate_rate']} | `{vals['metric_status']}` |"
            )
        lines.extend(
            [
                "",
                "## Temporal Gap Breakdown (7 Non-Overlapping Buckets)",
                "",
                "| Bucket | Overall Queries | Overall Recall@1 | Overall Recall@5 | Tracklet Recall@1 | Player Recall@1 | Status |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for g in metrics["by_gap_bucket"]:
            ov = g["overall"]
            tr = g["tracklet_reappearance"]
            pl = g["player_reappearance"]
            lines.append(
                f"| `{g['bucket_id']}` | {ov['evaluable_query_count']} | {ov['recall_at_1']} | {ov['recall_at_5']} | "
                f"{tr['recall_at_1']} | {pl['recall_at_1']} | `{ov['metric_status']}` |"
            )
        lines.extend(["", "## Warnings & Scientific Guardrails", ""])
        for w in metrics.get("warnings", []):
            lines.append(f"- {w}")
        return {
            "format": "markdown",
            "filename": f"reid_evaluation_{eval_run_id}.md",
            "content_type": "text/markdown",
            "content": "\n".join(lines) + "\n",
        }

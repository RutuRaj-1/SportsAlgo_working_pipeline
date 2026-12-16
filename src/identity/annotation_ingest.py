"""Phase 7C: ingest a blind annotation-pack export into the existing ground-truth service (DRAFT datasets only).

The blind pack (built outside Git) shows a reviewer tracklet crops, context frames and clips under neutral task IDs,
with no predictions, scores, candidate links, proposals or canonical identities. Its exported JSON is validated here
and applied through ``GroundTruthAnnotationService`` exactly as the ground-truth API would (identities created on
demand, one annotation event per changed tracklet). Re-importing the same export is idempotent; a changed label
becomes a new annotation revision with its change reason. Freezing is never done here: it stays an explicit,
separate action through the existing freeze endpoint after coverage review.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional

from pydantic import BaseModel, Field

from src.storage import LocalStorageService
from src.storage.local_store import StorageConflictError, StorageValidationError

from .ground_truth import (GroundTruthAnnotationConfidence, GroundTruthAnnotationService, GroundTruthConditionTag,
                           GroundTruthLabelStatus)

EXPORT_SCHEMA = "sportsalgo.blind_annotation_export.v1"
GT_KEY_RE = re.compile(r"^GT_PLAYER_[A-Z0-9_]{1,40}$")
EXPOSURES = ("NONE", "PHASE_7A_CANDIDATE_REVIEW", "PHASE_7B_PROPOSAL_PACK", "OTHER_PREDICTIONS")


class ExportLabel(BaseModel):
    task_id: str = Field(..., min_length=1, max_length=40)
    tracklet_id: str = Field(..., min_length=1, max_length=64)
    label_status: str
    gt_identity_key: Optional[str] = None
    confidence: str = "MEDIUM"
    note: str = Field("", max_length=2000)
    condition_tags: List[str] = Field(default_factory=list)


class AnnotationExport(BaseModel):
    schema_: str = Field(..., alias="schema")
    pack_id: str = Field(..., min_length=1, max_length=120)
    match_id: str
    job_id: str
    annotator_id: str = Field(..., min_length=1, max_length=120)
    prediction_exposure: str = "NONE"
    exposure_note: str = Field("", max_length=2000)
    labels: List[ExportLabel] = Field(default_factory=list)
    players: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


def validate_export(data: Mapping[str, Any], task_map: Mapping[str, str]) -> AnnotationExport:
    """Strict validation. ``task_map``: task_id -> tracklet_id from the pack manifest (blind task identity)."""
    export = AnnotationExport.model_validate(data)
    problems: List[str] = []
    if export.schema_ != EXPORT_SCHEMA:
        problems.append(f"schema must be {EXPORT_SCHEMA}")
    if export.prediction_exposure not in EXPOSURES:
        problems.append(f"prediction_exposure must be one of {EXPOSURES}")
    if export.annotator_id.strip().lower() in {"", "reviewer", "your name", "[your name]", "name"}:
        problems.append("annotator_id must be the real reviewer name")
    statuses = {s.value for s in GroundTruthLabelStatus}
    confidences = {c.value for c in GroundTruthAnnotationConfidence}
    tags = {t.value for t in GroundTruthConditionTag}
    seen: Dict[str, str] = {}
    for label in export.labels:
        where = f"{label.task_id}/{label.tracklet_id}"
        if task_map.get(label.task_id) != label.tracklet_id:
            problems.append(f"{where}: task does not belong to this pack")
        if label.tracklet_id in seen:
            problems.append(f"{where}: duplicate label (also {seen[label.tracklet_id]})")
        seen[label.tracklet_id] = label.task_id
        if label.label_status not in statuses:
            problems.append(f"{where}: unsupported label_status {label.label_status}")
        if label.confidence not in confidences:
            problems.append(f"{where}: unsupported confidence {label.confidence}")
        if set(label.condition_tags) - tags:
            problems.append(f"{where}: unsupported condition tags {sorted(set(label.condition_tags) - tags)}")
        if label.label_status == GroundTruthLabelStatus.IDENTIFIED.value:
            if not label.gt_identity_key or not GT_KEY_RE.match(label.gt_identity_key):
                problems.append(f"{where}: IDENTIFIED needs a GT_PLAYER_<id> label")
        elif label.gt_identity_key:
            problems.append(f"{where}: only IDENTIFIED tracklets carry a player label")
    if problems:
        raise StorageValidationError("Annotation export rejected: " + "; ".join(problems[:20]))
    return export


def ingest_export(store: LocalStorageService, data: Mapping[str, Any], task_map: Mapping[str, str], *,
                  dataset_split: str = "PILOT", dataset_id: Optional[str] = None) -> Dict[str, Any]:
    """Apply a validated export to a DRAFT dataset (created when ``dataset_id`` is None). Never freezes."""
    export = validate_export(data, task_map)
    service = GroundTruthAnnotationService(export.match_id, store=store)
    if dataset_id is None:
        note = (f"Blind annotation pack {export.pack_id}; prediction_exposure={export.prediction_exposure}"
                + (f" ({export.exposure_note})" if export.exposure_note else ""))
        dataset = service.create_dataset(export.job_id, annotator_id=export.annotator_id, dataset_split=dataset_split,
                                         notes=note)
        dataset_id = dataset["dataset_id"]
    dataset = service.get_dataset(dataset_id)
    if dataset["dataset_status"] != "DRAFT":
        raise StorageConflictError(f"Dataset {dataset_id} is {dataset['dataset_status']}; create a new revision first.")
    if dataset["job_id"] != export.job_id:
        raise StorageValidationError("Export job does not match the dataset job.")
    existing_keys = {i["gt_identity_key"] for i in dataset["identities"]}
    created = []
    for key in sorted({l.gt_identity_key for l in export.labels if l.gt_identity_key} - existing_keys):
        player = export.players.get(key, {})
        service.create_identity(dataset_id, annotator_id=export.annotator_id, gt_identity_key=key,
                                display_label=player.get("display_label"), annotation_notes=player.get("note", ""))
        created.append(key)
    current = {a["tracklet_id"]: a for a in dataset["annotations"]}
    applied, unchanged = 0, 0
    for label in sorted(export.labels, key=lambda l: l.tracklet_id):
        prev = current.get(label.tracklet_id)
        note = label.note.strip()   # the service stores notes stripped; compare the stored form (idempotent re-import)
        if prev and prev.get("label_status") == label.label_status and prev.get("gt_identity_key") == label.gt_identity_key \
                and prev.get("annotation_confidence") == label.confidence and (prev.get("annotation_note") or "") == note \
                and sorted(prev.get("condition_tags") or []) == sorted(label.condition_tags):
            unchanged += 1
            continue
        service.annotate_tracklet(dataset_id, label.tracklet_id, annotator_id=export.annotator_id,
                                  label_status=label.label_status, gt_identity_key=label.gt_identity_key,
                                  annotation_confidence=label.confidence, annotation_note=note,
                                  condition_tags=label.condition_tags,
                                  change_reason=f"blind pack {export.pack_id} task {label.task_id}")
        applied += 1
    return {"dataset_id": dataset_id, "dataset_status": "DRAFT", "identities_created": created,
            "annotations_applied": applied, "annotations_unchanged": unchanged,
            "completeness": service.get_completeness_summary(dataset_id)}


__all__ = ["EXPORT_SCHEMA", "EXPOSURES", "ingest_export", "validate_export"]

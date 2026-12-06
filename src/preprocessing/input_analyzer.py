"""Coordinator orchestrating match context, asset integrity, video, reference, and readiness checks."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Callable, Optional

from src.storage.local_store import LocalStorageService

from .asset_integrity import check_asset_integrity
from .input_schemas import (
    INPUT_ANALYZER_VERSION,
    INPUT_ANALYSIS_SCHEMA_VERSION,
    InputAnalysisManifest,
    SamplingConfig,
)
from .knowledge_validator import analyze_match_context
from .readiness_assessor import analyze_consistency, assess_readiness
from .reference_inspector import inspect_references
from .video_inspector import inspect_video

StageHook = Callable[[str, str], None]


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class MatchInputAnalyzer:
    """Cohesive orchestrator for Prompt 04 input intelligence & pre-processing."""

    def __init__(self, store: LocalStorageService) -> None:
        self.store = store

    def analyze_match_inputs(
        self,
        match_id: str,
        *,
        analysis_id: str,
        job_id: Optional[str] = None,
        sampling_config: Optional[SamplingConfig] = None,
        on_stage: Optional[StageHook] = None,
    ) -> dict:
        """
        Execute full bounded input intelligence pass and persist artifacts under
        matches/<match_id>/preprocessing/runs/<analysis_id>/.
        Never alters original uploaded video or reference assets.
        """
        hook = on_stage or (lambda _evt, _msg: None)

        hook("input_validation_started", "Validating match manifest, asset integrity, and knowledge files.")
        match = self.store.get_match(match_id)
        video_meta = self.store.get_video_metadata(match_id)
        ref_manifest = self.store._read_ref_manifest_unlocked(match_id)
        knowledge = self.store.get_operator_knowledge(match_id)
        run_dir: Path = self.store.allocate_preprocessing_run_dir(match_id, analysis_id)

        integrity = check_asset_integrity(self.store, match_id, video_meta, ref_manifest)

        # Stage 1: Video Inspection
        hook("video_inspection_started", "Inspecting active match video metadata and sampling representative frames.")
        video_res = inspect_video(
            self.store,
            match_id,
            video_meta,
            run_dir,
            sampling_config=sampling_config,
        )
        hook(
            "video_inspection_completed",
            f"Video inspection finished (readable={video_res.readable}, sampled={video_res.sampled_frame_count}).",
        )

        # Stage 2: Reference Inspection
        hook("reference_inspection_started", "Inspecting optional reference images, checksums, and visual properties.")
        ref_res = inspect_references(
            self.store,
            match,
            ref_manifest,
            integrity,
            run_dir,
        )
        hook(
            "reference_inspection_completed",
            f"Reference inspection finished ({ref_res.readable_references}/{ref_res.total_references} readable).",
        )

        # Stage 3: Knowledge & Match Context Validation
        ctx_res = analyze_match_context(match, ref_manifest, knowledge)
        hook(
            "knowledge_validation_completed",
            f"Context validated for format='{ctx_res.competition_format}', condition='{ctx_res.identification_conditions}'.",
        )

        # Stage 4: Consistency & Readiness Assessment
        consistency_res = analyze_consistency(match, ref_manifest, knowledge, ref_res, integrity)
        readiness_res = assess_readiness(match, ctx_res, video_res, ref_res, consistency_res)
        hook(
            "readiness_assessment_completed",
            f"Readiness assessed as {readiness_res.state.value} ({readiness_res.rule_id}).",
        )

        warning_messages = [w.message for w in readiness_res.warnings]
        error_messages = [b.message for b in readiness_res.blocking_issues]

        created_at = _utc_now()
        manifest = InputAnalysisManifest(
            schema_version=INPUT_ANALYSIS_SCHEMA_VERSION,
            analyzer_version=INPUT_ANALYZER_VERSION,
            analysis_id=analysis_id,
            job_id=job_id,
            match_id=match_id,
            created_at=created_at,
            source_video_sha256=video_res.sha256 or (video_meta.sha256 if video_meta else None),
            source_video_relative_path=video_res.relative_path,
            reference_checksums={a.asset_id: a.sha256 for a in ref_manifest.assets},
            match_context_snapshot=match.model_dump(mode="json"),
            operator_knowledge_snapshot=knowledge.model_dump(mode="json"),
            sampling_config=video_res.sampling_config,
            readiness=readiness_res,
            contact_sheet_ref=video_res.contact_sheet_relative_path,
            warnings=warning_messages,
            errors=error_messages,
            is_stale=False,
        )

        artifacts = {
            "input_analysis.json": manifest.model_dump(mode="json"),
            "context_analysis.json": ctx_res.model_dump(mode="json"),
            "reference_analysis.json": ref_res.model_dump(mode="json"),
            "video_analysis.json": video_res.model_dump(mode="json"),
            "consistency_report.json": consistency_res.model_dump(mode="json"),
        }
        run_summary = {
            "analysis_id": analysis_id,
            "job_id": job_id,
            "created_at": created_at,
            "analyzer_version": INPUT_ANALYZER_VERSION,
            "readiness_state": readiness_res.state.value,
            "video_ready": readiness_res.video_ready,
            "reference_ready": readiness_res.reference_ready,
            "warning_count": len(warning_messages),
            "error_count": len(error_messages),
            "is_stale": False,
        }

        self.store.write_preprocessing_artifacts(
            match_id,
            analysis_id,
            artifacts=artifacts,
            run_summary=run_summary,
        )
        hook("artifacts_saved", f"Persisted preprocessing artifacts under runs/{analysis_id}/.")

        bundle = self.store.get_preprocessing_run(match_id, analysis_id)
        return bundle

"""Consistency analysis & deterministic rule-based Input Readiness Assessment."""

from __future__ import annotations

from typing import Dict, List

from src.storage.schemas import MatchManifest, OperatorKnowledge, ReferenceManifest

from .input_schemas import (
    AssetIntegrityReport,
    ConsistencyRelationship,
    ConsistencyReport,
    ContextAnalysisResult,
    FindingSeverity,
    ReadinessAssessment,
    ReadinessState,
    ReferenceAnalysisResult,
    ValidationFinding,
    VideoAnalysisResult,
)


def analyze_consistency(
    match: MatchManifest,
    ref_manifest: ReferenceManifest,
    knowledge: OperatorKnowledge,
    ref_analysis: ReferenceAnalysisResult,
    integrity: AssetIntegrityReport,
) -> ConsistencyReport:
    """
    Build structured evidence relationships across operator assets and detect
    contradictions/gaps without making unverified auto-corrections.
    """
    relationships: List[ConsistencyRelationship] = []
    contradictions: List[ValidationFinding] = []
    warnings: List[ValidationFinding] = []

    valid_teams = {match.team_a, match.team_b, "Both / Match Wide"}
    jersey_assignments: Dict[tuple[str, str], List[tuple[str, str]]] = {}

    if (knowledge.operator_notes or "").strip():
        relationships.append(
            ConsistencyRelationship(
                relation_type="operator_note_match",
                subject_id=match.match_id,
                target_label=match.name,
                description="Operator notes linked to match context.",
            )
        )

    for asset in ref_manifest.assets:
        if asset.team:
            if asset.team not in valid_teams:
                contradictions.append(
                    ValidationFinding(
                        code="INVALID_TEAM_REFERENCE",
                        severity=FindingSeverity.WARNING,
                        category="consistency",
                        asset_id=asset.asset_id,
                        message=(
                            f"Reference '{asset.original_filename}' ({asset.asset_id}) targets "
                            f"unknown team '{asset.team}', expected '{match.team_a}' or '{match.team_b}'."
                        ),
                        blocks_reference_workflows=True,
                        recommended_action="Update or re-upload reference with Team A, Team B, or Both / Match Wide.",
                    )
                )
            else:
                relationships.append(
                    ConsistencyRelationship(
                        relation_type="reference_team_link",
                        subject_id=asset.asset_id,
                        target_label=asset.team,
                        description=f"{asset.category} associated with {asset.team}.",
                    )
                )
        else:
            warnings.append(
                ValidationFinding(
                    code="UNASSIGNED_REFERENCE_TEAM",
                    severity=FindingSeverity.WARNING,
                    category="consistency",
                    asset_id=asset.asset_id,
                    message=f"Reference '{asset.original_filename}' ({asset.asset_id}) has no team association.",
                )
            )

        if asset.player_name:
            relationships.append(
                ConsistencyRelationship(
                    relation_type="reference_player_link",
                    subject_id=asset.asset_id,
                    target_label=asset.player_name,
                    description=f"Player reference associated with '{asset.player_name}'.",
                )
            )

        if asset.jersey_number:
            if asset.player_name:
                relationships.append(
                    ConsistencyRelationship(
                        relation_type="player_jersey_link",
                        subject_id=asset.asset_id,
                        target_label=f"{asset.team or 'Unassigned'} #{asset.jersey_number}",
                        description=f"Jersey #{asset.jersey_number} associated with '{asset.player_name}'.",
                    )
                )
                if asset.team in {match.team_a, match.team_b}:
                    jersey_assignments.setdefault(
                        (asset.team, asset.jersey_number.strip()), []
                    ).append((asset.asset_id, asset.player_name.strip()))
            else:
                warnings.append(
                    ValidationFinding(
                        code="JERSEY_WITHOUT_PLAYER_NAME",
                        severity=FindingSeverity.WARNING,
                        category="consistency",
                        asset_id=asset.asset_id,
                        message=f"Jersey #{asset.jersey_number} entered on '{asset.original_filename}' without a player name.",
                    )
                )

    for (team, num), assigned in jersey_assignments.items():
        distinct_names = {p.lower() for _, p in assigned}
        if len(distinct_names) > 1:
            contradictions.append(
                ValidationFinding(
                    code="DUPLICATE_JERSEY_NUMBER_IN_TEAM",
                    severity=FindingSeverity.WARNING,
                    category="consistency",
                    message=(
                        f"Multiple distinct players assigned jersey #{num} on team '{team}': "
                        f"{', '.join(sorted({p for _, p in assigned}))}."
                    ),
                    blocks_reference_workflows=True,
                    recommended_action="Clarify or correct conflicting jersey numbers on reference records.",
                )
            )

    if match.has_reference_images and len(ref_manifest.assets) == 0:
        warnings.append(
            ValidationFinding(
                code="CONTRADICTORY_REFERENCE_FLAG",
                severity=FindingSeverity.WARNING,
                category="consistency",
                message="Match manifest indicates references are expected/present, but references/manifest.json has 0 assets.",
            )
        )

    for item in ref_analysis.items:
        if item.integrity_status in {"missing", "corrupt", "invalid"}:
            contradictions.append(
                ValidationFinding(
                    code="ASSET_INTEGRITY_ERROR",
                    severity=FindingSeverity.WARNING,
                    category="consistency",
                    asset_id=item.asset_id,
                    message=f"Reference asset '{item.original_filename}' ({item.asset_id}) failed integrity ({item.integrity_status}).",
                    blocks_reference_workflows=True,
                )
            )

    if integrity.duplicate_groups:
        for dg in integrity.duplicate_groups:
            warnings.append(
                ValidationFinding(
                    code="DUPLICATE_REFERENCE_CONTENT",
                    severity=FindingSeverity.WARNING,
                    category="consistency",
                    message=f"Duplicate file content across asset IDs: {', '.join(dg.asset_ids)}.",
                )
            )

    return ConsistencyReport(
        match_id=match.match_id,
        relationships=relationships,
        contradictions=contradictions,
        warnings=warnings,
    )


def assess_readiness(
    match: MatchManifest,
    context: ContextAnalysisResult,
    video: VideoAnalysisResult,
    refs: ReferenceAnalysisResult,
    consistency: ConsistencyReport,
) -> ReadinessAssessment:
    """
    Deterministic input readiness evaluation.
    Missing optional references never block video-only tracking when video is readable.
    """
    all_findings: List[ValidationFinding] = (
        list(video.findings)
        + list(refs.findings)
        + list(context.findings)
        + list(consistency.contradictions)
        + list(consistency.warnings)
    )

    blocking = [f for f in all_findings if f.severity == FindingSeverity.BLOCKING or f.blocks_video_processing]
    warnings = [f for f in all_findings if f not in blocking and f.severity == FindingSeverity.WARNING]

    video_ready = bool(video.file_exists and video.readable and video.decode_verified_count > 0 and not blocking)
    has_contradictions = len(consistency.contradictions) > 0

    cond = match.player_identification_conditions
    team_a_present = any(i.readable and i.team == match.team_a for i in refs.items)
    team_b_present = any(i.readable and i.team == match.team_b for i in refs.items)
    both_teams_covered = team_a_present and team_b_present
    bibs_count = refs.counts_by_group.get("bibs", 0)
    kits_count = refs.counts_by_group.get("kits", 0) + refs.counts_by_group.get("team_a", 0) + refs.counts_by_group.get("team_b", 0)

    supporting_evidence = [
        f"Match identification condition: {cond} (competition format: {match.competition_format})",
        f"Video decode check: {video.decode_verified_count} sampled frame(s) verified"
        if video.readable
        else "Video decode check failed or missing",
        f"Readable references: {refs.readable_references} of {refs.total_references}",
    ]

    recommended_actions = list(
        dict.fromkeys(f.recommended_action for f in all_findings if f.recommended_action)
    )

    # Context completeness label (purely descriptive categorical state)
    if refs.readable_references > 0 and context.roster_available and context.operator_notes_available:
        context_completeness = "Rich Context"
    elif refs.readable_references > 0 or context.roster_available or context.operator_notes_available:
        context_completeness = "Partial Optional Context"
    else:
        context_completeness = "Video-Only Minimal Context"

    # Rule 1: BLOCKED if video missing/unreadable or any blocking error
    if not video_ready:
        return ReadinessAssessment(
            state=ReadinessState.BLOCKED,
            rule_id="RULE_VIDEO_BLOCKED",
            rule_explanation="Video processing is blocked because no valid, readable match video passed container and frame-decode verification.",
            video_ready=False,
            reference_ready=False,
            context_completeness=context_completeness,
            blocking_issues=blocking,
            warnings=warnings,
            missing_optional_information=context.missing_optional_information,
            recommended_actions=recommended_actions or ["Upload a valid, readable MP4/MOV/MKV/AVI match video."],
            supporting_evidence=supporting_evidence,
        )

    # Rule 2: NEEDS_OPERATOR_REVIEW when corrupt/missing/contradictory assets exist alongside valid video
    if has_contradictions or refs.invalid_or_missing_references > 0:
        return ReadinessAssessment(
            state=ReadinessState.NEEDS_OPERATOR_REVIEW,
            rule_id="RULE_ASSET_OR_METADATA_CONTRADICTION",
            rule_explanation="Match video is readable, but corrupt/missing reference files or contradictory team/jersey metadata need operator review.",
            video_ready=True,
            reference_ready=False,
            context_completeness=context_completeness,
            blocking_issues=[],
            warnings=warnings,
            missing_optional_information=context.missing_optional_information,
            recommended_actions=recommended_actions or ["Inspect and resolve flagged reference integrity or metadata warnings."],
            supporting_evidence=supporting_evidence,
        )

    # Rule 3: Condition-specific reference assessment (missing optional refs NEVER block video processing)
    if cond == "No Standard Kit":
        return ReadinessAssessment(
            state=ReadinessState.READY,
            rule_id="RULE_NO_STANDARD_KIT_VIDEO_READY",
            rule_explanation="Video passed integrity and sampling checks; No Standard Kit does not expect kit/jersey references.",
            video_ready=True,
            reference_ready=True,
            context_completeness=context_completeness,
            blocking_issues=[],
            warnings=warnings,
            missing_optional_information=context.missing_optional_information,
            recommended_actions=recommended_actions,
            supporting_evidence=supporting_evidence,
        )

    if cond == "Mixed Equipment":
        if bibs_count > 0 and kits_count > 0 and both_teams_covered:
            return ReadinessAssessment(
                state=ReadinessState.READY,
                rule_id="RULE_MIXED_EQUIPMENT_COMPLETE",
                rule_explanation="Video is readable and both kit and training bib references cover both teams cleanly.",
                video_ready=True,
                reference_ready=True,
                context_completeness=context_completeness,
                blocking_issues=[],
                warnings=warnings,
                missing_optional_information=context.missing_optional_information,
                recommended_actions=recommended_actions,
                supporting_evidence=supporting_evidence,
            )
        if refs.readable_references == 0 and not context.operator_notes_available:
            return ReadinessAssessment(
                state=ReadinessState.INSUFFICIENT_INFORMATION,
                rule_id="RULE_REFERENCE_CONTEXT_SPARSE",
                rule_explanation="Video processing is possible, but Mixed Equipment has zero reference assets or operator notes.",
                video_ready=True,
                reference_ready=False,
                context_completeness=context_completeness,
                blocking_issues=[],
                warnings=warnings,
                missing_optional_information=context.missing_optional_information,
                recommended_actions=recommended_actions + ["Upload kit and/or bib reference images for Team A and Team B if identity seeding is desired."],
                supporting_evidence=supporting_evidence,
            )
        return ReadinessAssessment(
            state=ReadinessState.PARTIALLY_READY,
            rule_id="RULE_MIXED_EQUIPMENT_PARTIAL",
            rule_explanation="Video is ready; Mixed Equipment has partial kit/bib references available.",
            video_ready=True,
            reference_ready=refs.readable_references > 0,
            context_completeness=context_completeness,
            blocking_issues=[],
            warnings=warnings,
            missing_optional_information=context.missing_optional_information,
            recommended_actions=recommended_actions,
            supporting_evidence=supporting_evidence,
        )

    if cond in {"Standard Jerseys", "Training Bibs"}:
        req_count = bibs_count if cond == "Training Bibs" else kits_count
        if both_teams_covered and req_count >= 2:
            return ReadinessAssessment(
                state=ReadinessState.READY,
                rule_id="RULE_COMPLETE_TEAM_REFERENCES",
                rule_explanation=f"Video is readable and visual {cond} references cover both {match.team_a} and {match.team_b}.",
                video_ready=True,
                reference_ready=True,
                context_completeness=context_completeness,
                blocking_issues=[],
                warnings=warnings,
                missing_optional_information=context.missing_optional_information,
                recommended_actions=recommended_actions,
                supporting_evidence=supporting_evidence,
            )
        if refs.readable_references == 0 and not context.roster_available and not context.operator_notes_available:
            return ReadinessAssessment(
                state=ReadinessState.INSUFFICIENT_INFORMATION,
                rule_id="RULE_VIDEO_ONLY_NO_REFERENCES",
                rule_explanation=f"Video is valid for tracking, while optional {cond} reference images and roster notes are absent.",
                video_ready=True,
                reference_ready=False,
                context_completeness=context_completeness,
                blocking_issues=[],
                warnings=warnings,
                missing_optional_information=context.missing_optional_information,
                recommended_actions=recommended_actions + [f"Optionally add {cond} photographs for {match.team_a} and {match.team_b}."],
                supporting_evidence=supporting_evidence,
            )
        return ReadinessAssessment(
            state=ReadinessState.PARTIALLY_READY,
            rule_id="RULE_PARTIAL_TEAM_REFERENCES",
            rule_explanation=f"Video is valid and ready; supplied {cond} references only partially cover both teams or optional metadata.",
            video_ready=True,
            reference_ready=refs.readable_references > 0,
            context_completeness=context_completeness,
            blocking_issues=[],
            warnings=warnings,
            missing_optional_information=context.missing_optional_information,
            recommended_actions=recommended_actions + [f"Add missing team/kit references if fuller coverage for both teams is desired."],
            supporting_evidence=supporting_evidence,
        )

    # Unknown condition fallback
    if refs.readable_references > 0:
        return ReadinessAssessment(
            state=ReadinessState.PARTIALLY_READY,
            rule_id="RULE_UNKNOWN_CONDITION_PARTIAL",
            rule_explanation="Video is readable and references exist, though the match identification condition is set to Unknown.",
            video_ready=True,
            reference_ready=True,
            context_completeness=context_completeness,
            blocking_issues=[],
            warnings=warnings,
            missing_optional_information=context.missing_optional_information,
            recommended_actions=recommended_actions + ["Specify whether players wear Standard Jerseys, Training Bibs, Mixed Equipment, or No Standard Kit."],
            supporting_evidence=supporting_evidence,
        )

    return ReadinessAssessment(
        state=ReadinessState.INSUFFICIENT_INFORMATION,
        rule_id="RULE_UNKNOWN_CONDITION_VIDEO_ONLY",
        rule_explanation="Video is readable for tracking; identification condition is Unknown and no references are attached.",
        video_ready=True,
        reference_ready=False,
        context_completeness=context_completeness,
        blocking_issues=[],
        warnings=warnings,
        missing_optional_information=context.missing_optional_information,
        recommended_actions=recommended_actions,
        supporting_evidence=supporting_evidence,
    )

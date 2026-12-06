"""Match context validation & identification condition profile interpretation."""

from __future__ import annotations

from src.storage.schemas import MatchManifest, OperatorKnowledge, ReferenceManifest

from .input_schemas import (
    ConditionProfileSummary,
    ContextAnalysisResult,
    FindingSeverity,
    ValidationFinding,
)

SUPPORTED_COMPETITION_FORMATS = {
    "Casual",
    "Friendly",
    "Training",
    "League",
    "Tournament",
}

SUPPORTED_IDENTIFICATION_CONDITIONS = {
    "Standard Jerseys",
    "Training Bibs",
    "Mixed Equipment",
    "No Standard Kit",
    "Unknown",
}


def build_condition_profile(
    condition: str,
    ref_manifest: ReferenceManifest,
    knowledge: OperatorKnowledge,
) -> ConditionProfileSummary:
    """
    Build a transparent interpretation profile for the operator's selected
    identification condition without mutating or overwriting the raw field.
    """
    present_cats = sorted({a.category for a in ref_manifest.assets if a.category})
    present_set = set(present_cats)

    if condition == "Standard Jerseys":
        expected = [
            "Jersey front photographs",
            "Jersey back photographs",
            "Team group photographs",
            "Individual player photographs",
        ]
        missing = [c for c in expected if c not in present_set]
        notes = [
            "Standard uniform appearance may support kit-separated tracking in Prompt 05 when team/jersey references are supplied.",
            "No automatic jersey OCR or player matching has been executed during pre-processing.",
        ]
        if knowledge.jersey_numbers:
            notes.append(f"Operator entered {len(knowledge.jersey_numbers)} jersey number metadata mapping(s).")
        return ConditionProfileSummary(
            selected_condition=condition,
            profile_title="Standard Jerseys Profile",
            summary="Match uses organized team jerseys; kit, team, and individual player references provide structured context when present.",
            expected_reference_categories=expected,
            present_reference_categories=present_cats,
            missing_recommended_categories=missing,
            guidance_notes=notes,
        )

    if condition == "Training Bibs":
        expected = ["Training bib references", "Team group photographs"]
        missing = [c for c in expected if c not in present_set]
        notes = [
            "Training bibs serve as the primary visible team indicator; underlying shirts may differ and do not establish team identity.",
            "Do not treat non-bib clothing references as bib color definitions.",
        ]
        return ConditionProfileSummary(
            selected_condition=condition,
            profile_title="Training Bibs Profile",
            summary="Match involves training bibs worn over arbitrary clothing; bib reference photos are prioritized over regular jersey assumptions.",
            expected_reference_categories=expected,
            present_reference_categories=present_cats,
            missing_recommended_categories=missing,
            guidance_notes=notes,
        )

    if condition == "Mixed Equipment":
        expected = [
            "Training bib references",
            "Jersey front photographs",
            "Team group photographs",
        ]
        missing = [c for c in expected if c not in present_set]
        notes = [
            "Kit/jersey references and training bib references remain strictly separated in the inventory and are never merged into one ambiguous group.",
        ]
        return ConditionProfileSummary(
            selected_condition=condition,
            profile_title="Mixed Equipment Profile",
            summary="Match combines standard jerseys and training bibs across participants; both reference families are cataloged separately.",
            expected_reference_categories=expected,
            present_reference_categories=present_cats,
            missing_recommended_categories=missing,
            guidance_notes=notes,
        )

    if condition == "No Standard Kit":
        expected = ["Individual player photographs", "Other match references"]
        missing = [c for c in expected if c not in present_set]
        notes = [
            "Standard jersey/kit references are not expected for informal or non-uniform sessions.",
            "Video tracking remains completely viable; individual player photos or operator notes remain strictly optional.",
        ]
        return ConditionProfileSummary(
            selected_condition=condition,
            profile_title="No Standard Kit Profile",
            summary="Participants wear non-uniform clothing; system will not require or force jersey-based identification strategies.",
            expected_reference_categories=expected,
            present_reference_categories=present_cats,
            missing_recommended_categories=missing,
            guidance_notes=notes,
        )

    # Unknown or unrecognized fallback
    notes = [
        "Identification conditions are marked Unknown; minimal assumptions are applied.",
        "Available references are inventoried without inferring hidden team uniforms or jersey conventions.",
    ]
    return ConditionProfileSummary(
        selected_condition=condition,
        profile_title="Unknown Identification Conditions",
        summary="Visual identification setup is unspecified; supplied references and video metadata are inventoried neutrally.",
        expected_reference_categories=[],
        present_reference_categories=present_cats,
        missing_recommended_categories=[],
        guidance_notes=notes,
    )


def analyze_match_context(
    match: MatchManifest,
    ref_manifest: ReferenceManifest,
    knowledge: OperatorKnowledge,
) -> ContextAnalysisResult:
    """Validate match context & operator knowledge without blocking on optional metadata."""
    findings: list[ValidationFinding] = []
    missing_optional: list[str] = []

    if match.competition_format not in SUPPORTED_COMPETITION_FORMATS:
        findings.append(
            ValidationFinding(
                code="UNRECOGNIZED_COMPETITION_FORMAT",
                severity=FindingSeverity.WARNING,
                category="context",
                message=f"Competition format '{match.competition_format}' is outside standard options.",
                blocks_video_processing=False,
            )
        )

    if match.player_identification_conditions not in SUPPORTED_IDENTIFICATION_CONDITIONS:
        findings.append(
            ValidationFinding(
                code="UNRECOGNIZED_IDENTIFICATION_CONDITION",
                severity=FindingSeverity.WARNING,
                category="context",
                message=f"Identification condition '{match.player_identification_conditions}' is non-standard.",
                blocks_video_processing=False,
            )
        )

    if match.team_a.strip().lower() == match.team_b.strip().lower():
        findings.append(
            ValidationFinding(
                code="IDENTICAL_TEAM_NAMES",
                severity=FindingSeverity.WARNING,
                category="context",
                message=f"Team A and Team B share the same label ('{match.team_a}').",
                blocks_video_processing=False,
                recommended_action="Verify distinct Team A and Team B names so team-level references remain unambiguous.",
            )
        )

    team_refs = [
        a for a in ref_manifest.assets if a.team in {match.team_a, match.team_b}
    ]
    player_refs = [
        a
        for a in ref_manifest.assets
        if a.player_name or a.category in {"Individual player photographs", "Face close-ups"}
    ]

    notes_present = bool((knowledge.operator_notes or "").strip())
    if not match.roster_available and not knowledge.roster:
        missing_optional.append("Player roster (optional)")
    if not notes_present:
        missing_optional.append("Operator match notes (optional)")
    if len(ref_manifest.assets) == 0:
        missing_optional.append("Visual reference photographs (optional)")
    if not knowledge.jersey_numbers and match.player_identification_conditions in {
        "Standard Jerseys",
        "Mixed Equipment",
    }:
        missing_optional.append("Jersey number metadata mappings (optional)")

    profile = build_condition_profile(
        match.player_identification_conditions, ref_manifest, knowledge
    )

    return ContextAnalysisResult(
        match_id=match.match_id,
        match_name=match.name,
        team_a=match.team_a,
        team_b=match.team_b,
        competition_format=match.competition_format,
        identification_conditions=match.player_identification_conditions,
        jersey_number_visibility=match.jersey_number_visibility,
        roster_available=bool(match.roster_available or knowledge.roster),
        operator_notes_available=notes_present,
        operator_notes_length=len((knowledge.operator_notes or "").strip()),
        team_references_count=len(team_refs),
        player_references_count=len(player_refs),
        jersey_number_entries_count=len(knowledge.jersey_numbers),
        missing_optional_information=missing_optional,
        condition_profile=profile,
        findings=findings,
    )

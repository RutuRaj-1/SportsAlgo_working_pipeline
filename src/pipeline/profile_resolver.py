"""Identification-condition profile resolver for SportsAlgo CV configuration."""

from __future__ import annotations

from typing import Dict, List
from pydantic import BaseModel, Field


class IdentificationProfile(BaseModel):
    """Structured translation from independent match condition -> verified CV pipeline profile."""

    condition: str
    jersey_mode: bool
    appearance_association_enabled: bool
    reid_embed_recommended: bool
    reid_app_consumer_enabled: bool
    aflink_app_lead_enabled: bool
    stage6_multicut_enabled: bool
    reid_app_unmasked_fallback: bool
    stage5_dedup_enabled: bool = True
    stage5_split_enabled: bool = False
    supported_stages: List[str] = Field(default_factory=list)
    unsupported_operations: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    decision_reasons: Dict[str, str] = Field(default_factory=dict)


def resolve_identification_profile(
    identification_condition: str,
    *,
    has_verified_swin6: bool,
    pipeline_id: str = "deep_eiou_swin6",
) -> IdentificationProfile:
    """
    Resolve CV behavior strictly from player_identification_conditions (never from competition_format).
    Preserves JERSEY_MODE=True safety when teammates share identical jerseys.
    """
    if pipeline_id == "yolo_boosttrack":
        return IdentificationProfile(
            condition=identification_condition,
            jersey_mode=True,
            appearance_association_enabled=False,
            reid_embed_recommended=False,
            reid_app_consumer_enabled=False,
            aflink_app_lead_enabled=False,
            stage6_multicut_enabled=False,
            reid_app_unmasked_fallback=False,
            supported_stages=["1_detect", "2_nms", "3_forward", "4_backward", "5_merge", "6_aflink_geom", "7_backfill", "8_smooth_gsi", "9_emit"],
            unsupported_operations=["swin6_embedding_extraction", "appearance_association", "jersey_ocr", "roster_identity_assignment"],
            warnings=["BoostTrack++ baseline selected: Stage 2b Swin6 extraction and appearance association are disabled."],
            decision_reasons={
                "tracker_backend": "BoostTrack++ kinematic baseline explicitly selected.",
                "appearance": "Disabled for motion-only baseline.",
            },
        )

    cond = (identification_condition or "Unknown").strip()
    embed_stages = ["2b_swin6_embed"] if has_verified_swin6 else []
    base_stages = ["1_detect", "2_nms"] + embed_stages + [
        "3_deep_eiou_forward",
        "4_deep_eiou_backward",
        "5_merge",
        "6_aflink",
        "7_backfill",
        "8_smooth_gsi",
        "9_emit",
    ]

    if cond == "Standard Jerseys":
        warnings = [
            "JERSEY_MODE=True: Stage 6 Swin6 appearance-led linking and multicut are force-disabled because matching team uniforms are unreliable across teammates.",
            "Track IDs represent spatiotemporal player trajectories, NOT confirmed roster identities.",
        ]
        if not has_verified_swin6:
            warnings.append("No verified local Swin6 checkpoint available; Stage 2b will be skipped.")
        return IdentificationProfile(
            condition=cond,
            jersey_mode=True,
            appearance_association_enabled=False,
            reid_embed_recommended=has_verified_swin6,
            reid_app_consumer_enabled=False,
            aflink_app_lead_enabled=False,
            stage6_multicut_enabled=False,
            reid_app_unmasked_fallback=False,
            supported_stages=base_stages,
            unsupported_operations=["jersey_ocr", "face_recognition", "appearance_based_teammate_linking", "automatic_roster_confirmation"],
            warnings=warnings,
            decision_reasons={
                "JERSEY_MODE": "True — same-kit teammates cannot be disambiguated by body Re-ID alone (preserved conservative safeguard).",
                "Stage 2b": "Extract Swin6 descriptors for offline diagnostic inspection if checkpoint exists; Stage 6 remains motion-only.",
                "Stage 6": "Geometric AFLink only (appearance consumer/proposer/multicut disabled).",
            },
        )

    if cond == "Training Bibs":
        warnings = [
            "Training Bibs profile enables Stage 6 appearance veto (REID_APP_CONSUMER_ENABLED) as a conservative mismatch guard only; uploaded bib reference photos are not compared to video tracks in Prompt 05.",
            "Bib color alone does not identify individual players; aggressive appearance-led linking and multicut remain disabled.",
        ]
        if not has_verified_swin6:
            warnings.append("No verified Swin6 checkpoint available; falling back to geometric Stage 6.")
        return IdentificationProfile(
            condition=cond,
            jersey_mode=False,
            appearance_association_enabled=has_verified_swin6,
            reid_embed_recommended=has_verified_swin6,
            reid_app_consumer_enabled=has_verified_swin6,
            aflink_app_lead_enabled=False,
            stage6_multicut_enabled=False,
            reid_app_unmasked_fallback=has_verified_swin6,
            supported_stages=base_stages,
            unsupported_operations=["bib_reference_image_matching", "jersey_ocr", "face_recognition", "automatic_roster_confirmation"],
            warnings=warnings,
            decision_reasons={
                "JERSEY_MODE": "False — permits Stage 6 appearance mismatch veto without merging via multicut or appearance-led proposer.",
                "REID_APP_CONSUMER_ENABLED": "Enabled when Swin6 exists so Stage 6 geometric links are vetoed on confident appearance mismatch.",
            },
        )

    if cond == "Mixed Equipment":
        warnings = [
            "Mixed Equipment combines uniform subsets and bibs; kit vs bib metadata remains separated and Stage 6 uses conservative motion-only linking (JERSEY_MODE=True).",
            "Cross-tracklet appearance linking is disabled because uniformed subgroups share kits.",
        ]
        return IdentificationProfile(
            condition=cond,
            jersey_mode=True,
            appearance_association_enabled=False,
            reid_embed_recommended=has_verified_swin6,
            reid_app_consumer_enabled=False,
            aflink_app_lead_enabled=False,
            stage6_multicut_enabled=False,
            reid_app_unmasked_fallback=False,
            supported_stages=base_stages,
            unsupported_operations=["automatic_bib_vs_jersey_routing", "appearance_led_linking", "automatic_roster_confirmation"],
            warnings=warnings,
            decision_reasons={
                "JERSEY_MODE": "True — conservative fallback preserving geometric tracking continuity without conflating uniformed teammates.",
            },
        )

    if cond == "No Standard Kit":
        warnings = [
            "Track continuity uses Swin6 appearance association + multicut recovery across gaps, NOT roster identity confirmation.",
        ]
        if not has_verified_swin6:
            warnings.append("No verified Swin6 checkpoint available; falling back to motion-only Stage 6.")
        return IdentificationProfile(
            condition=cond,
            jersey_mode=False,
            appearance_association_enabled=has_verified_swin6,
            reid_embed_recommended=has_verified_swin6,
            reid_app_consumer_enabled=has_verified_swin6,
            aflink_app_lead_enabled=has_verified_swin6,
            stage6_multicut_enabled=has_verified_swin6,
            reid_app_unmasked_fallback=has_verified_swin6,
            supported_stages=base_stages,
            unsupported_operations=["jersey_ocr", "face_recognition", "automatic_roster_confirmation"],
            warnings=warnings,
            decision_reasons={
                "JERSEY_MODE": "False — casual varied attire permits Swin6 V1 veto, G1 appearance-led connector, and constrained GAEC multicut.",
            },
        )

    # Unknown condition fallback
    return IdentificationProfile(
        condition=cond or "Unknown",
        jersey_mode=True,
        appearance_association_enabled=False,
        reid_embed_recommended=False,
        reid_app_consumer_enabled=False,
        aflink_app_lead_enabled=False,
        stage6_multicut_enabled=False,
        reid_app_unmasked_fallback=False,
        supported_stages=["1_detect", "2_nms", "3_deep_eiou_forward", "4_deep_eiou_backward", "5_merge", "6_aflink_geom", "7_backfill", "8_smooth_gsi", "9_emit"],
        unsupported_operations=["appearance_association", "jersey_ocr", "face_recognition", "automatic_roster_confirmation"],
        warnings=[
            "Identification condition is Unknown: running conservative geometric tracking with Swin6 association disabled.",
        ],
        decision_reasons={
            "JERSEY_MODE": "True — conservative default when team clothing structure is unknown.",
        },
    )

"""SportsAlgo Prompt 06 player identity intelligence & analytics package."""

from .candidate_ranker import CANDIDATE_SCHEMA_VERSION, generate_candidates_for_job, inspect_calibrator_safety
from .contracts import (
    IDENTITY_CONTRACT_SCHEMA_VERSION,
    CanonicalPlayerRef,
    DetectionRef,
    IdentityAssociationContract,
    TrackletLineageSummary,
    TrackletRef,
    build_tracklet_contract,
)
from .human_review import (
    IdentityDecisionState,
    get_job_decision_state_map,
    get_player_tracklet_associations,
    list_review_audit_history,
    submit_identity_decision,
)
from .player_analytics import ANALYTICS_SCHEMA_VERSION, compute_player_analytics
from .reconciliation import (
    RECONCILIATION_SCHEMA_VERSION,
    ReconciliationCandidateType,
    ReconciliationConfig,
    ReconciliationDecisionState,
    ShadowReconciliationService,
    generate_tracklet_candidates,
    get_reconciliation_candidate_detail,
    get_reconciliation_candidates,
    get_reconciliation_status,
    rebuild_reconciliation_results,
)
from .reference_index import (
    FeatureExtractorFn,
    build_reference_embedding_index,
    classify_reference_suitability,
    load_player_reference_features,
)
from .roster_manager import JerseyConflict, PlayerRecord, RosterManager, RosterManifest, TeamRecord
from .tracklet_crops import extract_tracklet_crops
from .tracklet_layer import build_tracklet_representations, load_tracklet_feature_map, make_tracklet_id
from .workflow import (
    check_identity_staleness,
    list_enriched_tracklets_for_job,
    resolve_latest_cv_job,
    run_identity_generation,
)

__all__ = [
    "ANALYTICS_SCHEMA_VERSION",
    "CANDIDATE_SCHEMA_VERSION",
    "CanonicalPlayerRef",
    "DetectionRef",
    "FeatureExtractorFn",
    "IDENTITY_CONTRACT_SCHEMA_VERSION",
    "IdentityAssociationContract",
    "IdentityDecisionState",
    "JerseyConflict",
    "PlayerRecord",
    "RECONCILIATION_SCHEMA_VERSION",
    "ReconciliationCandidateType",
    "ReconciliationConfig",
    "ReconciliationDecisionState",
    "RosterManager",
    "RosterManifest",
    "ShadowReconciliationService",
    "TeamRecord",
    "TrackletLineageSummary",
    "TrackletRef",
    "build_reference_embedding_index",
    "build_tracklet_contract",
    "build_tracklet_representations",
    "check_identity_staleness",
    "classify_reference_suitability",
    "compute_player_analytics",
    "extract_tracklet_crops",
    "generate_candidates_for_job",
    "generate_tracklet_candidates",
    "get_job_decision_state_map",
    "get_player_tracklet_associations",
    "get_reconciliation_candidate_detail",
    "get_reconciliation_candidates",
    "get_reconciliation_status",
    "inspect_calibrator_safety",
    "list_enriched_tracklets_for_job",
    "list_review_audit_history",
    "load_player_reference_features",
    "load_tracklet_feature_map",
    "make_tracklet_id",
    "rebuild_reconciliation_results",
    "resolve_latest_cv_job",
    "run_identity_generation",
    "submit_identity_decision",
]

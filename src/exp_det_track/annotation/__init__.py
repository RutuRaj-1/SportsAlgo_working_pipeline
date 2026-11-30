# src/exp_det_track/annotation/__init__.py
"""
Human Ground-Truth Annotation, Cannot-Link Adjudication, and Evaluation Readiness (Prompt 9).
"""
from .candidate_workflow import (
    CandidateAnnotationWorkflow,
    StratifiedSamplerConfig,
)
from .cannot_link_adjudication import (
    CannotLinkAdjudicator,
    CoPresenceAdjudicationConfig,
)
from .workbench import (
    EvidenceExtractor,
    AnnotationWorkbench,
)
from .evidence_extractor import (
    VisualEvidenceExtractor,
    EvidenceExtractorConfig,
    resize_preserve_aspect,
    compute_iou,
    compute_center_distance,
)
from .quality_audit import (
    AnnotationQualityAuditor,
)

__all__ = [
    "CandidateAnnotationWorkflow",
    "StratifiedSamplerConfig",
    "CannotLinkAdjudicator",
    "CoPresenceAdjudicationConfig",
    "EvidenceExtractor",
    "VisualEvidenceExtractor",
    "EvidenceExtractorConfig",
    "resize_preserve_aspect",
    "compute_iou",
    "compute_center_distance",
    "AnnotationWorkbench",
    "AnnotationQualityAuditor",
]


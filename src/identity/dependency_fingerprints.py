"""Semantic dependency fingerprints for identity-derived state (D21).

``outputs/<job>/pipeline_manifest.json`` is CV-pipeline provenance (source video, detector/Re-ID checkpoints, Stage 1-9
and Stage 2b artifact checksums, lineage, configuration). It is also the registry in which the annotated-video route
records the MP4 it renders. Identity memory and evidence generation used to hash the raw file, so registering a
rendered video (an operational output, never consumed by identity code) invalidated identity memory, which changed
the reconciliation run and made the freshly rendered video look outdated (render -> stale -> recover -> outdated ->
re-render).

Contract ``pipeline_manifest_identity_v1``:
- the digest covers the whole parsed manifest (every top-level field and every artifact entry) in canonical JSON
  (sorted keys, no whitespace), so any change to source provenance, checkpoints, Stage artifacts, lineage,
  configuration or any field this contract does not know about still invalidates;
- the only excluded entries are render bookkeeping: artifact entries with ``artifact_type == "annotated_video"``
  and ``stage == "render_overlay"`` (both writers use exactly these values);
- a manifest that is not a JSON object with an ``artifacts`` list is fingerprinted by its raw bytes (``raw:`` prefix),
  i.e. conservatively: any byte change invalidates;
- a missing manifest fingerprints to ``None`` (unchanged behaviour).

The contract name is part of the dependency key, so a fingerprint recorded under the old raw-hash key is never
interpreted as a semantic fingerprint: old memory projections compare unequal once and rebuild explicitly.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

PIPELINE_MANIFEST = "pipeline_manifest.json"
PIPELINE_MANIFEST_SEMANTIC_SCHEMA = "pipeline_manifest_identity_v1"
# Dependency key used inside identity memory ``inputs["jobs"][job]``; the raw-hash key it replaces was the bare
# file name (``pipeline_manifest.json``), which identifies pre-D21 projections.
PIPELINE_MANIFEST_DEPENDENCY_KEY = f"{PIPELINE_MANIFEST}#{PIPELINE_MANIFEST_SEMANTIC_SCHEMA}"
LEGACY_PIPELINE_MANIFEST_DEPENDENCY_KEY = PIPELINE_MANIFEST
# Exactly the entries the annotated-video writers add: (artifact_type, stage).
OPERATIONAL_RENDER_ARTIFACTS = frozenset({("annotated_video", "render_overlay")})


def _is_render_bookkeeping(item: Any) -> bool:
    return isinstance(item, dict) and (item.get("artifact_type"), item.get("stage")) in OPERATIONAL_RENDER_ARTIFACTS


def identity_relevant_pipeline_manifest(manifest: Any) -> Optional[dict]:
    """The identity-relevant view of a parsed manifest, or None when its shape is not understood."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("artifacts"), list):
        return None
    return {**manifest, "artifacts": [item for item in manifest["artifacts"] if not _is_render_bookkeeping(item)]}


def pipeline_manifest_identity_digest(path: Path) -> Optional[str]:
    """Versioned semantic fingerprint of a pipeline manifest (see module docstring)."""
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return None
    try:
        view = identity_relevant_pipeline_manifest(json.loads(raw))
    except (ValueError, UnicodeDecodeError):
        view = None
    if view is None:
        return "raw:" + hashlib.sha256(raw).hexdigest()
    canonical = json.dumps(view, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return f"{PIPELINE_MANIFEST_SEMANTIC_SCHEMA}:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()

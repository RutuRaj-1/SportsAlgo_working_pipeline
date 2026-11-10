# Configuration Design & Parameter Hierarchy: Deep-EIoU Reliable Re-ID

**Document Version:** 1.0  
**Target Specification:** `SportsAlgo_ReID_PRD_Final.docx`  
**Target Branch:** `exp/05-deep-eiou-reliable-reid`  
**Reference Code:** `src/exp_det_track/contracts/config_schema.py`  

---

## 1. Clean Configuration Hierarchy

The Experiment 05 architecture establishes an immutable, typed hierarchy defined via frozen dataclasses in [`src/exp_det_track/contracts/config_schema.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/contracts/config_schema.py).

```
ReIDExperimentConfig
├── tracker: DeepEIoUTrackerConfig (Online MOT & ExpansionIoU)
├── appearance: ExternalReIDAppearanceConfig (Swin-B 6-Part BPBReID)
├── memory: IdentityMemoryConfig (Multi-Exemplar Gallery K <= 5)
├── policy: AssociationPolicyConfig (Threshold Bands & Hard Gates)
└── reconciliation: GlobalReconciliationConfig (1:1 Hungarian & Connected Components)
```

Every resolved configuration generates a deterministic SHA-256 hash via `.config_hash()` which is serialized into `run_manifest.json` and every association decision record for reproducibility.

---

## 2. Appearance Model Separation (Strict Non-Contamination Invariant)

A critical requirement from Prompt 2 is the **explicit separation between the online tracker appearance model and the offline Re-ID appearance model**:

1. **Deep-EIoU Internal Appearance:**
   - *Field:* `tracker.internal_app_enabled` (`bool`, default `False`)
   - *Backend:* `tracker.internal_app_backend` (`str`, default `"osnet_x1_0"`)
   - *Checkpoint:* `tracker.internal_app_checkpoint` (`str`)
   - *Purpose:* Used exclusively inside `DeepEIoUTracker.update()` to modulate the local frame-to-frame cost matrix ($G + \lambda_{int} A_{int}$).
   - *Scope:* Confined to online tracklet generation; never exported to Stage 2b Parquets or used for long-term re-identification.
2. **External Identity Re-ID Appearance:**
   - *Field:* `appearance.backend_name` (`str`, default `"bpbreid_swin6_from_test2"`)
   - *Checkpoint:* `appearance.checkpoint_path` (`str`, default `"models/reid/swin6_from_test2_220294995.pth.tar"`)
   - *Verified Hash:* `appearance.checkpoint_sha256` (`"cd35ec475d54ea68..."`)
   - *Architecture:* $K=6$ parts, $D=512$ dims/part (3,072 total dimensions), L2 normalized.
   - *Purpose:* Powers the multi-exemplar gallery, candidate pair scoring, and long-term re-entry recovery.
3. **Control Requirement:** In benchmark experiments, Deep-EIoU and BoostTracker receive the exact same frozen Swin6 embeddings for offline association. The internal appearance model is ablated as a separate condition (`internal_app_enabled=False` vs `True`).

---

## 3. Versioned Threshold Management

The PRD defines three initial policy bands for match decisions. These values are explicitly encapsulated as versioned configuration parameters:

| Decision Band | Config Field | Default Policy Value | Required System Behavior |
|:---|:---|:---|:---|
| **High-Confidence Auto-Link** | `policy.auto_link_threshold` | `0.98` | Automatically accept merge iff all hard gates pass, component is acyclic, and ambiguity margin is satisfied. |
| **Ambiguous / Review Band** | `policy.review_threshold` | `0.80` | Do not merge automatically in the initial release; retain separate tracklets with provisional linkage. |
| **Definite Reject** | `< policy.review_threshold` | `< 0.80` | Reject association; distinct player identities maintained. |
| **Ambiguity Margin** | `policy.ambiguity_margin` | `0.05` | If top-1 match probability $p_1$ and top-2 competitor probability $p_2$ satisfy $p_1 - p_2 < 0.05$, abstain. |

> [!NOTE]
> These thresholds represent initial policy gates for validation. They are tuned exclusively on the held-out validation split and are never treated as universal constants.

---

## 4. Candidate Generation & Spatial Constraints

- `policy.max_gap_frames`: Maximum forward temporal horizon ($\Delta t \le 150$ frames / 6.0 seconds @ 25 fps).
- `policy.max_speed_px_per_frame`: Maximum plausible physical velocity on pitch ($30.0$ px/frame). Candidates with $d / \Delta t > 30.0$ are hard-rejected.
- `policy.cannot_link_enabled`: Enforces mutual exclusion negative graph. If two tracklets co-occur in time for $\ge 1$ frame (`cannot_link_min_overlap`), merging is strictly prohibited.

---

## 5. Artifact Directory & Output Structure

Every run creates an isolated timestamped directory under:
`experiments/exp05-deep-eiou-reid/<experiment_id>_<timestamp>/`

```text
experiments/exp05-deep-eiou-reid/<experiment_id>/
├── config/
│   └── resolved_config.json               # Full serialized ReIDExperimentConfig
├── manifests/
│   └── run_manifest.json                  # Git commit, input/checkpoint hashes, environment
├── tracking/
│   ├── frame_tracks.parquet               # Frame-level detections with online tracklet IDs
│   └── tracklets.parquet                  # Aggregated tracklet summary table
├── identity/
│   ├── candidate_pairs.parquet            # All evaluated candidate edges with cue features
│   ├── association_decisions.parquet      # Auditable decision logs (Link/Reject/Abstain)
│   └── identity_map.parquet               # Reversible tracklet_id -> canonical_identity_id
├── evaluation/
│   ├── confusion_matrix.json              # TP, TN, FP, FN, Precision, Recall, F1, Specificity
│   ├── calibration_metrics.json           # ECE, Brier score, reliability bin data
│   └── metrics.json                       # Sequence HOTA, AssA, IDF1, ID switches, purity
└── reports/
    └── experiment_summary.md              # Auto-generated benchmark and audit report
```


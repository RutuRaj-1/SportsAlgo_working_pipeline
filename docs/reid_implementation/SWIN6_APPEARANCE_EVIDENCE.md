# Swin6 Appearance Evidence, Quality Estimation and Tracklet Re-ID Analysis

**Document Version:** 1.0  
**Target Branch:** `exp/05-deep-eiou-reliable-reid`  
**Base Commit:** `5064cbd`  
**Milestone:** Prompt 4 Completed  
**Reference Document:** `SportsAlgo_ReID_PRD_Final.docx`  
**Primary Checkpoint:** `models/reid/swin6_from_test2_220294995.pth.tar`  
**Audit Artifacts Directory:** `experiments/exp05-deep-eiou-reid/appearance_audit_20261110_002833/`  

---

## 1. Executive Summary

This document establishes the appearance-evidence and descriptor-quality foundation for long-term player re-identification. In Prompt 3 and Prompt 3.1, online multi-object tracking via Deep-EIoU was implemented, qualified, and accounted for with 100% detection traceability across 14,613 frozen NMS detections.

In Prompt 4, before building the persistent multi-exemplar gallery memory or multi-cue fusion layers, we conducted an end-to-end forensic integrity audit of:
1. The **Swin6 BPBReID deep appearance model** (`swin6_from_test2_220294995.pth.tar`).
2. The **exact key mapping** between frozen NMS detections, precomputed Stage 2b embeddings, Deep-EIoU emitted tracklets, and pre-confirmation observations.
3. The **observation-level appearance quality estimation** ($q_{\text{app}} \in [0, 1]$), decoupling descriptor quality from pairwise match probability.
4. The **far-side 96-pixel crop-height problem** across 7 height buckets without lowering the quality gate.
5. The **within-tracklet appearance consistency** across all 91 Deep-EIoU tracklets.

---

## 2. Checkpoint Provenance and Configuration Integrity

The Swin6 model on disk was subjected to byte-level SHA-256 validation and dynamic state-dict inspection:

| Property | Value | Audit Verification |
|---|---|---|
| **File Path** | `models/reid/swin6_from_test2_220294995.pth.tar` | Exists on disk |
| **File Size** | `1,064,198,809` bytes (~1.06 GB) | Matches git-lfs / storage specs |
| **Full SHA-256** | `ed8820feda35323a45b06dc905d210e1a6e048075b0206217d987465633902b0` | Bit-identical lock verified |
| **Architecture** | BPBReID (`bpbreid`) with Swin-B backbone (`swin_b`) | Verified via embedded config |
| **Body Parts** | $K = 6$ (`head`, `torso`, `left_arm`, `right_arm`, `left_leg`, `right_leg`) | Verified |
| **Embedding Dims** | $D = 512$ per part ($K \times D = 3,072$ total dimensions) | Verified |
| **Attention / Pooling**| Learnable attention enabled; Generalized Weighted Average Pooling (`gwap`) | Verified |
| **Normalization** | `identity` | Verified |
| **Parameter Count** | `89,056,910` parameters across 420 weight tensors | Verified |
| **Training Metrics** | Epoch: 120, Rank-1: 1.000, mAP: 0.8990 (Trained on `football_reid_phase2`) | Verified from checkpoint metadata |

Audit report file: `experiments/exp05-deep-eiou-reid/appearance_audit_20261110_002833/checkpoint_verification.json`.

---

## 3. Preprocessing and Input Contracts

The inference pipeline contracts for Swin6 descriptor extraction in `src/exp_det_track/stage_2b_embed.py`:
- **Target Resolution:** $H = 384$, $W = 128$ (aspect ratio 3:1).
- **Color Format:** RGB (converted from BGR).
- **Pixel Scaling & Normalization:** Scaled to $[0, 1]$, normalized using ImageNet channel statistics:
  $$\mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225]$$
- **Bounding Box Geometry:** Tight crop ($0\%$ context margin), clamped to frame boundaries.
- **Min-Height Gate ($\tau_{h} = 96.0$ px):**
  - If $h < 96.0$ px: `embed_valid = False`, `embed_skip_reason = "below_min_height"`, descriptor emitted as 3,072 zeros in float16.
  - If $h \ge 96.0$ px: crop is passed to the Swin6 backbone, yielding float16 vectors for 6 body parts.

Audit report file: `experiments/exp05-deep-eiou-reid/appearance_audit_20261110_002833/preprocessing_verification.json`.

---

## 4. Stage 2b Embedding Integrity & Composite-Key Join

We performed an exhaustive 1:1 join between the upstream NMS detections (`output/test_run/stage_2_nms_detections.parquet`) and the Stage 2b embeddings (`data/experiments/c3_swin6_test1/pipeline/stage_2b_embeddings.parquet`) on the composite key `(sequence_id, frame_id, det_idx)`:

1. **Row Count Alignment:** Exactly 14,613 rows in both files ($\Delta = 0$).
2. **Order Alignment:** Key matching verified row-by-row across all 14,613 detections.
3. **Validity Division:**
   - **Valid Embeddings:** Exactly 8,185 detections ($56.01\%$). All have $h \ge 96.0$ px.
   - **Skipped Embeddings:** Exactly 6,428 detections ($43.99\%$). All have $h < 96.0$ px, labeled `"below_min_height"`.
4. **Numerical Defect Audit:**
   - NaN count: **0** (0.0%).
   - Inf count: **0** (0.0%).
   - Zero-norm embeddings among valid: **0** (0.0%).
   - Dimensionality: Exactly 3,072 dimensions (6 parts of 512 dimensions) in float16.
5. **Part Visibility Vector:**
   - Length: 6 float16 values.
   - In the precomputed Stage 2b artifact, the visibility head was written as zero-filled (`[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`).
   - The pipeline correctly falls back to the Lever-1 unmasked multi-part cosine metric (per `reid_appearance.py`), treating all 6 parts as usable with neutral visibility score $q_{\text{parts}} = 0.5$.

Audit report file: `experiments/exp05-deep-eiou-reid/appearance_audit_20261110_002833/embedding_integrity_report.json`.

---

## 5. Single-Observation Descriptor Quality Formulation ($q_{\text{app}}$)

In `src/exp_det_track/postprocess/reid_quality.py`, we implemented `compute_observation_appearance_quality()`, providing an explicit, interpretable scalar $q_{\text{app}} \in [0, 1]$ for every detection:

### 5.1 Formulation

$$q_{\text{app}} = w_{\text{scale}} q_{\text{scale}} + w_{\text{parts}} q_{\text{parts}} + w_{\text{conf}} q_{\text{conf}} + w_{\text{blur}} q_{\text{blur}} + w_{\text{geom}} q_{\text{geom}}$$

with default weights:
$$w_{\text{scale}} = 0.35, \quad w_{\text{parts}} = 0.35, \quad w_{\text{conf}} = 0.15, \quad w_{\text{blur}} = 0.10, \quad w_{\text{geom}} = 0.05$$

where:
1. **Scale Score ($q_{\text{scale}}$):**
   $$q_{\text{scale}} = \operatorname{clip}\left(\frac{h - h_{\min}}{h_{\text{target}} - h_{\min}}, 0.0, 1.0\right), \quad h_{\min} = 96.0\text{ px}, \; h_{\text{target}} = 180.0\text{ px}$$
2. **Part Usability Score ($q_{\text{parts}}$):**
   - When active visibility exists: $0.6 \cdot \frac{N_{\text{usable}}}{K} + 0.4 \cdot \bar{v}_{\text{usable}}$, where $N_{\text{usable}} = \sum_{k} \mathbb{I}[v_k \ge 0.20]$.
   - When visibility is unmasked (zero-filled fallback): $q_{\text{parts}} = 0.50$, $N_{\text{usable}} = 6$.
3. **Detector Confidence Score ($q_{\text{conf}}$):**
   $$q_{\text{conf}} = \operatorname{clip}(c_{\text{det}}, 0.0, 1.0)$$
4. **Sharpness Score ($q_{\text{blur}}$):**
   $$q_{\text{blur}} = \operatorname{clip}\left(\frac{\sigma_{\text{Laplace}}^2}{120.0}, 0.0, 1.0\right)$$
5. **Geometric Integrity Score ($q_{\text{geom}}$):**
   $$q_{\text{geom}} = \operatorname{clip}(1.0 - \text{truncation\_fraction} - \text{multi\_person\_penalty}, 0.0, 1.0)$$

### 5.2 Hard Validity Gating
If `embed_valid == False` or $h < 96.0$ px or embedding is non-finite / zero-norm:
$$q_{\text{app}} = 0.0, \quad \text{category} = \text{"INVALID"}$$

### 5.3 Categorization
- `HIGH`: $q_{\text{app}} \ge 0.70$
- `MEDIUM`: $0.40 \le q_{\text{app}} < 0.70$
- `LOW`: $0.0 < q_{\text{app}} < 0.40$
- `INVALID`: $q_{\text{app}} = 0.0$

### 5.4 Decoupling from Match Probability
Descriptor quality $q_{\text{app}}$ evaluates single-crop visual informative value. It is strictly decoupled from pairwise match probability $P_{\text{match}}(i, j)$, which depends on feature similarity, spatial-temporal continuity, and calibration.

---

## 6. Far-Side 96-Pixel Crop-Height Investigation

All 14,613 detections were partitioned into 7 height buckets:

| Bucket | Height Range | Detections | D1 Emitted Tracks | Mean Conf | Mean Blur Var | Valid Descriptors | Mean $q_{\text{app}}$ (Valid) |
|---|---|---|---|---|---|---|---|
| **1. Ultra-Small** | $<48$ px | 1,561 | 446 | 0.484 | 881.1 | 0 (0.0%) | 0.000 (INVALID) |
| **2. Far-Distance** | $48 - 63$ px | 1,308 | 537 | 0.519 | 835.3 | 0 (0.0%) | 0.000 (INVALID) |
| **3. Mid-Distance** | $64 - 79$ px | 1,253 | 1,001 | 0.658 | 1241.0 | 0 (0.0%) | 0.000 (INVALID) |
| **4. Sub-Threshold**| $80 - 95$ px | 2,306 | 2,060 | 0.723 | 1200.2 | 0 (0.0%) | 0.000 (INVALID) |
| **5. Near-Threshold**| $96 - 127$ px | 4,207 | 4,043 | 0.767 | 1008.1 | 4,207 (100.0%) | 0.490 (MEDIUM) |
| **6. Mid-Field** | $128 - 191$ px | 2,704 | 2,645 | 0.847 | 860.0 | 2,704 (100.0%) | 0.696 (MEDIUM/HIGH)|
| **7. Near-Side** | $\ge 192$ px | 1,274 | 1,265 | 0.896 | 608.0 | 1,274 (100.0%) | 0.808 (HIGH) |

### Engineering Conclusions Regarding the 96px Threshold:
1. **Sub-Threshold Volume:** 6,428 detections (43.99%) lie below 96px. 4,044 of these were tracked online by Deep-EIoU using motion-only cues.
2. **Visual Feature Collapse Below 80px:** In buckets 1-3, visual crops are fewer than 20-25 pixels wide. Interpolating a $20 \times 60$ patch to $384 \times 128$ produces severe pixel blur and hallucinated Swin6 part activations.
3. **The 80-95px Boundary Zone:** While confidence is strong (0.723), visual details (facial structure, jersey numerals) remain ambiguous. Lowering the threshold to 80px would add 2,306 low-fidelity descriptors, degrading gallery purity.
4. **Preservation Policy:** Deep-EIoU safely preserves these detections in tracklets; the 96px gate simply prevents uninformative appearance features from polluting the identity memory gallery.

Generated contact sheets in `visual_inspections/`:
- `contact_sheet_bucket1_lt48.png`
- `contact_sheet_bucket2_48_63.png`
- `contact_sheet_bucket3_64_79.png`
- `contact_sheet_bucket4_80_95.png`
- `contact_sheet_bucket5_96_127.png`
- `contact_sheet_bucket6_128_191.png`
- `contact_sheet_bucket7_ge192.png`
- `contact_sheet_comparison_boundary.png`

---

## 7. Tracklet-Level Appearance Evidence & Consistency

We analyzed all 91 Deep-EIoU tracklets emitted in Prompt 3:
- **Total Tracklet Observations:** 12,179 (11,997 emitted + 182 pre-confirmation hits).
- **Valid Descriptors Available:** 8,037 descriptors (7,953 emitted + 84 pre-confirmation).
- **Average Tracklet Coverage:** $51.0\%$.

### Tracklet Reliability Tiers

| Reliability Tier | Tracklets | Share | Criteria | Operational Strategy |
|---|---|---|---|---|
| **HIGH** | 15 | 16.5% | Coverage $\ge 70\%$, mean $q_{\text{app}} \ge 0.65$ | Core identity anchors; populate permanent gallery |
| **MODERATE** | 38 | 41.8% | Coverage $\ge 30\%$, mean $q_{\text{app}} \ge 0.45$ | Secondary match candidates; quality-weighted fusion |
| **APPEARANCE-STARVED** | 38 | 41.8% | Coverage $< 30\%$ or $N_{\text{valid}} < 3$ | Pure motion re-acquisition; strict appearance veto |

### Within-Tracklet Pairwise Cosine Similarity:
- **Mean Pairwise Cosine Similarity:** **0.8719** (~87.2% identity consistency across frames).
- **Minimum Pairwise Cosine Similarity:** **0.2124** (observed during severe pose transition).
- **Temporal Cosine Decay Slope:** **-0.00449 / frame** (gradual drift consistent with camera pan and player rotation).

Artifact output: `experiments/exp05-deep-eiou-reid/appearance_audit_20261110_002833/tracklet_appearance_summary.parquet`.

---

## 8. Verification and Test Suite Status

The test suite was expanded to include `tests/test_reid_appearance_quality.py`:
- `test_checkpoint_discovery_and_hash`: Passes.
- `test_checkpoint_hash_mismatch_safeguard`: Passes.
- `test_embedding_dimension_and_part_structure`: Passes.
- `test_non_finite_and_zero_norm_detection`: Passes.
- `test_below_min_height_policy`: Passes.
- `test_observation_appearance_quality_bounds_and_monotonicity`: Passes.
- `test_crop_height_bucket_assignment`: Passes.
- `test_deterministic_quality_calculation`: Passes.
- `test_composite_key_join_contract`: Passes.
- `test_part_visibility_thresholding_and_usable_count`: Passes.
- `test_tracklet_appearance_summary_and_tier_classification`: Passes.
- `test_synthetic_backfilled_observation_exclusion`: Passes.

**Total Test Suite:** **85 passed, 0 failed, 100% pass rate** across all active unit and regression suites.


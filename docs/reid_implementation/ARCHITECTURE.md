# System Architecture: Deep-EIoU & Reliable Player Re-Identification

**Document Version:** 1.0  
**Target Specification:** `SportsAlgo_ReID_PRD_Final.docx`  
**Target Branch:** `exp/05-deep-eiou-reliable-reid`  
**Status:** Approved Architectural Design (Prompt 2 Deliverable)  

---

## 1. Architectural Overview & System Boundaries

The SportsAlgo identity pipeline establishes a **two-level decoupled architecture** that strictly separates short-term online multi-object tracking from long-term, multi-cue appearance re-identification.

```mermaid
flowchart TD
    subgraph LEVEL1 ["Level 1: Online Short-Term MOT (Deterministic & Local)"]
        DET[Frozen Detections<br/>stage_2_nms_detections.parquet] --> EIOU[Deep-EIoU Online Tracker<br/>src/exp_det_track/tracker/deep_eiou.py]
        EIOU --> TRK[Online Tracklets<br/>tracklets.parquet & frame_tracks.parquet]
    end

    subgraph LEVEL2 ["Level 2: Long-Term Multi-Cue Identity Reconciliation"]
        TRK --> MEM[Multi-Exemplar Memory Bank<br/>K <= 5 Qualified Exemplars<br/>src/exp_det_track/postprocess/identity_memory.py]
        SWIN[Swin6 Precomputed Embeddings<br/>stage_2b_embeddings.parquet] --> MEM
        
        TRK --> GEN[Candidate Generator & Hard Gates<br/>Temporal, Spatial, Cannot-Link<br/>src/exp_det_track/postprocess/candidate_generator.py]
        
        GEN --> FUSION[Multi-Cue Evidence & Reliability Fusion<br/>Appearance + Motion + Spatial + Temporal + Quality<br/>src/exp_det_track/postprocess/multi_cue_fusion.py]
        MEM --> FUSION
        
        FUSION --> CALIB[Pair Scorer & Probability Calibrator<br/>P_match = Calibrate(Sigmoid(z))<br/>src/exp_det_track/postprocess/match_calibrator.py]
        
        CALIB --> RECON[Constrained Global Reconciliation<br/>Hungarian 1:1 + Dummy Nodes + Connected Components<br/>src/exp_det_track/postprocess/identity_reconciliation.py]
        
        RECON --> CANON[Canonical Identities<br/>identity_map.parquet & association_decisions.parquet]
    end

    subgraph DOWNSTREAM ["Existing Downstream Stages (Preserved & Compatible)"]
        CANON --> S7[Stage 7: Bidirectional Kalman Backfill]
        S7 --> S8[Stage 8: RTS Smoothing / GSI]
        S8 --> S9[Stage 9: Canonical Final Emit<br/>stage_9_final.parquet]
        S9 --> EXP[Kinematics Export & FastAPI Backend]
    end
```

### 1.1 Core Principles
1. **Trustworthy Identity Over Track Minimization:** The system prioritizes avoiding harmful merges over artificially reducing fragment counts. A false merge permanently corrupts player speed, distance, heatmaps, and physical analytics.
2. **Online vs. Offline Separation:**
   - **Level 1 (Online):** `DeepEIoUTracker` is responsible solely for frame-to-frame box association using ExpansionIoU. It runs frame-by-frame with low latency.
   - **Level 2 (Offline):** The Re-ID and reconciliation layer consumes completed tracklets and Swin6 embeddings, reasons over global temporal horizons, checks hard co-presence constraints, and establishes persistent canonical IDs.
3. **Appearance Model Separation:**
   - Deep-EIoU's internal optional appearance model (e.g. sports-trained OSNet) operates strictly inside the online tracker cost matrix.
   - The external identity reconciliation engine uses the verified 6-part Swin-B BPBReID descriptors.
   - **No Silent Mixing:** The two descriptor spaces are treated as independent configurations with zero cross-contamination.

---

## 2. Module Boundaries & Detailed Responsibilities

### 2.1 Online Tracking Subsystem
- **Module:** `src/exp_det_track/tracker/deep_eiou.py`
- **Class:** `DeepEIoUTracker`
- **Responsibilities:**
  - Ingests `DetectionRecord` instances derived from frozen `stage_2_nms_detections.parquet`.
  - Performs iterative scale-up ExpansionIoU matching.
  - Maintains tracklet state machine: `tentative` $\to$ `confirmed` $\to$ `lost` $\to$ `killed`.
  - Emits `TrackletObservationRecord` instances retaining original `(frame_id, det_idx)` composite keys.
  - Never mutates detector boxes or alters detector confidence.

### 2.2 Identity Memory Subsystem
- **Module:** `src/exp_det_track/postprocess/identity_memory.py`
- **Class:** `IdentityMemoryBank`
- **Responsibilities:**
  - Maintains up to $K=5$ qualified, diverse `IdentityExemplarRecord` entries per tracklet.
  - Anti-Poisoning Policy: Freezes gallery updates during player collisions, dense clusters, or ambiguous assignments.
  - Evaluates exemplar diversity across time, crop resolution, and part visibility.
  - Replaces fragile unconditional running EMA vectors with multi-exemplar consensus scoring.

### 2.3 Candidate Generation & Feasibility Gating
- **Module:** `src/exp_det_track/postprocess/candidate_generator.py`
- **Class:** `CandidateGenerator`
- **Responsibilities:**
  - Generates directed candidate pairs $(i \to j)$ where $\text{start}_j > \text{end}_i$ and gap $\Delta t \le \text{max\_gap\_frames}$.
  - Spatial & Kinematic Gating: Rejects candidates with impossible physical velocity ($v > v_{max}$).
  - Mutual Exclusion: Enforces cannot-link negative graphs built from co-presence in the same video frames.
  - Recall Accounting: Retains records of all excluded pairs with explicit rejection codes to measure Candidate Generation Recall.

### 2.4 Multi-Cue Feature Engineering & Reliability Weighting
- **Module:** `src/exp_det_track/postprocess/multi_cue_fusion.py`
- **Class:** `MultiCueFeatureExtractor`
- **Responsibilities:**
  - Extracts normalized cues:
    - $f_{app}$: Multi-part masked cosine similarity with unmasked fallback.
    - $f_{motion}$: Directional momentum consistency and velocity continuity.
    - $f_{spatial}$: Normalized pixel displacement and pitch-space distance (when homography is calibrated).
    - $f_{temporal}$: Gap-length decay penalty.
    - $f_{quality}$: Combined crop scale, visibility, and detection confidence.
  - Computes cue reliabilities $r_{app}, r_{motion}, r_{spatial}, r_{temporal} \in [0, 1]$.
  - Formulates missing-cue masks: Unobserved cues are explicitly masked rather than assigned zero distance.

### 2.5 Calibrated Match Probability Scorer
- **Module:** `src/exp_det_track/postprocess/match_calibrator.py`
- **Class:** `MatchCalibrator`
- **Responsibilities:**
  - Evaluates logit score:
    $$z_{ij} = b + w_a r_a f_{app} + w_m r_m f_{motion} + w_s r_s f_{spatial} + w_t r_t f_{temporal} + w_q f_{quality}$$
  - Computes raw probability $p_{raw} = \sigma(z_{ij})$.
  - Applies empirical calibration (Platt scaling or isotonic regression) trained on held-out validation pairs:
    $$p_{match} = \text{Calibrate}(p_{raw}) \in [0, 1]$$
  - Prohibits the use of uncalibrated match heuristics.

### 2.6 Constrained Global Reconciliation Engine
- **Module:** `src/exp_det_track/postprocess/identity_reconciliation.py`
- **Class:** `IdentityReconciliationEngine`
- **Responsibilities:**
  - Solves one-to-one assignment using bipartite Hungarian matching augmented with dummy unmatched nodes.
  - Implements three-band decision policy:
    - **Auto-Link:** $p_{match} \ge 0.98$ (accepted if ambiguity margin and global constraints pass).
    - **Review / Abstain:** $0.80 \le p_{match} < 0.98$ (retained as separate provisional tracklets).
    - **Reject:** $p_{match} < 0.80$ (distinct player identities maintained).
  - Component Invariant Check: Ensures that for any merged group $C = \{T_1, T_2, \dots, T_m\}$, no two tracklets violate a pairwise cannot-link constraint.
  - Assigns stable canonical identity IDs with reversible mapping to online tracklets.

### 2.7 Evaluation & Diagnostics Suite
- **Module:** `src/exp_det_track/evaluation/reid_metrics.py`
- **Class:** `ReIDEvaluationSuite`
- **Responsibilities:**
  - Generates TP, TN, FP, FN confusion matrices over the fixed candidate universe.
  - Computes Precision, Recall, F1, Specificity, Balanced Accuracy, MCC, PR-AUC, ROC-AUC.
  - Computes calibration diagnostics: Expected Calibration Error (ECE) and Brier score.
  - Computes Sequence MOT metrics: HOTA, AssA, IDF1, ID switches, track purity, and re-entry recovery rate.

---

## 3. Data Flow and Downstream Integration

1. **Ingestion:** `scripts/run_exp05_experiment.py` loads `stage_2_nms_detections.parquet` and `stage_2b_embeddings.parquet`.
2. **Level 1 Execution:** `DeepEIoUTracker` tracks detections frame-by-frame, outputting `tracklets.parquet` and `frame_tracks.parquet`.
3. **Level 2 Execution:**
   - `IdentityMemoryBank` compiles up to $K=5$ exemplars per tracklet.
   - `CandidateGenerator` identifies candidate edges.
   - `MultiCueFeatureExtractor` computes cue evidence and reliabilities.
   - `MatchCalibrator` estimates calibrated $P(same \mid evidence)$.
   - `IdentityReconciliationEngine` resolves assignments and exports `association_decisions.parquet` and `identity_map.parquet`.
4. **Downstream Handoff:**
   - Canonical identities update `stage_5_tracks_merged.parquet`.
   - Existing `stage_7_backfill.py` reconstructs occlusion gaps with synthetic Kalman boxes (`is_synthetic=True`).
   - Existing `stage_8_smooth.py` smooths trajectories.
   - Existing `stage_9_emit.py` validates bounding boxes and emits canonical `stage_9_final.parquet`.
   - Existing `src/export.py` generates player kinematics tables.
   - Downstream FastAPI server and SQLite databases consume finalized artifacts without modification.


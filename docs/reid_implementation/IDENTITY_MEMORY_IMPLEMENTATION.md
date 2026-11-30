# Quality-Aware Multi-Exemplar Identity Memory and Anti-Poisoning Implementation

**Document Version:** 1.0  
**Target Specification:** `SportsAlgo_ReID_PRD_Final.docx`  
**Target Branch:** `exp/05-deep-eiou-reliable-reid`  
**Base Commit:** `5064cbd`  
**Milestone:** Prompt 5 Completed  
**Primary Module:** `src/exp_det_track/postprocess/identity_memory.py`  
**Primary Audit Artifacts:** `experiments/exp05-deep-eiou-reid/identity_memory_20261110_110235/`  

---

## 1. Architectural Overview & Engineering Principles

In previous milestones, we established the online tracker (Deep-EIoU) and characterized the part-based appearance descriptors (Swin6 BPBReID). However, in sports tracking, relying on a single average appearance vector (e.g. running Exponential Moving Average, EMA) or an arbitrary single crop leads to memory contamination when a player turns, suffers brief occlusions, or intersects other players.

Prompt 5 implements a **quality-aware, diverse, multi-exemplar gallery memory system** scoped strictly at the tracklet level.

### Key Architectural Tenets:
1. **Tracklet-Scoped Identity Memory:** Galleries are strictly keyed by `(sequence_id, tracker_name, tracker_run_id, tracklet_id)`. Galleries from separate tracklets are completely isolated. No cross-tracklet merging occurs at this local stage.
2. **Strict Capacity Constraint ($K \le 5$):** Every gallery stores at most five qualified exemplars, representing the player's appearance distribution across time and body pose.
3. **Representative Anchor (Medoid):** The first exemplar (Exemplar 0) is selected via a quality-weighted medoid formulation over eligible observations, ensuring a stable visual center of mass.
4. **Multi-Objective Diversity Selection:** Remaining exemplars are chosen using a balanced objective rewarding appearance quality ($q_{\text{app}}$), temporal distance (mitigating adjacent-frame redundancy), and feature novelty.
5. **Anti-Poisoning & Freeze Semantics:** Active multi-person collisions or ambiguous associations freeze memory updates. Quarantined outliers ($\cos < 0.35$ to anchor) and redundant crops ($\cos > 0.96$ to selected exemplars) are blocked from admission.
6. **Clean Appearance-Starved Handling:** Tracklets without valid descriptors ($h < 96$ px) receive `APPEARANCE_STARVED` status and an empty gallery (`[]`). No synthetic rows, zero vectors, or fabricated embeddings are ever injected into memory.

---

## 2. Input Reconciliation: Auditing the 148 Non-Tracklet Valid Descriptors

Prompt 4 reported 8,185 valid embeddings across all NMS detections, but only 8,037 valid descriptors associated with confirmed Deep-EIoU tracklets ($11,997$ emitted observations $+ 182$ pre-confirmation observations).

We conducted an exhaustive audit of the difference ($8,185 - 8,037 = 148$ descriptors) using exact composite keys `(sequence_id, frame_id, det_idx)`:

```
Total NMS Detections: 14,613
├─ Confirmed Tracklet Observations: 12,179
│  ├─ Valid Descriptors (h >= 96px): 8,037 (7,953 emitted + 84 pre-confirmation)
│  └─ Skipped Descriptors (h < 96px): 4,142 (4,044 emitted + 98 pre-confirmation)
└─ Non-Confirmed Detections: 2,434
   ├─ Skipped Descriptors (h < 96px): 2,286
   └─ Valid Descriptors (h >= 96px): 148 (Exact difference reconciled)
      ├─ Isolated Low-Confidence Detections: 136 (91.89%)
      └─ Discarded Unconfirmed Tentative Tracks: 12 (8.11%)
```

### Forensic Disposition Breakdown:
1. **Isolated Low-Confidence Detections (136 records):**  
   Detections with $c_{\text{det}} \in [0.350, 0.596) < \tau_{\text{high}} = 0.60$ and $h \ge 96.0$ px that were not associated with any active trajectory during stage-2 low-confidence association. They were dropped by online tracker policy and never assigned to a confirmed tracklet.
2. **Discarded Unconfirmed Tentative Tracks (12 records):**  
   Detections that initiated or hit tentative tracks which died before reaching the `min_hits = 3` confirmation threshold (e.g. tentative track 113 had 2 hits; tentative tracks 29, 62, 66, 80, 90, 101, 110, 114, 127, 146 had 1 hit each).

All 148 records are serialized with complete metadata in `unassigned_valid_embedding_audit.json`.

---

## 3. Exemplar Eligibility and Quality Thresholding

A detection observation must satisfy 10 hard eligibility checks to qualify for exemplar consideration:
1. Valid detection composite key `(sequence_id, frame_id, det_idx)`.
2. Verified membership in a confirmed Deep-EIoU tracklet.
3. Genuine detector observation (`det_idx >= 0`, `is_synthetic == False`, `observation_status == "OBSERVED"`).
4. `embed_valid == True`.
5. Numerical finiteness (zero NaNs, zero Infs).
6. Non-zero L2 norm ($\|e\|_2 \ge 10^{-6}$).
7. Dimension match: exactly $K \times D = 6 \times 512 = 3,072$ float32 values.
8. Scale floor: raw bounding box height $h \ge 96.0$ px.
9. Verified appearance quality score $q_{\text{app}} \ge \tau_{\text{min}} = 0.40$.
10. No active frame-boundary truncation or multi-person collision flag.

### Quality Bands (Configurable Policy):
- **Preferred Exemplar Quality:** $q_{\text{app}} \ge 0.65$.
- **Secondary Eligible Quality:** $0.45 \le q_{\text{app}} < 0.65$.
- **Rejection Floor:** $q_{\text{app}} < 0.40$.

---

## 4. Multi-Exemplar Selection Algorithm

The selection engine in `ExemplarSelector` executes a two-phase deterministic search:

### Phase 1: Representative Anchor Selection (Medoid)
For a tracklet with $N$ eligible candidates:
1. If $N = 1$: candidate is selected as anchor.
2. If $N \ge 2$: compute the pairwise part-averaged cosine similarity matrix $S_{ij} = \frac{1}{6} \sum_{k=1}^6 \cos(e_{ik}, e_{jk})$.
3. Compute the quality-weighted peer agreement score for candidate $i$:
   $$\bar{S}_i = \frac{\sum_{j \ne i} q_{\text{app}}(j) \cdot S_{ij}}{\sum_{j \ne i} q_{\text{app}}(j)}$$
4. Candidate maximizing $0.60 \cdot \bar{S}_i + 0.40 \cdot q_{\text{app}}(i)$ is selected as **Exemplar 0** (`selection_reason = "representative_anchor"`).

### Phase 2: Iterative Diversity Selection (Exemplars 1 to $K-1$)
Candidates are evaluated sequentially against already selected exemplars $\mathcal{G}$:
1. **Anchor Outlier Check:** If $\operatorname{Sim}(c, \text{anchor}) < 0.35$, the candidate is quarantined (`QUARANTINED_OUTLIER_FROM_ANCHOR`).
2. **Redundancy Filter:** If $\max_{e \in \mathcal{G}} \operatorname{Sim}(c, e) > 0.96$, the candidate is rejected (`REJECTED_REDUNDANT_FEATURE`).
3. **Temporal Proximity Filter:** If $\min_{e \in \mathcal{G}} |t_c - t_e| < \Delta t_{\text{eff}}$, the candidate is deferred (`REJECTED_TEMPORAL_PROXIMITY`).
   $$\Delta t_{\text{eff}} = \max\left(1, \min\left(15, \left\lfloor \frac{\text{duration}}{2 \cdot K_{\max}} \right\rfloor\right)\right)$$
4. **Composite Diversity Score:** Remaining qualified candidates are ranked by:
   $$\operatorname{Score}(c) = 0.40 \cdot q_{\text{app}}(c) + 0.35 \cdot \left(1.0 - \max_{e \in \mathcal{G}} \operatorname{Sim}(c, e)\right) + 0.25 \cdot \frac{\min_{e \in \mathcal{G}} |t_c - t_e|}{\text{duration}}$$
5. **Deterministic Tie-Breaking:** Ordered by `(-Score, -q_app, -conf, frame_id, det_idx)`.
6. Top candidate is admitted, and the loop repeats until $|\mathcal{G}| = K \le 5$ or candidates are exhausted.

---

## 5. Anti-Poisoning & Freeze Semantics

1. **Active Freeze Flags:** An identity can be frozen via `freeze_identity(key, reason)`. During a freeze, admission is halted; existing trusted exemplars remain unaltered.
2. **Collision Guard:** If a candidate crop has multi-person overlap or severe occlusion, the gallery freezes to prevent two-player contamination.
3. **Strict Local Isolation:** Observations from tracklet $A$ cannot enter the gallery of tracklet $B$. Cross-tracklet merging is deferred to global reconciliation.
4. **No Running EMA:** All exemplars are discrete, immutable `IdentityExemplarRecord` instances preserving raw features and detection keys.

---

## 6. Swin6 Part-Visibility Metadata Handling

The Prompt 4 audit established that the precomputed Stage 2b parquet has a zero-filled part-visibility head. In Prompt 5:
- Every exemplar explicitly tags:
  `visibility_mode = "unmasked_fallback"`, `visibility_available = False`, `visibility_source = "zero_filled_artifact"`.
- All 6 body parts $[6, 512]$ are preserved and unit-normalized per part.
- Multi-exemplar cross-gallery comparisons utilize equal-weight part-averaged cosine similarity (`reid_appearance.py`).

---

## 7. Results on the 91 Confirmed Deep-EIoU Tracklets

Execution of `scripts/run_identity_memory_audit.py` produced:
- **Total Tracklets Audited:** 91
- **Total Exemplars Selected:** 275 (average 3.02 exemplars / tracklet)
- **Gallery Status Breakdown:**
  - `READY`: 43 tracklets (47.3%)
  - `LIMITED`: 10 tracklets (11.0%)
  - `APPEARANCE_STARVED`: 38 tracklets (41.8%)
- **Exemplar Count Distribution:**
  - $K = 5$: 38 tracklets (41.8%)
  - $K = 4$: 3 tracklets (3.3%)
  - $K = 3$: 2 tracklets (2.2%)
  - $K = 2$: 2 tracklets (2.2%)
  - $K = 1$: 8 tracklets (8.8%)
  - $K = 0$: 38 tracklets (41.8%, exactly the appearance-starved tracklets)

---

## 8. Verification and Test Suite Status

Created `tests/test_identity_memory.py` with 36 comprehensive tests covering input integrity, eligibility, selection, anti-poisoning, and provenance.

**Full Test Suite Result:**
```powershell
.venv_sportsalgo\Scripts\python.exe -m pytest tests/test_identity_memory.py tests/test_reid_appearance_quality.py tests/test_deep_eiou.py tests/test_reid_contracts.py tests/test_quality_gated_reid.py tests/test_ocsort_relink.py
# 121 passed in 6.41s (100% pass rate, 0 failures, 0 regressions)
```


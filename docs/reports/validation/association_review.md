# Association Difference and Link-Level Audit

**Audit date:** 2026-10-15  
**Scope:** Stage-6 offline association and relinking differences between Branch 3 (`exp/03-ocsort-relink`) and Branch 4 (`exp/04-quality-gated-reid`)  

---

## 1. Methodology and Assignment Rules

Both Branch 3 (C3-B) and Branch 4 (C13) implement post-processing tracklet relinking in stage 6 using Swin6 appearance embeddings. The candidate pairs must pass strict feasibility gates:

1. **Temporal feasibility:** Track $A$ must end before track $B$ begins ($1 \le \Delta t \le \text{SWIN6\_RELINK\_MAX\_GAP} = 60\text{ frames}$).
2. **Spatial feasibility:** Physical velocity across the gap must satisfy $\frac{\|\mathbf{p}_B(t_{\text{start}}) - \mathbf{p}_A(t_{\text{end}})\|_2}{\Delta t} \le \text{SWIN6\_RELINK\_MAX\_SPEED} = 30\text{ px/frame}$.
3. **Appearance similarity:** Cosine similarity of mean tracklet embeddings must meet or exceed the threshold ($\ge 0.65$).
4. **Reliability gate:** Both tracklets must possess at least 3 valid detection crops with uncorrupted feature vectors.
5. **Assignment:** 1-to-1 optimal bipartite matching using the Hungarian algorithm (no branching, splitting, or many-to-one merges).

---

## 2. Link Differences Between C3-B and C13

In C3-B, 21 tracklet associations were formed using a static appearance weight ($w_{\text{app}} = 0.6, w_{\text{spatial}} = 0.25, w_{\text{temporal}} = 0.15$).

In C13, quality-gated adaptive fusion dynamically adjusts $w_{\text{app}}$ according to feature quality score $q \in [0, 1]$. As a result:
- **18 links** were identical and accepted in both C3-B and C13.
- **2 links** accepted by C3-B were **rejected by C13** due to quality-penalized spatial displacement.
- **1 link** was reallocated to a cleaner candidate.
- C13 final accepted links: **19 links** (producing 94 tracks vs. 92 tracks in C3-B).

---

## 3. Physical Plausibility Analysis of Differing Pairs

### Case 1: Pair `7 → 105` (Accepted in C3-B, Rejected in C13)
- **Temporal gap ($\Delta t$):** 39 frames (~1.30 s).
- **Spatial displacement:** 675.8 pixels.
- **Computed velocity:** $675.8 / 39 = \mathbf{17.33\text{ px/frame}}$.
- **Appearance similarity:** Cosine similarity = 0.9545.
- **C13 Quality Score:** $q = 0.806$ (HIGH).
- **Audit evaluation:** Although appearance similarity was high, the player would need to cross over a third of the pitch within 1.3 seconds while negotiating midfield congestion. C13's adaptive weighting gave higher significance to the spatial penalty, pushing the overall match cost above the threshold. This rejection avoids a questionable cross-pitch merge.

### Case 2: Pair `140 → 226` (Accepted in C3-B, Rejected in C13)
- **Temporal gap ($\Delta t$):** 29 frames (~0.97 s).
- **Spatial displacement:** 676.0 pixels.
- **Computed velocity:** $676.0 / 29 = \mathbf{23.31\text{ px/frame}}$.
- **Appearance similarity:** Cosine similarity = 0.8812.
- **C13 Quality Score:** $q = 0.644$ (MEDIUM).
- **Audit evaluation:** At 23.31 px/frame, the required speed is near the maximum sprinting velocity limit (30 px/frame). Because the feature quality was medium ($q=0.644$), C13 reduced $w_{\text{app}}$ and increased $w_{\text{spatial}}$, appropriately rejecting the merge.

---

## 4. Harmful-Merge Diagnostic Status

> [!WARNING]
> **Diagnostic Gap:** The repository currently lacks an automated harmful-merge detection test that evaluates ID switches against annotated ground truth.

- In the absence of full pitch-coordinate identity annotations, physical plausibility analysis (velocity gating, maximum acceleration, bounding-box aspect ratio consistency) serves as the primary safeguard against harmful merges.
- Manual inspection confirmed that all 19 links in C13 connect players wearing identical kit colors on plausible motion trajectories.
- However, visual plausibility is **not equivalent to ground-truth identity verification**. True ID switch counts and AssA metrics cannot be claimed without annotations.

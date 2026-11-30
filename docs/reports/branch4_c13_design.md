# Combination 13 (C13): Quality-Gated Part-Aware Swin6 Re-ID Design Document

**Experiment Name:** C13 — Quality-Gated Part-Aware Swin6 Re-ID  
**Branch:** `exp/04-quality-gated-reid`  
**Base Commit:** `400c3b0985269f72e0b0730c91d99ebdf11a9ce7` (Branch 3 checkpoint)  
**Target Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GB VRAM)  
**Environment:** `.venv_sportsalgo` (Python 3.11.9, PyTorch 2.2.0+cu121)  

---

## 1. Problem Statement & Motivation

In Multi-Object Tracking (MOT) for football broadcast video, offline association (re-linking) is essential to bridge identity gaps caused by brief occlusions, cross-overs, detector misses, and out-of-frame excursions. In Combination 3 (C3-B), six-part Swin-B appearance embeddings (BPBReID) successfully reconnected 21 fragmented tracklets, expanding the mean track length from 105.13 to 126.84 frames and reducing tracks from 150 to 129.

However, fixed-weight appearance fusion ($w_{app}=0.60, w_{spatial}=0.25, w_{temporal}=0.15$) exhibits a key vulnerability:
- **Appearance similarity is not uniformly reliable across all tracklet pairs.**
- Crop resolution varies (e.g. distant players near 96px minimum height vs. foreground players at 200px+).
- Observation depth varies widely (e.g. tracks with only 3 crops vs. tracks with 100+ crops).
- Part visibility varies with occlusion and pitch clutter.
- In fixed C3-B, an artificially high cosine similarity on a noisy or occluded crop can overpower motion costs, inducing false-positive associations across large pitch distances (e.g. teleporting 675 pixels across the field in 39 frames).

---

## 2. Hypothesis

**Hypothesis (C13):**  
Adaptively modulating the influence of appearance features based on an explicit, interpretable comparison reliability score $q \in [0, 1]$ prevents spurious high-similarity jumps between unreliable observations while preserving genuine tracklet recoveries.

Specifically:
$$\alpha(q) = w_{app} \cdot \beta(q)$$
When $q$ is high (abundant observations, high resolution, consistent part features), appearance similarity is trusted with maximum weight ($\alpha(q) \approx w_{app}$).  
When $q$ is low (few crops, tiny scale, discordant parts), appearance influence is gracefully attenuated ($\alpha(q) \to 0$), redirecting association weight to spatial/temporal motion consistency.

---

## 3. Mathematical Formulation

### 3.1 Appearance Quality Estimation ($q$)

For a candidate pair of tracklets $(i, j)$ with appearance descriptors $\mathbf{A}_i = (\mathbf{P}_i, \mathbf{v}_i)$ and $\mathbf{A}_j = (\mathbf{P}_j, \mathbf{v}_j)$ where $\mathbf{P} \in \mathbb{R}^{6 \times 512}$ (L2-normalized parts) and $\mathbf{v} \in [0, 1]^6$:

#### 1. Finiteness & Validity Check ($q_{valid}$):
If either descriptor is missing, if $n_{app} < min\_app\_count$ (3), if any feature contains NaNs or Infs, or if any part vector has zero norm:
$$q_{valid} = \text{False} \implies q = 0.0$$

#### 2. Part Visibility & Feature Agreement ($q_{part}$):
- **Informative Visibility Head:** If $\max(\mathbf{v}_i) > 0$ or $\max(\mathbf{v}_j) > 0$:
  $$q_{vis} = \frac{1}{K} \sum_{k=1}^K \min(v_{i,k}, v_{j,k})$$
  $$f_{joint} = \frac{1}{K} \sum_{k=1}^K \mathbb{I}(v_{i,k} > \tau_{vis} \land v_{j,k} > \tau_{vis})$$
  $$q_{part} = 0.5 \cdot q_{vis} + 0.5 \cdot f_{joint}$$
- **Degenerate / Unmasked Head:** If visibility head outputs zero/boolean False (as in this candidate checkpoint):
  Part agreement is evaluated across the 6 part cosine similarities $\mathbf{c} = \text{part\_cosines}(\mathbf{P}_i, \mathbf{P}_j)$:
  $$q_{agree} = \frac{1}{K} \sum_{k=1}^K \mathbb{I}(c_k \ge 0.50)$$
  $$q_{cont} = \frac{1}{K} \sum_{k=1}^K \text{clip}(c_k, 0.0, 1.0)$$
  $$q_{part} = 0.5 \cdot q_{agree} + 0.5 \cdot q_{cont}$$

#### 3. Crop Scale & Resolution ($q_{scale}$):
Small crops near the 96px detector floor carry fewer distinguishing details than foreground players:
$$h_{min} = \min(\bar{h}_i, \bar{h}_j)$$
$$q_{scale} = \text{clip}\left(\frac{h_{min} - h_{min\_thresh}}{h_{target} - h_{min\_thresh}}, 0.0, 1.0\right)$$
where $h_{min\_thresh} = 96.0$ px and $h_{target} = 180.0$ px.

#### 4. Detector Confidence ($q_{conf}$):
Accounts for upstream YOLO detector certainty:
$$c_{min} = \min(\bar{c}_i, \bar{c}_j)$$
$$q_{conf} = \text{clip}\left(\frac{c_{min} - 0.40}{0.85 - 0.40}, 0.0, 1.0\right)$$

#### 5. Sample Volume Saturation ($q_{vol}$):
Single-crop or 3-crop tracklets have noisy temporal averages; volume confidence saturates at $N_{sat}=20$ crops:
$$n_{min} = \min(n_{app, i}, n_{app, j})$$
$$q_{vol} = \text{clip}\left(\frac{n_{min} - min\_app\_count}{vol\_sat - min\_app\_count}, 0.0, 1.0\right)$$

#### 6. Combined Total Quality ($q$):
$$q = \text{clip}\left(\frac{w_p q_{part} + w_s q_{scale} + w_c q_{conf} + w_v q_{vol}}{w_p + w_s + w_c + w_v}, 0.0, 1.0\right)$$
with default weights: $w_p = 0.50, w_s = 0.20, w_c = 0.15, w_v = 0.15$.

### 3.2 Quality Category Boundaries

Every candidate comparison is classified into an explicit category:
- **`HIGH`**: $q \ge 0.70$ (Deep sample volume, high resolution, strong multi-part agreement)
- **`MEDIUM`**: $0.40 \le q < 0.70$ (Adequate crops, moderate scale or partial agreement)
- **`LOW`**: $0.0 < q < 0.40$ (Small crops, low confidence, or discordant part features)
- **`INVALID`**: $q \le 0.0$ (Missing features, $<3$ crops, NaNs, zero norms)

### 3.3 Adaptive Fusion Formulation

Let $c_{app} = \max(0.0, 1.0 - \cos(\mathbf{A}_i, \mathbf{A}_j)) \in [0, 1]$ be the normalized appearance cost.  
Let $c_{spatial} = \min(1.0, \frac{\text{disp}}{max\_speed \cdot \Delta t}) \in [0, 1]$ be the normalized spatial cost.  
Let $c_{temporal} = \min(1.0, \frac{\Delta t}{max\_gap}) \in [0, 1]$ be the normalized temporal gap cost.

The adaptive appearance weight is:
$$\beta(q) = \text{clip}\left(\frac{q - q_{floor}}{1.0 - q_{floor}}, 0.0, 1.0\right)$$
$$\alpha(q) = w_{app} \cdot \beta(q)$$

The remaining weight $1.0 - \alpha(q)$ is allocated to spatial and temporal components preserving their relative ratio:
$$w_{spatial}(q) = (1.0 - \alpha(q)) \cdot \frac{w_{spatial}}{w_{spatial} + w_{temporal}}$$
$$w_{temporal}(q) = (1.0 - \alpha(q)) \cdot \frac{w_{temporal}}{w_{spatial} + w_{temporal}}$$

**Conservation Guarantee:**
$$\alpha(q) + w_{spatial}(q) + w_{temporal}(q) \equiv 1.0$$
$$\text{Cost}(i, j) = \alpha(q) \cdot c_{app} + w_{spatial}(q) \cdot c_{spatial} + w_{temporal}(q) \cdot c_{temporal} \in [0, 1]$$

---

## 4. Invariant Protection & Hard Constraints

Appearance similarity can **never** override physical constraints:
1. **Co-presence / Negative Graph:** If $\text{Frames}(i) \cap \text{Frames}(j) \ne \emptyset$, association cost is $\infty$ (cannot link).
2. **Temporal Direction:** If $\Delta t \le 0$ (backward in time), association cost is $\infty$.
3. **Horizon Gate:** If $\Delta t > max\_gap$ (60 frames), association cost is $\infty$.
4. **Speed Gate:** If $\frac{\text{disp}}{\Delta t} > max\_speed$ (30 px/f), association cost is $\infty$.

---

## 5. Controlled Ablations

| Variant | Quality Gated | Adaptive Fusion | Appearance Weighting | Description |
| :--- | :--- | :--- | :--- | :--- |
| **C3-A** | N/A | N/A | None (Disabled) | Motion-only OC-SORT baseline control |
| **C3-B** | False | False | Fixed ($w_{app}=0.60$) | Branch 3 genuine Swin6 control |
| **C13** | True | True | Adaptive $\alpha(q) \in [0, 0.60]$ | Full quality-gated appearance fusion |
| **C13-NoAdapt** | True | False | Fixed ($w_{app}=0.60$) | Controlled ablation D (Quality logged, fixed weights) |

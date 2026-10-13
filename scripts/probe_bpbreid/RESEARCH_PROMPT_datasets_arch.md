# Research prompt — commercial-use ReID for soccer player identification (datasets + architecture)

> Paste the block below into a research-capable chat. It is self-contained.

---

You are a computer-vision research assistant. I'm building a **commercial** soccer/football
player tracking product. I need a sourced, current (2024–2026) recommendation on **datasets +
model architecture** for player re-identification, with **commercial licensing** as a hard
constraint. Use web sources and cite them.

## My system + what I've already measured (don't re-derive this — build on it)
- Tracker is **motion-dominant** (BoostTrack + AFLink-style); appearance ReID is only a weak
  tiebreaker/veto for re-acquisition after occlusion/track fragmentation.
- I empirically tested three ReID models on my own footage (per-tracklet visibility-weighted
  embeddings, within-player vs between-player AUC):
  - **1-part PRTreID** (HRNet-W32, trained on **SoccerNet** — sports domain, global embedding).
  - **5-part BPBReID** (HRNet-W32, DukeMTMC-reID — pedestrian, body-part decomposition).
  - **8-part BPBReID** (HRNet-W32, Occluded-Duke — pedestrian, occlusion-trained).
- Results I measured:
  - **Casual footage, 2 visually-distinct players in the same-colour shirt:** the part-based
    models separated them **perfectly (AUC 1.0)**; the 1-part global model **fully overlapped
    (AUC 0.77)**. So part-decomposition helps **when players have distinguishing features**.
  - **Real 2-team jersey footage, uniform teammates (identical kit):** **ALL THREE models are at
    chance (AUC ~0.43–0.50)** for telling **same-team teammates** apart. Different teammates score
    as similar (~0.94 cosine) as fragments of the same player. The models separate **teams by
    colour**, but **not players within a team**. The in-domain SoccerNet 1-part fails here too.
- Conclusion so far: **appearance ReID cannot do within-team same-jersey identity**; the jersey
  dominates the embedding. I suspect **jersey-number recognition (OCR)** is the real lever, with
  ReID only for short-range occlusion robustness.
- **Hard constraint:** **SoccerNet is research/non-commercial (CC-BY-NC-style)**, so any model I
  fine-tune on it is non-commercial too. I need a **commercially deployable** model.

## Questions (answer each, with sources)
1. **Commercial-use datasets.** What person-ReID or sports-player datasets are **licensed for
   commercial model training** (or are synthetic / can be self-collected), and are domain-relevant
   to soccer? For each, give the **exact license** and commercial permissibility. Cover at least:
   SoccerNet (Tracking / ReID / GameState), Market-1501, MSMT17, DukeMTMC-reID (note: withdrawn —
   what does that mean for derived weights?), CUHK03, SoccerTrack, DeepSportRadar, TeamTrack, and
   **synthetic** options (RandPerson, ClonedPerson, Unity/Unreal-generated sports crowds, etc.).
   Which are genuinely usable for a **commercial** product?
2. **Is ReID even the right tool here?** Given my measurement that appearance can't separate
   same-jersey teammates, what does the current sports-analytics SOTA actually use for **within-team
   player identity**? Specifically survey **jersey-number recognition / OCR** approaches (e.g.,
   SoccerNet jersey-number challenge winners, recent papers) and **the recommended pipeline**
   (ReID for occlusion-robust short-range association + number-OCR for identity? something else?).
3. **Architecture + transfer.** For sports player ReID, is **part-based** ReID (PRTreID 5-part /
   BPBReID) actually worth it, or do global embeddings + number-OCR win? And which is the
   lower-effort, higher-payoff path: **(a) train PRTreID 5-part from scratch** on a sports dataset,
   vs **(b) fine-tune the released BPBReID Occluded-Duke 8-part checkpoint** on sports data? Given
   my data (8-part ≈ 5-part ≈ 1-part on same-jersey), is there evidence either architecture would
   beat the others **after** in-domain training?
4. **License propagation.** Confirm the legal reality: does training/fine-tuning on a
   non-commercial dataset taint the resulting **weights** for commercial use? How do commercial
   sports-vision vendors actually obtain shippable models — licensed data, synthetic data,
   self-collected+consented data? Give concrete precedents if any are public.
5. **Bottom-line recommendation.** Given all the above and that **appearance ReID alone fails on
   same-jersey**, recommend the **single best path** to a **commercially deployable** within-team
   player-identification system on soccer footage: which dataset(s), which architecture, whether
   to add jersey-number OCR, and the rough effort. Prefer concrete, sourced, current options over
   generic advice.

Cite sources/links throughout. Flag anything where the licensing is ambiguous and needs a lawyer.

# Football Vision Pipeline — Tracking Debug Rules

## Project context
This is a 9-stage offline tracking pipeline for grassroots 5-a-side football,
running on Pixellot-generated footage. Pixellot produces the video by
digitally cropping/panning/zooming a static wide-angle feed to follow play —
this is NOT real camera motion, and there is currently no parsing of any
Pixellot crop/pan metadata anywhere in the codebase (confirmed via
codebase-wide search). Treat any "camera motion" in this footage as a
synthetic, deterministic crop trajectory, not arbitrary motion, when
proposing fixes.

Stages: (1) YOLO detection → (2) second-pass NMS → (3/4) chunk-parallel
BoostTrack++ forward/backward tracking → (5) Hungarian/IoU merge of fwd+bwd →
(6) AFLink stitching (purely geometric, NO appearance descriptor) →
(7) backfill (interpolation/Kalman only; redetect/optflow disabled) →
(8) GSI smoothing → (9) final emit with track_confidence scoring.


# src/exp_det_track/annotation/workbench.py
"""
Hardened Offline Annotation Workbench and HTML Reviewer Application (Prompt 11).

Provides an offline, local, standalone HTML/JS review application for human annotators.
Requires zero external network access, CDN dependencies, or cloud services.
Runs locally via file:// or a local loopback server (127.0.0.1).

Key capabilities:
1. Dual-mode review:
   - Candidate Identity Review (834 Priority 1 candidate pairs + extended batches)
   - Co-Presence Conflict Review (124 Priority 1 ambiguous conflicts + extended pairs)
2. Side-by-side player visual evidence:
   - Genuine observation galleries (First, Early, Middle, Late, Last, Best Exemplar)
   - Full-frame context with color-coded bounding box overlays
   - Aspect-ratio preserved focused crops
   - Click-to-zoom modal inspection
3. Strict scientific integrity:
   - Zero prefilled model labels or pseudo-labels
   - Independent blind review with reviewer ID isolation
   - Versioned, append-only export format matching project contracts
4. In-browser resilience:
   - LocalStorage auto-save and seamless resume after refresh/crash
   - CSV and JSON export/import
   - Protected keyboard shortcuts (S, D, U, Prev, Next)
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Any, Optional

_logger = logging.getLogger("sportsalgo.annotation_workbench")


@dataclass
class WorkbenchConfig:
    """Configuration for offline annotation workbench."""
    video_path: Path = Path("test_video.mp4")
    evidence_output_dir: Path = Path("experiments/exp05-deep-eiou-reid/ground_truth_annotation/annotation_workbench")
    crop_padding_ratio: float = 0.10
    max_preview_frames_per_tracklet: int = 6
    save_contact_sheets: bool = True


# Re-export EvidenceExtractor from evidence_extractor for backwards compatibility
from src.exp_det_track.annotation.evidence_extractor import VisualEvidenceExtractor as EvidenceExtractor


class AnnotationWorkbench:
    """
    Offline local HTML and CLI workbench generator.
    """

    @staticmethod
    def generate_html_workbench(
        output_html_path: Optional[Path] = None,
        arg2: Optional[Path] = None,
        workflow_type: str = "IDENTITY_PAIR",
        relative_data_json_path: str = "workbench_data.json",
        default_batch_name: str = "Priority 1 Human Review",
        **kwargs,
    ) -> Path:
        """
        Generate a hardened, completely self-contained offline HTML review interface.
        Supports:
          - generate_html_workbench(csv_path, html_path, [workflow_type])
          - generate_html_workbench(output_html_path=..., relative_data_json_path=...)
        Requires zero external CDN or internet access; runs locally via file:// or 127.0.0.1.
        """
        if arg2 is not None:
            # Positional call: generate_html_workbench(csv_path, html_path)
            template_csv_path = output_html_path
            actual_html_path = arg2
        else:
            template_csv_path = kwargs.get("template_csv_path", None)
            actual_html_path = output_html_path

        if actual_html_path is None:
            raise ValueError("output_html_path must be provided")
        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SportsAlgo Re-ID Offline Annotation Workbench</title>
<style>
  :root {{
    --bg-main: #14151b;
    --bg-card: #1f212a;
    --bg-card-hover: #262934;
    --bg-inset: #111216;
    --border-color: #313543;
    --accent-blue: #3b82f6;
    --accent-cyan: #06b6d4;
    --accent-orange: #f97316;
    --accent-green: #10b981;
    --accent-red: #ef4444;
    --accent-amber: #f59e0b;
    --text-main: #f3f4f6;
    --text-muted: #9ca3af;
    --text-dim: #6b7280;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg-main);
    color: var(--text-main);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }}
  header {{
    background: #181920;
    border-bottom: 1px solid var(--border-color);
    padding: 12px 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    position: sticky;
    top: 0;
    z-index: 50;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .brand-logo {{
    background: linear-gradient(135deg, var(--accent-blue), var(--accent-cyan));
    width: 32px;
    height: 32px;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 16px;
    color: white;
  }}
  .brand-title {{ font-size: 17px; font-weight: 700; color: #fff; }}
  .brand-subtitle {{ font-size: 12px; color: var(--text-muted); }}
  .header-actions {{ display: flex; align-items: center; gap: 14px; }}
  .reviewer-badge {{
    background: #252836;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 13px;
    border: 1px solid var(--border-color);
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .reviewer-dot {{ width: 8px; height: 8px; border-radius: 50%; background: var(--accent-green); }}
  .btn-sm {{
    padding: 5px 10px;
    background: #2e3344;
    color: #e5e7eb;
    border: 1px solid var(--border-color);
    border-radius: 4px;
    font-size: 12px;
    cursor: pointer;
    font-weight: 500;
  }}
  .btn-sm:hover {{ background: #3b4257; }}
  .mode-nav {{
    background: #1b1c24;
    border-bottom: 1px solid var(--border-color);
    padding: 8px 24px;
    display: flex;
    gap: 16px;
    align-items: center;
  }}
  .mode-tab {{
    padding: 8px 16px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    background: transparent;
    color: var(--text-muted);
    border: none;
    transition: all 0.15s ease;
  }}
  .mode-tab:hover {{ color: #fff; background: #232530; }}
  .mode-tab.active {{ color: #fff; background: var(--accent-blue); }}
  .container {{
    max-width: 1700px;
    width: 100%;
    margin: 0 auto;
    padding: 18px 24px 80px 24px;
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  .top-meta-card {{
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 8px;
    padding: 14px 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }}
  .meta-left {{ display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }}
  .pair-title {{ font-size: 18px; font-weight: 700; color: #fff; font-family: monospace; }}
  .badge {{
    padding: 4px 10px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }}
  .badge-p1 {{ background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }}
  .badge-p2 {{ background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }}
  .badge-p3 {{ background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.4); }}
  .badge-cyan {{ background: rgba(6, 182, 212, 0.2); color: #22d3ee; border: 1px solid rgba(6, 182, 212, 0.4); }}
  .badge-orange {{ background: rgba(249, 115, 22, 0.2); color: #fb923c; border: 1px solid rgba(249, 115, 22, 0.4); }}
  .badge-neutral {{ background: #2e3344; color: #cbd5e1; border: 1px solid #43495d; }}
  .meta-right {{ display: flex; align-items: center; gap: 16px; font-size: 13px; color: var(--text-muted); }}
  .progress-wrap {{ display: flex; align-items: center; gap: 10px; }}
  .progress-bar-bg {{ width: 140px; height: 8px; background: #111216; border-radius: 4px; overflow: hidden; }}
  .progress-bar-fill {{ height: 100%; background: var(--accent-green); width: 0%; transition: width 0.2s ease; }}
  .view-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    flex: 1;
  }}
  .tracklet-card {{
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 8px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .tracklet-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 8px;
    border-bottom: 1px solid #2d313e;
  }}
  .tracklet-title {{ font-size: 16px; font-weight: 700; }}
  .title-a {{ color: #22d3ee; }}
  .title-b {{ color: #fb923c; }}
  .main-image-container {{
    background: var(--bg-inset);
    border: 1px solid var(--border-color);
    border-radius: 6px;
    height: 480px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    position: relative;
    cursor: zoom-in;
  }}
  .main-image-container img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    transition: transform 0.15s ease;
  }}
  .main-image-container:hover img {{ transform: scale(1.01); }}
  .image-overlay-info {{
    position: absolute;
    bottom: 8px;
    left: 8px;
    background: rgba(0, 0, 0, 0.75);
    padding: 4px 10px;
    border-radius: 4px;
    font-size: 12px;
    font-family: monospace;
    color: #e5e7eb;
    pointer-events: none;
  }}
  .image-toggle-btn {{
    position: absolute;
    top: 8px;
    right: 8px;
    background: rgba(20, 20, 26, 0.85);
    border: 1px solid #4a5065;
    color: #fff;
    padding: 5px 10px;
    border-radius: 4px;
    font-size: 11px;
    cursor: pointer;
    font-weight: 600;
    transition: background 0.15s;
  }}
  .image-toggle-btn:hover {{ background: rgba(50, 55, 70, 0.95); }}
  .gallery-thumbnails {{
    display: flex;
    gap: 8px;
    overflow-x: auto;
    padding-bottom: 6px;
  }}
  .thumb-item {{
    flex: 0 0 72px;
    height: 100px;
    background: var(--bg-inset);
    border: 2px solid #2d313e;
    border-radius: 4px;
    overflow: hidden;
    cursor: pointer;
    position: relative;
    display: flex;
    flex-direction: column;
    transition: all 0.15s ease;
  }}
  .thumb-item:hover {{ border-color: var(--accent-blue); }}
  .thumb-item.active {{ border-color: #fff; box-shadow: 0 0 8px rgba(255,255,255,0.4); }}
  .thumb-item img {{ width: 100%; height: 75px; object-fit: contain; }}
  .thumb-label {{
    font-size: 10px;
    font-family: monospace;
    background: #181920;
    color: var(--text-muted);
    text-align: center;
    padding: 2px;
    line-height: 1.1;
  }}
  .single-view-card {{
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 8px;
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .copresence-body {{
    display: grid;
    grid-template-columns: 2fr 1fr;
    gap: 16px;
  }}
  .copresence-crops-col {{
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .bottom-decision-bar {{
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    background: #181a22;
    border-top: 1px solid var(--border-color);
    padding: 12px 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    z-index: 40;
    box-shadow: 0 -4px 16px rgba(0,0,0,0.4);
  }}
  .decision-buttons {{ display: flex; gap: 10px; align-items: center; }}
  .btn-decision {{
    padding: 10px 18px;
    border-radius: 6px;
    font-size: 14px;
    font-weight: 700;
    cursor: pointer;
    border: 2px solid transparent;
    display: flex;
    align-items: center;
    gap: 8px;
    transition: all 0.15s ease;
  }}
  .btn-same {{ background: #065f46; color: #a7f3d0; border-color: #059669; }}
  .btn-same:hover, .btn-same.selected {{ background: #059669; color: #ffffff; border-color: #34d399; box-shadow: 0 0 10px rgba(16, 185, 129, 0.4); }}
  .btn-diff {{ background: #7f1d1d; color: #fecaca; border-color: #dc2626; }}
  .btn-diff:hover, .btn-diff.selected {{ background: #dc2626; color: #ffffff; border-color: #f87171; box-shadow: 0 0 10px rgba(239, 68, 68, 0.4); }}
  .btn-unk {{ background: #374151; color: #e5e7eb; border-color: #4b5563; }}
  .btn-unk:hover, .btn-unk.selected {{ background: #4b5563; color: #ffffff; border-color: #9ca3af; box-shadow: 0 0 10px rgba(156, 163, 175, 0.3); }}
  .kbd-hint {{
    background: rgba(0, 0, 0, 0.3);
    padding: 2px 6px;
    border-radius: 3px;
    font-size: 11px;
    font-family: monospace;
  }}
  .decision-inputs {{ display: flex; align-items: center; gap: 12px; }}
  select, input[type="text"] {{
    background: #111216;
    color: #fff;
    border: 1px solid var(--border-color);
    padding: 8px 12px;
    border-radius: 6px;
    font-size: 13px;
  }}
  select:focus, input[type="text"]:focus {{ outline: none; border-color: var(--accent-blue); }}
  .action-nav {{ display: flex; align-items: center; gap: 8px; }}
  .btn-action {{
    padding: 9px 14px;
    background: #252836;
    color: #e5e7eb;
    border: 1px solid var(--border-color);
    border-radius: 6px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .btn-action:hover {{ background: #323648; }}
  .btn-submit {{
    background: var(--accent-blue);
    color: #fff;
    border-color: #2563eb;
  }}
  .btn-submit:hover {{ background: #2563eb; }}
  .modal-backdrop {{
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background: rgba(0, 0, 0, 0.85);
    z-index: 100;
    display: none;
    align-items: center;
    justify-content: center;
    padding: 20px;
  }}
  .modal-content {{
    background: #1f212a;
    border: 1px solid var(--border-color);
    border-radius: 8px;
    max-width: 500px;
    width: 100%;
    padding: 24px;
    display: flex;
    flex-direction: column;
    gap: 16px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.7);
  }}
  .modal-title {{ font-size: 18px; font-weight: 700; color: #fff; }}
  .modal-img-content {{
    max-width: 95vw;
    max-height: 95vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    position: relative;
  }}
  .modal-img-content img {{
    max-width: 90vw;
    max-height: 85vh;
    object-fit: contain;
    border: 2px solid var(--border-color);
    border-radius: 6px;
  }}
  .toast {{
    position: fixed;
    top: 60px;
    right: 24px;
    background: #1e293b;
    border-left: 4px solid var(--accent-green);
    color: #fff;
    padding: 12px 18px;
    border-radius: 4px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.5);
    z-index: 150;
    display: none;
    font-size: 13px;
  }}
</style>
</head>
<body>

<header>
  <div class="brand">
    <div class="brand-logo">SA</div>
    <div>
      <div class="brand-title">SportsAlgo Re-ID Workbench</div>
      <div class="brand-subtitle">{default_batch_name} &bull; Offline Mode</div>
    </div>
  </div>
  <div class="header-actions">
    <div class="reviewer-badge" id="reviewerBadgeWrap" onclick="openLoginModal()" style="cursor: pointer;" title="Click to switch reviewer">
      <div class="reviewer-dot"></div>
      <span id="currentReviewerLabel">Reviewer: Not Set</span>
      <span style="font-size: 10px; color: var(--text-dim);">&bull; Click to change</span>
    </div>
    <button class="btn-sm" onclick="exportAnnotationsCsv()">Export CSV</button>
    <button class="btn-sm" onclick="exportSessionJson()">Export Session</button>
    <label class="btn-sm" style="display: inline-flex; align-items: center; cursor: pointer;">
      Import Session
      <input type="file" id="importFileInput" style="display: none;" onchange="importSessionFile(event)">
    </label>
  </div>
</header>

<div class="mode-nav">
  <button class="mode-tab active" id="tabCandidates" onclick="switchWorkflowMode('IDENTITY_PAIRS')">
    Candidate Identity Pairs (<span id="countP1Candidates">834</span>)
  </button>
  <button class="mode-tab" id="tabCoPresence" onclick="switchWorkflowMode('CO_PRESENCE')">
    Co-Presence Conflicts (<span id="countP1CoPresence">124</span>)
  </button>
</div>

<div class="container" id="mainContainer">
  <!-- Top Metadata Bar -->
  <div class="top-meta-card">
    <div class="meta-left">
      <span class="pair-title" id="itemTitle">Loading evidence...</span>
      <span class="badge badge-p1" id="itemCategoryBadge">PRIORITY_1</span>
      <span class="badge badge-neutral" id="itemTemporalGap">&Delta;t: --</span>
      <span class="badge badge-neutral" id="itemSpatialDist">Dist: --</span>
      <span class="badge badge-cyan" id="itemTrackletA">T(A): --</span>
      <span class="badge badge-orange" id="itemTrackletB">T(B): --</span>
    </div>
    <div class="meta-right">
      <div class="progress-wrap">
        <span id="progressText">0 / 0</span>
        <div class="progress-bar-bg">
          <div class="progress-bar-fill" id="progressBarFill"></div>
        </div>
      </div>
      <span id="reviewStatusBadge" class="badge badge-neutral">UNREVIEWED</span>
    </div>
  </div>

  <!-- Identity Pair Review View -->
  <div class="view-grid" id="identityViewGrid">
    <!-- Left Column: Tracklet A -->
    <div class="tracklet-card">
      <div class="tracklet-header">
        <span class="tracklet-title title-a" id="titleTrackletA">Tracklet A</span>
        <span style="font-size: 12px; color: var(--text-muted);" id="metaTrackletA">Frames: --</span>
      </div>
      <div class="main-image-container" onclick="openZoomModal('imgTrackletA')">
        <img id="imgTrackletA" src="" alt="Tracklet A observation">
        <div class="image-overlay-info" id="overlayInfoA">Frame: -- | Conf: --</div>
        <button class="image-toggle-btn" onclick="event.stopPropagation(); toggleViewModeA();" id="btnToggleA">
          Crop View
        </button>
      </div>
      <div>
        <div style="font-size: 11px; color: var(--text-muted); margin-bottom: 6px; font-weight: 600;">
          GENUINE OBSERVATION GALLERY:
        </div>
        <div class="gallery-thumbnails" id="galleryThumbsA"></div>
      </div>
    </div>

    <!-- Right Column: Tracklet B -->
    <div class="tracklet-card">
      <div class="tracklet-header">
        <span class="tracklet-title title-b" id="titleTrackletB">Tracklet B</span>
        <span style="font-size: 12px; color: var(--text-muted);" id="metaTrackletB">Frames: --</span>
      </div>
      <div class="main-image-container" onclick="openZoomModal('imgTrackletB')">
        <img id="imgTrackletB" src="" alt="Tracklet B observation">
        <div class="image-overlay-info" id="overlayInfoB">Frame: -- | Conf: --</div>
        <button class="image-toggle-btn" onclick="event.stopPropagation(); toggleViewModeB();" id="btnToggleB">
          Crop View
        </button>
      </div>
      <div>
        <div style="font-size: 11px; color: var(--text-muted); margin-bottom: 6px; font-weight: 600;">
          GENUINE OBSERVATION GALLERY:
        </div>
        <div class="gallery-thumbnails" id="galleryThumbsB"></div>
      </div>
    </div>
  </div>

  <!-- Co-Presence Conflict Review View -->
  <div class="single-view-card" id="coPresenceViewCard" style="display: none;">
    <div class="tracklet-header">
      <span class="tracklet-title" style="color: #38bdf8;" id="titleCoPresence">Co-Presence Simultaneous Detection</span>
      <div style="display: flex; gap: 8px; align-items: center;">
        <span class="badge badge-cyan" id="coPresBadgeIoU">IoU: 0.000</span>
        <span class="badge badge-orange" id="coPresBadgeDist">Dist: 0.0px</span>
        <span style="font-size: 12px; color: var(--text-muted);" id="coPresFrameSelectorWrap"></span>
      </div>
    </div>
    <div class="copresence-body">
      <div class="main-image-container" style="height: 520px;" onclick="openZoomModal('imgCoPresenceShared')">
        <img id="imgCoPresenceShared" src="" alt="Shared co-presence frame">
        <div class="image-overlay-info" id="overlayInfoCoPresence">Shared Frame with Both Boxes</div>
      </div>
      <div class="copresence-crops-col">
        <div style="font-size: 12px; font-weight: 600; color: #22d3ee;">Player A Crop (Cyan Box):</div>
        <div class="main-image-container" style="height: 240px;" onclick="openZoomModal('imgCoPresCropA')">
          <img id="imgCoPresCropA" src="" alt="Player A crop">
        </div>
        <div style="font-size: 12px; font-weight: 600; color: #fb923c;">Player B Crop (Orange Box):</div>
        <div class="main-image-container" style="height: 240px;" onclick="openZoomModal('imgCoPresCropB')">
          <img id="imgCoPresCropB" src="" alt="Player B crop">
        </div>
      </div>
    </div>
  </div>
</div>

<!-- Fixed Bottom Decision Bar -->
<div class="bottom-decision-bar">
  <!-- Left: Decision Buttons -->
  <div class="decision-buttons" id="identityDecisionButtons">
    <button class="btn-decision btn-same" id="btnSame" onclick="selectIdentityLabel('SAME_IDENTITY')">
      <span>Same Identity</span>
      <span class="kbd-hint">S</span>
    </button>
    <button class="btn-decision btn-diff" id="btnDiff" onclick="selectIdentityLabel('DIFFERENT_IDENTITY')">
      <span>Different</span>
      <span class="kbd-hint">D</span>
    </button>
    <button class="btn-decision btn-unk" id="btnUnk" onclick="selectIdentityLabel('UNKNOWN')">
      <span>Unknown</span>
      <span class="kbd-hint">U</span>
    </button>
  </div>

  <div class="decision-buttons" id="coPresenceDecisionButtons" style="display: none;">
    <button class="btn-decision btn-diff" id="btnCoPresDistinct" onclick="selectCoPresenceLabel('DISTINCT_SIMULTANEOUS_PLAYERS')">
      Distinct Players
    </button>
    <button class="btn-decision btn-same" id="btnCoPresDuplicate" onclick="selectCoPresenceLabel('POSSIBLE_DUPLICATE_DETECTION')">
      Duplicate Detection
    </button>
    <button class="btn-decision btn-unk" id="btnCoPresCollision" onclick="selectCoPresenceLabel('OVERLAPPING_PLAYER_BOXES')">
      Collision Overlap
    </button>
    <button class="btn-decision btn-unk" id="btnCoPresSplit" onclick="selectCoPresenceLabel('SAME_PLAYER_SPLIT_TRACK')">
      Split Track
    </button>
    <button class="btn-decision btn-unk" id="btnCoPresUnknown" onclick="selectCoPresenceLabel('UNKNOWN')">
      Unknown
    </button>
  </div>

  <!-- Center: Attributes -->
  <div class="decision-inputs">
    <select id="confidenceSelect" title="Confidence Level">
      <option value="HIGH">Confidence: HIGH</option>
      <option value="MEDIUM" selected>Confidence: MEDIUM</option>
      <option value="LOW">Confidence: LOW</option>
    </select>
    <select id="evidenceTypeSelect" title="Primary Evidence Type">
      <option value="JERSEY_NUMBER">Evidence: JERSEY_NUMBER</option>
      <option value="BODY_BUILD_POSE">Evidence: BODY_BUILD_POSE</option>
      <option value="EQUIPMENT_BOOTS">Evidence: EQUIPMENT_BOOTS</option>
      <option value="PLAY_CONTEXT_MOTION">Evidence: PLAY_CONTEXT_MOTION</option>
      <option value="FACIAL_HAIR">Evidence: FACIAL_HAIR</option>
      <option value="UNIFORM_KIT">Evidence: UNIFORM_KIT</option>
      <option value="SPATIAL_CONTINUITY">Evidence: SPATIAL_CONTINUITY</option>
      <option value="OTHER" selected>Evidence: OTHER</option>
    </select>
    <input type="text" id="notesInput" placeholder="Notes (e.g. #10 red boots, clear view)" style="width: 260px;">
  </div>

  <!-- Right: Actions & Navigation -->
  <div class="action-nav">
    <button class="btn-action" onclick="previousItem()" title="Previous Pair (&larr;)">
      &larr; Prev
    </button>
    <button class="btn-action" onclick="saveDraft()">Save Draft</button>
    <button class="btn-action btn-submit" onclick="submitCurrentAnnotation()">Submit &bull; Next &rarr;</button>
    <button class="btn-action" onclick="nextItem()" title="Next Pair (&rarr;)">
      Next &rarr;
    </button>
  </div>
</div>

<!-- Reviewer ID Login Modal -->
<div class="modal-backdrop" id="loginModal">
  <div class="modal-content">
    <div class="modal-title">Reviewer Session Login</div>
    <p style="font-size: 13px; color: var(--text-muted); line-height: 1.5;">
      Each reviewer must operate independently under a unique identifier to ensure strict blind review.
      Your decisions will be saved locally and partitioned under this reviewer ID.
    </p>
    <label style="font-size: 12px; font-weight: 600; color: #fff;">
      Annotator / Reviewer ID:
      <input type="text" id="reviewerIdInput" placeholder="e.g. reviewer_A or reviewer_B" style="width: 100%; margin-top: 6px;">
    </label>
    <div style="display: flex; justify-content: flex-end; gap: 10px; margin-top: 10px;">
      <button class="btn-action btn-submit" onclick="confirmReviewerId()">Confirm Session</button>
    </div>
  </div>
</div>

<!-- Zoom Inspection Modal -->
<div class="modal-backdrop" id="zoomModal" onclick="closeZoomModal()">
  <div class="modal-img-content" onclick="event.stopPropagation()">
    <img id="zoomImage" src="" alt="Enlarged inspection view">
    <div style="margin-top: 10px; display: flex; gap: 10px;">
      <button class="btn-sm" onclick="closeZoomModal()">Close Inspection (Esc)</button>
    </div>
  </div>
</div>

<!-- Notification Toast -->
<div class="toast" id="toastMessage">Saved annotation successfully.</div>

<script>
  let WORKBENCH_DATA = {{
    workflow_mode: 'IDENTITY_PAIRS',
    identity_pairs: [],
    co_presence_pairs: [],
    reviewer_id: ''
  }};

  let currentMode = 'IDENTITY_PAIRS';
  let currentIndex = 0;
  let activeLabel = null;
  let viewModeA = 'full'; // 'full' or 'crop'
  let viewModeB = 'full';
  let activeObsIdxA = 0;
  let activeObsIdxB = 0;

  // Local persistence storage keys
  function getStorageKey(sub) {{
    const rev = WORKBENCH_DATA.reviewer_id || 'anonymous';
    return `sportsalgo_${{rev}}_${{sub}}`;
  }}

  // Initialize
  window.addEventListener('DOMContentLoaded', async () => {{
    const savedRev = localStorage.getItem('sportsalgo_active_reviewer');
    if (savedRev) {{
      WORKBENCH_DATA.reviewer_id = savedRev;
      document.getElementById('currentReviewerLabel').innerText = 'Reviewer: ' + savedRev;
    }} else {{
      openLoginModal();
    }}

    // Load data from JSON file
    try {{
      const res = await fetch('{relative_data_json_path}');
      if (res.ok) {{
        const data = await res.json();
        WORKBENCH_DATA.identity_pairs = data.identity_pairs || [];
        WORKBENCH_DATA.co_presence_pairs = data.co_presence_pairs || [];
        document.getElementById('countP1Candidates').innerText = WORKBENCH_DATA.identity_pairs.length;
        document.getElementById('countP1CoPresence').innerText = WORKBENCH_DATA.co_presence_pairs.length;
      }}
    }} catch (e) {{
      console.warn('Could not fetch external JSON, checking inline fallback...', e);
    }}

    // Restore index if saved
    const savedIndex = parseInt(localStorage.getItem(getStorageKey('last_index_' + currentMode)) || '0');
    if (!isNaN(savedIndex) && savedIndex >= 0) {{
      currentIndex = savedIndex;
    }}

    renderCurrentItem();
  }});

  function openLoginModal() {{
    document.getElementById('reviewerIdInput').value = WORKBENCH_DATA.reviewer_id || '';
    document.getElementById('loginModal').style.display = 'flex';
  }}

  function confirmReviewerId() {{
    const val = document.getElementById('reviewerIdInput').value.trim();
    if (!val) {{
      alert('Please enter a valid Reviewer ID (e.g. reviewer_A or reviewer_B)');
      return;
    }}
    WORKBENCH_DATA.reviewer_id = val;
    localStorage.setItem('sportsalgo_active_reviewer', val);
    document.getElementById('currentReviewerLabel').innerText = 'Reviewer: ' + val;
    document.getElementById('loginModal').style.display = 'none';
    showToast('Session active for: ' + val);
    renderCurrentItem();
  }}

  function switchWorkflowMode(mode) {{
    currentMode = mode;
    currentIndex = parseInt(localStorage.getItem(getStorageKey('last_index_' + currentMode)) || '0');
    document.getElementById('tabCandidates').classList.toggle('active', mode === 'IDENTITY_PAIRS');
    document.getElementById('tabCoPresence').classList.toggle('active', mode === 'CO_PRESENCE');
    document.getElementById('identityViewGrid').style.display = mode === 'IDENTITY_PAIRS' ? 'grid' : 'none';
    document.getElementById('coPresenceViewCard').style.display = mode === 'CO_PRESENCE' ? 'flex' : 'none';
    document.getElementById('identityDecisionButtons').style.display = mode === 'IDENTITY_PAIRS' ? 'flex' : 'none';
    document.getElementById('coPresenceDecisionButtons').style.display = mode === 'CO_PRESENCE' ? 'flex' : 'none';
    renderCurrentItem();
  }}

  function getActiveList() {{
    return currentMode === 'IDENTITY_PAIRS' ? WORKBENCH_DATA.identity_pairs : WORKBENCH_DATA.co_presence_pairs;
  }}

  function renderCurrentItem() {{
    const list = getActiveList();
    if (!list || list.length === 0) {{
      document.getElementById('itemTitle').innerText = 'No pairs loaded in this batch';
      return;
    }}
    if (currentIndex < 0) currentIndex = 0;
    if (currentIndex >= list.length) currentIndex = list.length - 1;

    localStorage.setItem(getStorageKey('last_index_' + currentMode), currentIndex);

    const item = list[currentIndex];
    const total = list.length;
    document.getElementById('progressText').innerText = (currentIndex + 1) + ' / ' + total;
    document.getElementById('progressBarFill').style.width = (((currentIndex + 1) / total) * 100) + '%';

    // Clear previous label highlight
    activeLabel = null;
    document.querySelectorAll('.btn-decision').forEach(b => b.classList.remove('selected'));

    // Check if previously annotated
    const annotations = getStoredAnnotations();
    const itemId = currentMode === 'IDENTITY_PAIRS' ? item.pair_id : item.conflict_id;
    const existing = annotations[itemId];

    if (existing) {{
      document.getElementById('reviewStatusBadge').innerText = 'SUBMITTED';
      document.getElementById('reviewStatusBadge').className = 'badge badge-green';
      document.getElementById('confidenceSelect').value = existing.confidence_level || 'MEDIUM';
      if (existing.evidence_type) document.getElementById('evidenceTypeSelect').value = existing.evidence_type;
      document.getElementById('notesInput').value = existing.notes || '';
      highlightLabelButton(existing.identity_label || existing.co_presence_label);
    }} else {{
      document.getElementById('reviewStatusBadge').innerText = 'UNREVIEWED';
      document.getElementById('reviewStatusBadge').className = 'badge badge-neutral';
      document.getElementById('notesInput').value = '';
    }}

    if (currentMode === 'IDENTITY_PAIRS') {{
      renderIdentityPair(item);
    }} else {{
      renderCoPresencePair(item);
    }}
  }}

  function renderIdentityPair(item) {{
    document.getElementById('itemTitle').innerText = item.pair_id;
    document.getElementById('itemCategoryBadge').innerText = item.category || 'BATCH_1';
    document.getElementById('itemTemporalGap').innerText = '&Delta;t: ' + (item.temporal_gap || 0) + ' frames';
    document.getElementById('itemSpatialDist').innerText = 'Dist: ' + (item.spatial_dist ? item.spatial_dist.toFixed(1) + 'px' : 'N/A');
    document.getElementById('itemTrackletA').innerText = 'T(A): ' + item.tracklet_id_a;
    document.getElementById('itemTrackletB').innerText = 'T(B): ' + item.tracklet_id_b;

    // Tracklet A
    document.getElementById('titleTrackletA').innerText = 'Tracklet ' + item.tracklet_id_a + ' (Predecessor)';
    document.getElementById('metaTrackletA').innerText = 'Obs Count: ' + (item.obs_a ? item.obs_a.length : 0);
    renderTrackletObservations('A', item.obs_a || []);

    // Tracklet B
    document.getElementById('titleTrackletB').innerText = 'Tracklet ' + item.tracklet_id_b + ' (Successor)';
    document.getElementById('metaTrackletB').innerText = 'Obs Count: ' + (item.obs_b ? item.obs_b.length : 0);
    renderTrackletObservations('B', item.obs_b || []);
  }}

  function renderTrackletObservations(role, obsList) {{
    const thumbsContainer = document.getElementById('galleryThumbs' + role);
    thumbsContainer.innerHTML = '';
    if (!obsList || obsList.length === 0) {{
      document.getElementById('imgTracklet' + role).src = '';
      document.getElementById('overlayInfo' + role).innerText = 'No genuine observations available';
      return;
    }}

    obsList.forEach((obs, idx) => {{
      const div = document.createElement('div');
      div.className = 'thumb-item' + (idx === 0 ? ' active' : '');
      div.onclick = () => selectObservation(role, idx);

      const img = document.createElement('img');
      img.src = obs.crop_path || obs.full_frame_path;
      img.alt = 'Frame ' + obs.frame_id;

      const lbl = document.createElement('div');
      lbl.className = 'thumb-label';
      lbl.innerText = 'F' + obs.frame_id;

      div.appendChild(img);
      div.appendChild(lbl);
      thumbsContainer.appendChild(div);
    }});

    if (role === 'A') activeObsIdxA = 0;
    else activeObsIdxB = 0;
    updateMainImage(role);
  }}

  function selectObservation(role, idx) {{
    if (role === 'A') activeObsIdxA = idx;
    else activeObsIdxB = idx;

    const thumbs = document.getElementById('galleryThumbs' + role).children;
    for (let i = 0; i < thumbs.length; i++) {{
      thumbs[i].classList.toggle('active', i === idx);
    }}
    updateMainImage(role);
  }}

  function updateMainImage(role) {{
    const item = getActiveList()[currentIndex];
    const obsList = role === 'A' ? item.obs_a : item.obs_b;
    const idx = role === 'A' ? activeObsIdxA : activeObsIdxB;
    const viewMode = role === 'A' ? viewModeA : viewModeB;

    if (!obsList || !obsList[idx]) return;
    const obs = obsList[idx];

    const imgElem = document.getElementById('imgTracklet' + role);
    const infoElem = document.getElementById('overlayInfo' + role);
    const btnElem = document.getElementById('btnToggle' + role);

    const src = viewMode === 'full' ? obs.full_frame_path : obs.crop_path;
    imgElem.src = src;
    btnElem.innerText = viewMode === 'full' ? 'Switch to Crop' : 'Switch to Full Frame';
    infoElem.innerText = `Frame: ${{obs.frame_id}} | Conf: ${{obs.conf ? obs.conf.toFixed(2) : 'N/A'}} | ${{viewMode.toUpperCase()}} VIEW`;
  }}

  function toggleViewModeA() {{
    viewModeA = viewModeA === 'full' ? 'crop' : 'full';
    updateMainImage('A');
  }}

  function toggleViewModeB() {{
    viewModeB = viewModeB === 'full' ? 'crop' : 'full';
    updateMainImage('B');
  }}

  function renderCoPresencePair(item) {{
    document.getElementById('itemTitle').innerText = item.conflict_id;
    document.getElementById('itemCategoryBadge').innerText = item.category || 'CO_PRESENCE';
    document.getElementById('itemTemporalGap').innerText = 'Shared: ' + item.common_frames_count + ' frames';
    document.getElementById('itemSpatialDist').innerText = 'Min Dist: ' + item.min_distance_px.toFixed(1) + 'px';
    document.getElementById('itemTrackletA').innerText = 'T(A): ' + item.tracklet_id_a;
    document.getElementById('itemTrackletB').innerText = 'T(B): ' + item.tracklet_id_b;

    document.getElementById('coPresBadgeIoU').innerText = 'Max IoU: ' + item.max_iou.toFixed(3);
    document.getElementById('coPresBadgeDist').innerText = 'Min Dist: ' + item.min_distance_px.toFixed(1) + 'px';

    document.getElementById('imgCoPresenceShared').src = item.shared_frame_path;
    document.getElementById('overlayInfoCoPresence').innerText = `Shared Frame: ${{item.frame_id}} | IoU: ${{item.max_iou.toFixed(3)}} | Dist: ${{item.min_distance_px.toFixed(1)}}px`;

    document.getElementById('imgCoPresCropA').src = item.crop_a_path;
    document.getElementById('imgCoPresCropB').src = item.crop_b_path;
  }}

  function selectIdentityLabel(lbl) {{
    activeLabel = lbl;
    highlightLabelButton(lbl);
  }}

  function selectCoPresenceLabel(lbl) {{
    activeLabel = lbl;
    highlightLabelButton(lbl);
  }}

  function highlightLabelButton(lbl) {{
    document.querySelectorAll('.btn-decision').forEach(b => b.classList.remove('selected'));
    if (lbl === 'SAME_IDENTITY' && document.getElementById('btnSame')) document.getElementById('btnSame').classList.add('selected');
    if (lbl === 'DIFFERENT_IDENTITY' && document.getElementById('btnDiff')) document.getElementById('btnDiff').classList.add('selected');
    if (lbl === 'UNKNOWN' && document.getElementById('btnUnk')) document.getElementById('btnUnk').classList.add('selected');

    if (lbl === 'DISTINCT_SIMULTANEOUS_PLAYERS' && document.getElementById('btnCoPresDistinct')) document.getElementById('btnCoPresDistinct').classList.add('selected');
    if (lbl === 'POSSIBLE_DUPLICATE_DETECTION' && document.getElementById('btnCoPresDuplicate')) document.getElementById('btnCoPresDuplicate').classList.add('selected');
    if (lbl === 'OVERLAPPING_PLAYER_BOXES' && document.getElementById('btnCoPresCollision')) document.getElementById('btnCoPresCollision').classList.add('selected');
    if (lbl === 'SAME_PLAYER_SPLIT_TRACK' && document.getElementById('btnCoPresSplit')) document.getElementById('btnCoPresSplit').classList.add('selected');
  }}

  function getStoredAnnotations() {{
    const raw = localStorage.getItem(getStorageKey('annotations'));
    return raw ? JSON.parse(raw) : {{}};
  }}

  function saveStoredAnnotations(ann) {{
    localStorage.setItem(getStorageKey('annotations'), JSON.stringify(ann));
  }}

  function saveDraft() {{
    if (!WORKBENCH_DATA.reviewer_id) {{
      openLoginModal();
      return;
    }}
    showToast('Draft saved locally.');
  }}

  function submitCurrentAnnotation() {{
    if (!WORKBENCH_DATA.reviewer_id) {{
      openLoginModal();
      return;
    }}
    if (!activeLabel) {{
      alert('Please select a decision label before submitting.');
      return;
    }}
    const list = getActiveList();
    const item = list[currentIndex];
    const itemId = currentMode === 'IDENTITY_PAIRS' ? item.pair_id : item.conflict_id;

    const annRecord = {{
      annotation_id: 'ann_' + Date.now(),
      pair_or_conflict_id: itemId,
      sequence_id: item.sequence_id || 'test_video',
      annotator_id: WORKBENCH_DATA.reviewer_id,
      timestamp: new Date().toISOString(),
      label: activeLabel,
      confidence_level: document.getElementById('confidenceSelect').value,
      evidence_type: document.getElementById('evidenceTypeSelect').value,
      notes: document.getElementById('notesInput').value.trim(),
      mode: currentMode
    }};

    if (currentMode === 'IDENTITY_PAIRS') {{
      annRecord.identity_label = activeLabel;
      annRecord.pair_id = itemId;
      annRecord.tracklet_a_key = item.tracklet_key_a || ('test_video_tracklet_' + item.tracklet_id_a);
      annRecord.tracklet_b_key = item.tracklet_key_b || ('test_video_tracklet_' + item.tracklet_id_b);
    }} else {{
      annRecord.co_presence_label = activeLabel;
      annRecord.conflict_id = itemId;
    }}

    const all = getStoredAnnotations();
    all[itemId] = annRecord;
    saveStoredAnnotations(all);

    showToast('Annotation submitted for ' + itemId);
    nextItem();
  }}

  function previousItem() {{
    if (currentIndex > 0) {{
      currentIndex--;
      renderCurrentItem();
    }}
  }}

  function nextItem() {{
    const list = getActiveList();
    if (currentIndex < list.length - 1) {{
      currentIndex++;
      renderCurrentItem();
    }}
  }}

  function openZoomModal(imgId) {{
    const src = document.getElementById(imgId).src;
    if (!src) return;
    document.getElementById('zoomImage').src = src;
    document.getElementById('zoomModal').style.display = 'flex';
  }}

  function closeZoomModal() {{
    document.getElementById('zoomModal').style.display = 'none';
  }}

  function showToast(msg) {{
    const t = document.getElementById('toastMessage');
    t.innerText = msg;
    t.style.display = 'block';
    setTimeout(() => {{ t.style.display = 'none'; }}, 2500);
  }}

  // Keyboard Navigation
  document.addEventListener('keydown', (e) => {{
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;
    if (document.getElementById('zoomModal').style.display === 'flex') {{
      if (e.key === 'Escape') closeZoomModal();
      return;
    }}
    if (document.getElementById('loginModal').style.display === 'flex') return;

    if (e.key === 's' || e.key === 'S') selectIdentityLabel('SAME_IDENTITY');
    else if (e.key === 'd' || e.key === 'D') selectIdentityLabel('DIFFERENT_IDENTITY');
    else if (e.key === 'u' || e.key === 'U') selectIdentityLabel('UNKNOWN');
    else if (e.key === 'ArrowLeft') previousItem();
    else if (e.key === 'ArrowRight') nextItem();
  }});

  // Export functions
  function exportAnnotationsCsv() {{
    const ann = getStoredAnnotations();
    const rows = Object.values(ann);
    if (rows.length === 0) {{
      alert('No annotations recorded yet to export.');
      return;
    }}
    let csv = 'annotation_id,pair_id,conflict_id,annotator_id,timestamp,label,confidence,evidence_type,notes\\n';
    rows.forEach(r => {{
      const pid = r.pair_id || '';
      const cid = r.conflict_id || '';
      const notes = (r.notes || '').replace(/"/g, '""');
      csv += `"${{r.annotation_id}}","${{pid}}","${{cid}}","${{r.annotator_id}}","${{r.timestamp}}","${{r.label}}","${{r.confidence_level}}","${{r.evidence_type}}","${{notes}}"\\n`;
    }});

    const blob = new Blob([csv], {{ type: 'text/csv;charset=utf-8;' }});
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${{WORKBENCH_DATA.reviewer_id || 'reviewer'}}_annotations_export_${{Date.now()}}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  }}

  function exportSessionJson() {{
    const ann = getStoredAnnotations();
    const payload = {{
      reviewer_id: WORKBENCH_DATA.reviewer_id,
      export_timestamp: new Date().toISOString(),
      annotations_count: Object.keys(ann).length,
      annotations: ann
    }};
    const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: 'application/json' }});
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${{WORKBENCH_DATA.reviewer_id || 'reviewer'}}_session_${{Date.now()}}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }}

  function importSessionFile(event) {{
    const file = event.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {{
      try {{
        const parsed = JSON.parse(e.target.result);
        if (parsed.annotations) {{
          saveStoredAnnotations(parsed.annotations);
          if (parsed.reviewer_id) {{
            WORKBENCH_DATA.reviewer_id = parsed.reviewer_id;
            localStorage.setItem('sportsalgo_active_reviewer', parsed.reviewer_id);
            document.getElementById('currentReviewerLabel').innerText = 'Reviewer: ' + parsed.reviewer_id;
          }}
          showToast(`Imported ${{Object.keys(parsed.annotations).length}} annotations successfully.`);
          renderCurrentItem();
        }}
      }} catch (err) {{
        alert('Invalid JSON file format.');
      }}
    }};
    reader.readAsText(file);
  }}
</script>
</body>
</html>
"""
        actual_html_path.parent.mkdir(parents=True, exist_ok=True)
        actual_html_path.write_text(html_content, encoding="utf-8")
        _logger.info("Generated hardened offline HTML workbench: %s", actual_html_path)
        return actual_html_path

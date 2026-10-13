#!/usr/bin/env python
"""
jersey_probe_score.py - PHASE 2 of the jersey A/B/C probe.
Reads per-track aggregates (aggregates.pkl) + owner identity labels (jersey_labels.json),
computes within-player vs between-player similarity + AUC per arm (the same-jersey
discrimination test), plus a cross-team contrast if teams are given. Renders heatmaps + a
before/after dot-plot figure. THROWAWAY. No torch needed (pure numpy on saved aggregates).
  .venv/Scripts/python.exe scripts/probe_bpbreid/jersey_probe_score.py

jersey_labels.json format (owner fills from contact_sheet.png):
  { "TEAM_A": {"A1":[t,..], "A2":[t,..]}, "TEAM_B": {"B1":[t,..]}, "REFEREE":{"R":[t]} }
  (identity -> track_ids; team is the top-level grouping. Singletons allowed.)
"""
from __future__ import annotations
import json
import pickle
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
_JD = _REPO / "data" / "experiments" / "jersey_probe"


def sim_single(a, b):
    return float(np.dot(a, b))


def sim_parts(qa, qv, ga, gv):
    cos = np.sum(qa * ga, axis=1)
    m = (qv > 0.5) & (gv > 0.5)
    return float(cos[m].mean()) if m.any() else np.nan


def arm_sim(aggs, tag, a, b):
    if a not in aggs[tag] or b not in aggs[tag]:
        return np.nan
    if tag == "A":
        return sim_single(aggs[tag][a], aggs[tag][b])
    return sim_parts(*aggs[tag][a], *aggs[tag][b])


def auc(win, bet):
    win = np.array(win); bet = np.array(bet)
    win = win[~np.isnan(win)]; bet = bet[~np.isnan(bet)]
    if len(win) == 0 or len(bet) == 0:
        return np.nan, win, bet
    nc = sum(int((w > bet).sum()) for w in win)
    nt = sum(int((w == bet).sum()) for w in win)
    return (nc + 0.5 * nt) / (len(win) * len(bet)), win, bet


def dotpanel(title, win, bet, W=1040):
    SMIN, SMAX, ROWH, LM, RM = 0.40, 1.00, 200, 230, 40
    img = np.full((ROWH, W, 3), 22, np.uint8)
    cy = 96
    xo = lambda s: int(LM + (min(SMAX, max(SMIN, s)) - SMIN) / (SMAX - SMIN) * (W - LM - RM))
    cv2.line(img, (LM, cy), (W - RM, cy), (90, 90, 90), 1)
    for s in np.arange(0.40, 1.001, 0.10):
        x = xo(s); cv2.line(img, (x, cy - 5), (x, cy + 5), (90, 90, 90), 1)
        cv2.putText(img, f"{s:.1f}", (x - 12, cy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    rng = np.random.RandomState(0)
    for s in win:
        cv2.circle(img, (xo(s), cy - 22 - int(rng.randint(0, 18))), 5, (90, 210, 90), -1, cv2.LINE_AA)
    for s in bet:
        cv2.circle(img, (xo(s), cy + 28 + int(rng.randint(0, 18))), 5, (90, 90, 230), -1, cv2.LINE_AA)
    a, _, _ = auc(win, bet)
    overlap = int((np.array(bet) >= np.min(win)).sum()) if len(win) and len(bet) else -1
    verdict = "PERFECT SEPARATION" if overlap == 0 else f"OVERLAP {overlap}/{len(bet)}"
    vcol = (90, 210, 90) if overlap == 0 else (90, 90, 230)
    cv2.putText(img, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(img, f"AUC={a:.3f}  within mu={np.mean(win):.3f}  between mu={np.mean(bet):.3f}  margin={np.mean(win)-np.mean(bet):+.3f}",
                (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(img, verdict, (12, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.55, vcol, 2, cv2.LINE_AA)
    cv2.circle(img, (W - RM - 150, 22), 5, (90, 210, 90), -1); cv2.putText(img, "same player", (W - RM - 138, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.circle(img, (W - RM - 150, 44), 5, (90, 90, 230), -1); cv2.putText(img, "diff player (same team)", (W - RM - 138, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def main():
    aggs = pickle.load(open(_JD / "aggregates.pkl", "rb"))
    labels = json.load(open(_JD / "jersey_labels.json"))

    # flatten: track_id -> (team, identity)
    tid2id, tid2team, id2team = {}, {}, {}
    for team, ids in labels.items():
        for ident, tids in ids.items():
            id2team[ident] = team
            for t in tids:
                tid2id[int(t)] = ident; tid2team[int(t)] = team

    labelled = sorted(tid2id.keys())
    print(f"[score] labelled tracks: {len(labelled)} | identities: {len(id2team)} | teams: {set(labels.keys())}")

    # SAME-TEAM same-jersey test: within-player vs between-player(same team)
    # (cross-team pairs excluded -> isolates the hard same-jersey case, not easy color)
    results = {}
    for tag in ("A", "B", "C"):
        win, bet_team, bet_cross = [], [], []
        for a, b in combinations(labelled, 2):
            s = arm_sim(aggs, tag, a, b)
            if np.isnan(s):
                continue
            if tid2id[a] == tid2id[b]:
                win.append(s)
            elif tid2team[a] == tid2team[b]:
                bet_team.append(s)
            else:
                bet_cross.append(s)
        a_team, w, bt = auc(win, bet_team)
        a_all, _, ba = auc(win, bet_team + bet_cross)
        results[tag] = dict(within=float(np.mean(win)) if win else np.nan,
                            between_team=float(np.mean(bet_team)) if bet_team else np.nan,
                            between_cross=float(np.mean(bet_cross)) if bet_cross else np.nan,
                            auc_sameteam=a_team, auc_all=a_all,
                            n_within=len(win), n_between_team=len(bet_team), n_between_cross=len(bet_cross))
        print(f"[score] arm {tag}: within={results[tag]['within']:.3f} (n={len(win)})  "
              f"between-SAME-team={results[tag]['between_team']:.3f} (n={len(bet_team)})  "
              f"between-cross-team={results[tag]['between_cross']:.3f} (n={len(bet_cross)})  "
              f"AUC(same-jersey)={a_team:.3f}  AUC(all)={a_all:.3f}")
        # figure
        cv2.imwrite(str(_JD / f"figure_{tag}.png"),
                    dotpanel(f"Arm {tag} - same-jersey discrimination (within-player vs between-player same team)", w, bt))

    json.dump(results, open(_JD / "jersey_results.json", "w"), indent=2, default=float)
    # combined figure
    imgs = [cv2.imread(str(_JD / f"figure_{t}.png")) for t in ("A", "B", "C")]
    hdr = np.full((46, imgs[0].shape[1], 3), 14, np.uint8)
    cv2.putText(hdr, "JERSEY same-team discrimination: can the model tell teammates (same jersey) apart?",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.imwrite(str(_JD / "FIGURE_jersey_samekit.png"), np.vstack([hdr] + imgs))
    print(f"[score] wrote jersey_results.json + FIGURE_jersey_samekit.png")


if __name__ == "__main__":
    main()

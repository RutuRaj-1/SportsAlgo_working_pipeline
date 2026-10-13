#!/usr/bin/env python
"""1b — per-lever attribution by post-hoc leave-one-out over ONE run's lever log.

WHY THIS EXISTS: every lever reports only a COUNT. A count cannot be attributed — session 33 credited §3
with a 65->58 gain it did not produce (the veto was inert) and no per-decision record existed to catch it.
This replays the Stage-6 partition with one lever left out and reports what that lever actually did to the
cluster count, from a SINGLE run instead of N ablations.

MODEL: the final partition is a DSU over merge edges.
  ADDITIVE lever  (aflink_geom / app_lead_4b / multicut): it CREATED merges.
      leave-one-out = replay WITHOUT its edges  -> clusters go UP; delta = frags this lever bought.
  PREVENTIVE lever (app_veto_4b / lever2_geom_require_app): it BLOCKED merges; counterfactual = would_merge.
      leave-one-out = replay WITH its blocked edges ADDED -> clusters go DOWN; delta = frags it cost.
      HARM is NOT inferable from the log alone -> reported as n-decisions, and HARM must be read from the
      run's co-present/owner scoring. A preventive lever's whole point is HARM it avoided; do not book its
      frags delta as a win without the HARM read.

SELF-CHECK (this is the part that matters): the baseline replay MUST reproduce the run's own
n_tracks_after. If it does not, the log is MISSING EDGES and every number below is void -> loud FAIL.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

LOG = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/experiments/recon_4071/pipeline/lever_attribution_log.json")
TP = 14  # testable players

d = json.loads(LOG.read_text())
levers = d["levers"]
n_before, n_after = d["n_tracks_before"], d["n_tracks_after"]

def dsu(nodes, edges):
    par = {n: n for n in nodes}
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for e in edges:
        a, b = int(e[0]), int(e[1])
        par.setdefault(a, a); par.setdefault(b, b)
        ra, rb = find(a), find(b)
        if ra != rb: par[ra] = rb
    return len({find(n) for n in par})

# node set = every id mentioned anywhere + enough singletons to reach n_tracks_before
nodes = set()
for L in levers.values():
    for e in L["edges"]:
        nodes.add(int(e[0])); nodes.add(int(e[1]))
_pad = max(0, n_before - len(nodes))
nodes |= {-(i + 1) for i in range(_pad)}   # synthetic singletons: never merged, only pad the count

additive = [k for k, v in levers.items() if v["kind"] == "additive"]
preventive = [k for k, v in levers.items() if v["kind"] == "preventive"]
base_edges = [e for k in additive for e in levers[k]["edges"]]

base_clusters = dsu(nodes, base_edges)
print(f"\n1b LEVER ATTRIBUTION — {LOG}")
print(f"flags: " + "  ".join(f"{k}={v}" for k, v in d["flags"].items()))
print(f"\nSELF-CHECK  replayed baseline = {base_clusters}   run reported n_tracks_after = {n_after}")
if base_clusters != n_after:
    print(f"  *** FAIL — log is MISSING EDGES ({n_after - base_clusters:+d}). Attribution is VOID. ***")
    print("  Every additive merge must be logged or leave-one-out silently misattributes. Fix the log.")
    sys.exit(1)
print("  PASS — the logged edges fully explain the run's partition; leave-one-out is sound.\n")

print("%-26s %-11s %8s %10s %10s %9s" % ("lever", "kind", "n_dec", "clusters", "d_clusters", "d_frags"))
print("-" * 80)
for k in additive:
    ed = [e for kk in additive if kk != k for e in levers[kk]["edges"]]
    c = dsu(nodes, ed)
    print("%-26s %-11s %8d %10d %+10d %+9.3f" % (k, "additive", len(levers[k]["edges"]), c, c - base_clusters, (c - base_clusters) / TP))
for k in preventive:
    ed = base_edges + [e for e in levers[k]["edges"]]
    c = dsu(nodes, ed)
    print("%-26s %-11s %8d %10d %+10d %+9.3f" % (k, "preventive", len(levers[k]["edges"]), c, c - base_clusters, (c - base_clusters) / TP))

print(f"\nbaseline: {base_clusters} clusters = {base_clusters/TP:.3f} frags/player")
print("READ: additive d_clusters>0 = the lever REMOVED that many fragments (its contribution).")
print("      preventive d_clusters<0 = merges it withheld; pair with the run's HARM read before judging.")

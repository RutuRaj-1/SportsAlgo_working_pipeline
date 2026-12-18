"""Phase 9B: read-only analytics, tracklet inspector, revision-pinned exports, run diagnostics and video provenance.

Uses the Phase 8C controlled fixture (synthetic tracks, temporary store, a clearly labelled fixture reviewer). Every
decision here is a controlled fixture decision on synthetic data; nothing touches a real match workspace.

Fixture: G001 = trk_0104 -> trk_0218 -> trk_0250, G002 = trk_0300 -> trk_0320, trk_0219 unresolved.
"""
from __future__ import annotations

import json
import re

import pytest

from src.identity import match_analytics as ma
from tests.test_group_review import WS, _tiny_render


@pytest.fixture
def ws(tmp_path, monkeypatch):
    return WS(tmp_path, monkeypatch)


def _export_all(ws, dataset, limit=2, **params):
    pages, offset = [], 0
    while True:
        res = ws.c.get(f"/api/matches/{ws.m}/exports/{dataset}",
                       params={"proposal_run_id": ws.run, "limit": limit, "offset": offset, **params})
        assert res.status_code == 200, res.text
        page = res.json()
        pages.append(page)
        offset += len(page["records"])
        if page["complete"] or not page["records"]:
            return pages


def test_analytics_denominators_crosstab_and_consolidation(ws):
    a = ws.c.get(f"/api/matches/{ws.m}/analytics", params={"proposal_run_id": ws.run}).json()
    c = a["counts"]
    assert c["source_tracklets"]["value"] == 6 and c["evidence_eligible"]["value"] == 6
    assert c["proposal_groups"]["value"] == 2 and c["tracklets_in_proposals"]["value"] == 5
    assert c["machine_unresolved"]["value"] == 1
    assert c["machine_coverage"] == {**c["machine_coverage"], "numerator": 5, "denominator": 6, "status": "OK"}
    assert c["canonical_coverage"]["numerator"] == 0 and c["canonical_coverage"]["value"] == 0.0
    cross = {r["key"]: r["count"] for r in a["distributions"]["resolution"]["rows"]}
    assert sum(cross.values()) == 6 and cross["MACHINE_GROUPED_ONLY"] == 5 and cross["NEITHER"] == 1
    cons = a["consolidation"]
    assert cons["potential_machine_consolidation"]["value"] == (3 - 1) + (2 - 1)        # sum(size - 1)
    assert cons["potential_machine_consolidation"]["status"] == "HYPOTHETICAL"
    assert cons["reviewed_consolidation"]["value"] == 0 and cons["independently_established_player_count"] == "NOT_KNOWN"
    assert a["recognition_accuracy"] == "NOT_MEASURED"
    assert a["distributions"]["reappearance_gaps"]["series"]["independently_evaluated"]["status"] == "NOT_MEASURED"
    # human review changes reviewed consolidation only; machine counts are unchanged
    assert ws.commit("G001").status_code == 201
    b = ws.c.get(f"/api/matches/{ws.m}/analytics", params={"proposal_run_id": ws.run}).json()
    assert b["consolidation"]["reviewed_consolidation"]["value"] == 2
    assert b["consolidation"]["potential_machine_consolidation"]["value"] == 3
    assert b["counts"]["canonically_associated_tracklets"]["value"] == 3
    assert b["counts"]["canonical_coverage"]["numerator"] == 3 and b["counts"]["canonical_coverage"]["denominator"] == 6
    assert b["provenance"]["source_fingerprint"] != a["provenance"]["source_fingerprint"]
    human = b["distributions"]["reappearance_gaps"]["series"]["human_reviewed_identity_gaps"]
    assert human["count"] == 2     # 104 -> 218 and 218 -> 250 are NOT_OBSERVED gaps


def test_gap_buckets_follow_evaluation_strata_and_empty_denominators_are_undefined():
    series = ma._bucket_series([0.0, 0.5, 2.0, 4.999, 15.0, 19.99, 20.0, 30.0, None, -1.0])
    counts = series["counts"]
    assert counts["0_to_2_seconds"] == 1 and counts["2_to_5_seconds"] == 2 and counts["15_to_20_seconds"] == 2
    assert counts["20_to_30_seconds"] == 1 and counts["above_30_seconds"] == 1
    assert series["excluded_non_positive_or_missing"] == 3 and series["count"] == 7
    assert [b["boundary"] for b in ma.gap_buckets()][:2] == ["(0, 2)", "[2, 5)"]
    assert ma._pct(3, 0)["value"] is None and ma._pct(3, 0)["status"] == "UNDEFINED_EMPTY_DENOMINATOR"
    assert ma._pct(None, None)["status"] == "UNAVAILABLE"


def test_phase9b_gets_are_read_only(ws):
    snapshot = ws.files()
    for url in [f"/api/matches/{ws.m}/analytics", f"/api/matches/{ws.m}/exports",
                f"/api/matches/{ws.m}/jobs/{ws.j}/tracklets/219/inspect",
                f"/api/matches/{ws.m}/jobs/{ws.j}/diagnostics", f"/api/matches/{ws.m}/videos"] + \
               [f"/api/matches/{ws.m}/exports/{d}" for d in ma.EXPORT_DATASETS]:
        assert ws.c.get(url).status_code == 200, url
    assert ws.files() == snapshot


def test_inspector_reports_backend_reason_codes_only(ws):
    url = f"/api/matches/{ws.m}/jobs/{ws.j}/tracklets/219/inspect"
    r = ws.c.get(url, params={"proposal_run_id": ws.run}).json()
    codes = [f["code"] for f in r["findings"]]
    assert any(c.startswith("MACHINE_UNRESOLVED:") for c in codes) and "CANONICALLY_UNRESOLVED" in codes
    assert r["local_tracking"]["source_track_id"] == 219 and r["proposal"]["authoritative"] is False
    assert all(rel["score_semantics"].startswith("UNCALIBRATED") for rel in r["proposal"]["relationships"])
    ws.event("cannot_link_tracklets", 300, 320)
    r = ws.c.get(f"/api/matches/{ws.m}/jobs/{ws.j}/tracklets/300/inspect", params={"proposal_run_id": ws.run}).json()
    cl = [f for f in r["findings"] if f["code"] == "CANNOT_LINK"]
    assert cl and cl[0]["detail"]["other_tracklets"] == ["trk_0320"]
    assert r["review_events"][0]["event_type"] == "cannot_link_tracklets"
    assert ws.commit("G001").status_code == 201
    r = ws.c.get(f"/api/matches/{ws.m}/jobs/{ws.j}/tracklets/104/inspect").json()
    member = next(f for f in r["findings"] if f["code"] == "MEMBER_OF_CANONICAL_IDENTITY")
    assert member["detail"]["display_player_number"] == 1 and r["canonical"]["identity"]["roster_binding"] is None
    assert ws.c.get(f"/api/matches/{ws.m}/jobs/{ws.j}/tracklets/999/inspect").status_code == 404


def test_export_pagination_is_complete_pinned_and_detects_revision_change(ws):
    full = ws.c.get(f"/api/matches/{ws.m}/exports/tracklet_mapping",
                    params={"proposal_run_id": ws.run, "limit": 5000}).json()
    assert full["total"] == 6 and full["complete"] and len(full["records"]) == 6
    pages = _export_all(ws, "tracklet_mapping", limit=4)
    assert len(pages) == 2 and sum(len(p["records"]) for p in pages) == 6
    assert [r["tracklet_id"] for p in pages for r in p["records"]] == [r["tracklet_id"] for r in full["records"]]
    assert len({p["provenance"]["source_fingerprint"] for p in pages}) == 1
    first = pages[0]["provenance"]["source_fingerprint"]
    assert ws.commit("G001").status_code == 201
    after = ws.c.get(f"/api/matches/{ws.m}/exports/tracklet_mapping",
                     params={"proposal_run_id": ws.run, "limit": 4, "offset": 4}).json()
    assert after["provenance"]["source_fingerprint"] != first           # a client must abort the export here
    reg = ws.c.get(f"/api/matches/{ws.m}/exports/canonical_identities").json()
    assert reg["total"] == 1 and reg["records"][0]["display_label"] == "P1"
    assert reg["records"][0]["member_tracklet_ids"] == "trk_0104;trk_0218;trk_0250"
    assert reg["records"][0]["roster_verified"] is False and reg["records"][0]["state"] == "PROVISIONAL"
    iv = ws.c.get(f"/api/matches/{ws.m}/exports/appearance_intervals").json()
    assert iv["total"] >= 3 and all(r["observation_kind"] == "GENUINE" for r in iv["records"])
    sel = ws.c.get(f"/api/matches/{ws.m}/exports/appearance_intervals",
                   params={"start_seconds": 30, "end_seconds": 45}).json()
    assert sel["scope"]["record_selection"] == "SELECTED_TIME_INTERVAL"
    assert all(r["end_seconds"] >= 30 and r["start_seconds"] <= 45 for r in sel["records"])


def test_exports_carry_provenance_and_no_paths_embeddings_or_other_matches(ws):
    for dataset in ma.EXPORT_DATASETS:
        body = ws.c.get(f"/api/matches/{ws.m}/exports/{dataset}", params={"proposal_run_id": ws.run}).json()
        p = body["provenance"]
        for key in ("source_fingerprint", "source_video_sha256", "canonical_revision", "proposal_run_id",
                    "media_clock", "recognition_evaluation"):
            assert key in p, (dataset, key)
        assert body["export_schema_version"] == "1.0.0" and p["recognition_evaluation"] == "NOT_MEASURED"
        text = json.dumps(body)
        assert "embedding" not in text.lower() and str(ws.st.root) not in text
        assert not re.search(r"[A-Za-z]:\\\\", text) and "sportsalgo_local" not in text.lower()
        assert set(re.findall(r"match_[0-9a-f]{8}", text)) <= {ws.m}
    assert ma._clean({"a": "C:\\Users\\x\\y.mp4", "b": ["/home/u/x"], "c": "trk_0104"}) == \
        {"a": "[withheld: filesystem path]", "b": ["[withheld: filesystem path]"], "c": "trk_0104"}
    assert ws.c.get(f"/api/matches/{ws.m}/exports/nope").status_code in (400, 422)
    assert ws.c.get(f"/api/matches/{ws.m}/exports/tracklet_mapping", params={"limit": 0}).status_code == 422


def test_video_rows_expose_render_provenance_and_job_media_clock(ws, monkeypatch):
    _tiny_render(ws, monkeypatch)
    from src.identity import video_outputs as vo

    vo.render_video(ws.st, ws.m, ws.j, vo.RenderRequest(mode="RAW", include_audio=False))
    job = ws.c.get(f"/api/matches/{ws.m}/videos").json()["jobs"][0]
    row = job["videos"][0]
    assert row["job_id"] == ws.j and row["match_id"] == ws.m and row["source_video_sha256"]
    assert row["media_timing"]["timing"] in ("SOURCE_FRAME_RATE_PRESERVED", "NOMINAL_FPS_RETIMED")
    assert "fps" in row["output"] and "total_seconds" in row["render_metrics"]
    assert job["media_clock"]["status"] and isinstance(job["media_clock"]["verified"], bool)
    assert job["source_video_sha256"] == row["source_video_sha256"]
    # pre-existing fields are untouched
    for key in ("render_id", "mode", "download_url", "freshness", "is_current", "output_role", "integrity_status"):
        assert key in row


def test_run_diagnostics_marks_unrecorded_measurements_not_measured(ws):
    d = ws.c.get(f"/api/matches/{ws.m}/jobs/{ws.j}/diagnostics").json()
    assert d["benchmark_schema_version"] == "1.0.0"
    assert d["resources"]["peak_cpu_ram_mb"] == "NOT_MEASURED"
    assert d["frontend_responsiveness"] == "NOT_MEASURED" and d["recognition_accuracy"] == "NOT_MEASURED"
    assert d["tracking"]["stage9_tracklets"] == 6 and d["proposals"]["proposal_groups"] == 2
    assert d["historical_retrieval"] == "NOT_APPLICABLE_PROFILE"

"""Offline smoke test: builds a tiny fake dataset with the real table schemas and runs the pipeline
with a mock LLM (no network, no API key).   py code/tests/smoke_test.py"""
from __future__ import annotations

import csv
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from agent import run_case  # noqa: E402
from db import Dataset, parse_request  # noqa: E402
from validator import validate_row  # noqa: E402

SCHEMAS = {
    "ab_tests": "CREATE TABLE ab_tests(comparison_id TEXT,arm_id TEXT,delivery_id TEXT,assignment_method TEXT,changed_element TEXT,held_fixed TEXT,reported_on TEXT)",
    "ad_limits": "CREATE TABLE ad_limits(limit_id TEXT PRIMARY KEY,scope_id TEXT,ad_id TEXT,max_spend_usd REAL,remaining_capacity INTEGER,effective_on TEXT,reported_on TEXT,reason TEXT)",
    "ads": "CREATE TABLE ads(ad_id TEXT PRIMARY KEY,campaign_id TEXT,ad_copy TEXT,cta TEXT,media_path TEXT,ad_source TEXT,brand TEXT)",
    "case_scopes": "CREATE TABLE case_scopes(scope_id TEXT PRIMARY KEY,case_id TEXT,country TEXT,region TEXT,audience TEXT,platform TEXT,channel TEXT,device TEXT,os TEXT,language TEXT,age_band TEXT,eligible INTEGER,max_spend_usd REAL)",
    "delivery_report": "CREATE TABLE delivery_report(delivery_id TEXT PRIMARY KEY,scope_id TEXT,delivery_date TEXT,impressions INTEGER,clicks INTEGER,interactions INTEGER,video_starts INTEGER,spend_usd REAL,ad_id TEXT)",
    "outcome_reports": "CREATE TABLE outcome_reports(report_id TEXT PRIMARY KEY,delivery_id TEXT,event TEXT,stage TEXT,count INTEGER,reported_on TEXT,settles_on TEXT,measurement_definition TEXT)",
    "secondary_reports": "CREATE TABLE secondary_reports(report_id TEXT PRIMARY KEY,delivery_id TEXT,metric TEXT,numerator INTEGER,denominator INTEGER,window_days INTEGER,reported_on TEXT,settles_on TEXT)",
    "video_segment_metrics": "CREATE TABLE video_segment_metrics(segment_report_id TEXT PRIMARY KEY,delivery_id TEXT,segment_start_ms INTEGER,segment_end_ms INTEGER,playbacks_at_start INTEGER,playbacks_at_end INTEGER,cta_clicks INTEGER,reported_on TEXT)",
}
FILES = {"ab_tests": "ab_tests", "ad_limits": "ad_limits", "ads": "ads", "case_scopes": "case_scopes",
         "delivery_report": "delivery_report", "outcome_reports": "outcome_reports",
         "secondary_reports": "secondary_reports", "video_segment_metrics": "video_segment_metrics"}
EV = "first_fulfilled_attributed_app_order"
SEC = "seven_day_uninstall_rate"


def make_dataset(root: Path) -> None:
    (root / "campaign_briefs").mkdir(parents=True)
    (root / "campaign_briefs" / "starbucks.md").write_text("# Starbucks\n- **Campaign ID** `campaign_03`\n", encoding="utf-8")
    data = {
        "case_scopes": [
            ("scope_110", "case_01", "US", "Boston", "new iPhone customers", "Facebook", "facebook_feed", "mobile", "iOS", "en-US", "18+", 1, 200.0),
            ("scope_29", "case_01", "US", "Seattle", "new iPhone customers", "Facebook", "facebook_feed", "mobile", "iOS", "en-US", "18+", 1, 110.0),
            ("scope_77", "case_01", "US", "Austin", "new Android customers", "Facebook", "facebook_feed", "mobile", "Android", "en-US", "18+", 0, None)],
        "ads": [("ad_12", "campaign_03", "Text ad", "Order now", "media/s/a.jpg", "campaign", "Starbucks"),
                ("ad_13", "campaign_03", "Video ad", "Order now", "media/s/b.mp4", "campaign", "Starbucks"),
                ("ad_90", "campaign_03", "Peer ad", "Shop", "media/s/c.jpg", "peer", "Dunkin")],
        "delivery_report": [
            ("delivery_01", "scope_110", "2026-05-26", 6400, 168, 245, 1040, 72.0, "ad_13"),
            ("delivery_02", "scope_110", "2026-05-26", 6400, 132, 164, None, 72.0, "ad_12"),
            ("delivery_03", "scope_29", "2026-05-30", 7000, 200, 260, 1100, 90.0, "ad_13"),
            ("delivery_04", "scope_29", "2026-05-31", 7430, 151, 190, None, 90.0, "ad_12"),
            ("delivery_05", "scope_77", "2026-05-31", 5000, 100, 120, None, 40.0, "ad_12")],
        "outcome_reports": [
            ("outcome-report_01", "delivery_01", "attributed_new_install", "funnel", 25, "2026-05-29", None, None),
            ("outcome-report_02", "delivery_01", EV, "outcome", 12, "2026-05-29", None, None),
            ("outcome-report_03", "delivery_02", EV, "outcome", 8, "2026-05-29", None, None),
            ("outcome-report_04", "delivery_03", EV, "outcome", 15, "2026-06-02", None, None),
            ("outcome-report_05", "delivery_04", EV, "outcome", 9, "2026-06-02", None, None),
            ("outcome-report_06", "delivery_05", EV, "outcome", 10, "2026-06-02", None, None)],
        "secondary_reports": [
            ("secondary-report_01", "delivery_01", SEC, 3, 25, 7, "2026-06-03", None),
            ("secondary-report_02", "delivery_02", SEC, 1, 25, 7, "2026-06-03", None),
            ("secondary-report_03", "delivery_03", SEC, 1, 30, 7, "2026-06-04", None),
            ("secondary-report_04", "delivery_04", SEC, None, None, 7, "2026-06-08", None),  # arrives after as_of
            ("secondary-report_05", "delivery_05", SEC, 0, 20, 7, "2026-06-03", None)],
        "ad_limits": [("ad-limit_01", "scope_110", "ad_12", 55.0, 12, "2026-06-05", "2026-06-05", "Cleared up to $55.")],
        "ab_tests": [("ab-test_01", "arm_01", "delivery_01", "random", "video attached", "copy, CTA, audience", "2026-06-03"),
                     ("ab-test_01", "arm_02", "delivery_02", "random", "text only", "copy, CTA, audience", "2026-06-03")],
        "video_segment_metrics": [("video-segment_01", "delivery_01", 0, 3000, 1180, 690, 14, "2026-05-28"),
                                  ("video-segment_02", "delivery_01", 3000, 4000, 690, 580, 36, "2026-05-28")],
    }
    for name, rows in data.items():
        conn = sqlite3.connect(root / f"{FILES[name]}.sqlite")
        conn.execute(SCHEMAS[name])
        if rows:
            conn.executemany(f"INSERT INTO {name} VALUES ({','.join('?' * len(rows[0]))})", rows)
        conn.commit()
        conn.close()


def request(**over):
    base = {"case_id": "case_01", "campaign_id": "campaign_03", "question": "Divide the $180.", "as_of": "2026-06-05",
            "decision_deadline": "2026-06-07", "budget_usd": "180.0", "objective": "cost_per_outcome",
            "success_event": EV, "outcome_value_usd": "", "incentive_cost_usd": "", "secondary_metric": SEC,
            "secondary_operator": "<=", "secondary_limit_pct": "10.0"}
    base.update({k: str(v) for k, v in over.items()})
    return parse_request(base)


class MockLLM:
    """Stands in for Gemini: first plan over-allocates (to exercise repair), then behaves."""

    def __init__(self):
        self.calls = []

    def run_tool_loop(self, system, user_text, tools, executor, case_id, role="investigate"):
        res, _ = executor("inspect_creative", {"ad_id": "ad_13"})
        res2, _ = executor("get_delivery_detail", {"delivery_id": "delivery_04"})
        self.calls.append(("tool", res.get("note"), "error" in res2))
        return {"text": "notes", "calls": [{"name": "inspect_creative", "args": {}, "result": res, "media": []}]}

    def generate_json(self, system, user_text, schema, case_id, role="plan"):
        self.calls.append(("json", role))
        amt = 999 if role == "plan" else 70
        return {"allocations": [{"ad_variant_id": "ad_13", "scope_id": "scope_29", "allocation_usd": 110},
                                {"ad_variant_id": "ad_12", "scope_id": "scope_110", "allocation_usd": amt},
                                {"ad_variant_id": "ad_13", "scope_id": "scope_110", "allocation_usd": 20}],
                "creative_recommendations": [{"ad_variant_id": "ad_13", "element": "video opening", "reference": "00:03\u201300:04",
                                              "proposed_change": "Open with the phone shot.", "reason": "36 CTA clicks.",
                                              "source_id": "video-segment_02"}],
                "comparisons": [
                    {"status": "analyzed", "comparison_id": "ab-test_01", "arms": ["arm_01", "arm_02"], "varied": ["video vs text"],
                     "held_fixed": ["copy"], "finding": "Video cheaper but 12% uninstalls."},
                    {"status": "proposed", "comparison_id": None, "arms": ["current", "phone first"], "varied": ["opening"],
                     "held_fixed": ["copy"], "decision_rule": "Switch if cheaper and uninstalls <= 10%.",
                     "cost_components_usd": [10, 10, 5]}],
                "extra_evidence_refs": [{"source_id": "delivery_04", "detail": "Seattle text delivery."},
                                        {"source_id": "outcome-report_99", "detail": "should be dropped"}],
                "rationale": "Use Boston text and Seattle video.\nSecond line."}


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "dataset"
        root.mkdir()
        make_dataset(root)
        ds = Dataset(root)
        req = request()
        case = ds.build_case(req)
        g = {(x["ad_variant_id"], x["scope_id"]): x for x in case.groups}
        assert g[("ad_13", "scope_110")]["secondary"]["value"] == 12.0 and not g[("ad_13", "scope_110")]["fundable"]
        assert g[("ad_12", "scope_29")]["secondary"]["status"] == "pending"      # report arrives after as_of
        assert g[("ad_12", "scope_29")]["secondary"]["value"] is None
        assert g[("ad_12", "scope_29")]["secondary_expected_on"] == ["2026-06-08"]
        assert not g[("ad_12", "scope_77")]["fundable"]                          # ineligible scope
        assert not g[("ad_90", "scope_110")]["fundable"] if ("ad_90", "scope_110") in g else True
        assert case.baseline_plan() == [{"ad_variant_id": "ad_13", "scope_id": "scope_29", "allocation_usd": 110.0},
                                        {"ad_variant_id": "ad_12", "scope_id": "scope_110", "allocation_usd": 55.0}], case.baseline_plan()
        print("db/metrics/baseline: ok")

        r = run_case(req, ds, None, None)["row"]
        assert validate_row(r, 180.0, case.visible_ids) == [], validate_row(r, 180.0, case.visible_ids)
        assert r["unallocated_budget_usd"] == 15, r["unallocated_budget_usd"]
        print("offline row: ok (unallocated 15)")

        llm = MockLLM()
        out = run_case(req, ds, llm, Path(tmp) / "traces")
        row, trace = out["row"], out["trace"]
        assert "error" not in trace, trace.get("traceback")
        assert "violations_first_pass" in trace and ("json", "repair") in llm.calls
        problems = validate_row(row, 180.0, case.visible_ids)
        assert problems == [], problems
        allocs = json.loads(row["allocations_json"])
        assert sum(a["allocation_usd"] for a in allocs) + row["unallocated_budget_usd"] == 180, row
        assert not any(a["ad_variant_id"] == "ad_13" and a["scope"]["scope_id"] == "scope_110" for a in allocs)  # failed limit
        comp = json.loads(row["comparisons_json"])
        prop = [c for c in comp if c["status"] == "proposed"][0]
        assert prop["estimated_cost_usd"] == 25 and prop["fits_budget"] is False if row["unallocated_budget_usd"] < 25 else prop["fits_budget"]
        assert "outcome-report_99" not in row["evidence_refs_json"] and "\n" not in row["rationale"]
        ids = [e["source_id"] for e in json.loads(row["evidence_refs_json"])]
        assert "secondary-report_04" in ids and "video-segment_02" in ids and "ab-test_01" in ids
        print("mock-LLM row: ok  | allocations:", row["allocations_json"], "| unallocated:", row["unallocated_budget_usd"])

        # budget-zero case => hold, still reconciles
        r0 = run_case(request(case_id="case_01", budget_usd="0"), ds, None, None)["row"]
        assert r0["allocations_json"] == "[]" and r0["unallocated_budget_usd"] == 0
        # as_of before any report => everything pending/unavailable => hold full budget
        r1 = run_case(request(as_of="2026-05-27"), ds, None, None)["row"]
        assert r1["allocations_json"] == "[]" and r1["unallocated_budget_usd"] == 180
        # net_value objective
        c2 = ds.build_case(request(objective="net_value", outcome_value_usd="26"))
        v = {(x["ad_variant_id"], x["scope_id"]): x["primary"]["value"] for x in c2.groups}
        assert v[("ad_13", "scope_29")] == 15 * 26 - 90, v
        # CSV writer
        from main import write_csv
        p = Path(tmp) / "o.csv"
        write_csv([row], p)
        raw = p.read_bytes()
        assert b"\r\n" not in raw and raw.startswith(b"case_id,allocations_json,unallocated_budget_usd")
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        assert rows[0]["allocations_json"] == row["allocations_json"]
        print("edge cases + CSV: ok\nALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()

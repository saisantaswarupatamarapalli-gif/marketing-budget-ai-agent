"""Audit output.csv and the per-case traces against the challenge rules; write evaluation/evaluation.md.

  py code/evaluator.py                      audit output.csv (full run) against marketing_requests.csv
  py code/evaluator.py --sample             audit output_sample.csv against the sample requests
  py code/evaluator.py --judge              also ask an LLM judge to review claims (logged as role "judge")
  py code/evaluator.py --allow-offline      accept traces from --offline runs (development only)

Deterministic checks recompute every number from the databases. Metric values are also re-derived by a second,
independent SQL implementation (check M2) so a bug in db.py cannot silently pass.
Verdicts: FAIL (a rule is broken), WARN (suspicious or unverifiable), PASS.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from db import Dataset, d10, parse_request  # noqa: E402
from validator import EPS, JSON_COLUMNS, validate_plan, validate_row  # noqa: E402

LEVELS = {"ok": 0, "note": 1, "warn": 2, "fail": 3}
CHECKS = {
    "G1": "file format", "S1": "row schema and JSON", "B1": "budget reconciliation", "E1": "trace and evidence retrieval",
    "E2": "placements belong to the case", "E3": "cutoff respected in citations", "E4": "funded placements cite their reports",
    "M1": "metrics match recomputation", "M2": "metrics match independent SQL", "D1": "funding rules (eligibility, limit, confirmed)",
    "D2": "caps", "D3": "plan vs rule baseline", "C1": "completed comparisons", "C2": "proposed tests and costs",
    "R1": "creative claims", "X1": "rationale", "J1": "LLM judge",
}


class Result:
    def __init__(self, case_id: str):
        self.case_id = case_id
        self.level: dict[str, str] = {}
        self.msgs: list[tuple[str, str, str]] = []

    def add(self, check: str, level: str, msg: str = "") -> None:
        if LEVELS[level] >= LEVELS.get(self.level.get(check, "ok"), 0):
            self.level[check] = level
        if msg:
            self.msgs.append((check, level, msg))

    def ok(self, check: str) -> None:
        self.level.setdefault(check, "ok")

    @property
    def verdict(self) -> str:
        worst = max((LEVELS[v] for v in self.level.values()), default=0)
        return {3: "FAIL", 2: "WARN"}.get(worst, "PASS")


# ------------------------------------------------------------------------------ helpers
def _norm(s: str) -> str:
    s = (s or "").lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip()


TS = re.compile(r"(\d{1,2}):(\d{2})\s*[\u2013\u2014-]\s*(\d{1,2}):(\d{2})")


def independent_metrics(ds: Dataset, req: dict, ad_id: str, scope_id: str) -> dict:
    """Second implementation of spend / outcomes / secondary rate straight from raw SQL (no db.py helpers)."""
    as_of = req["as_of"]
    dels = ds.delivery.rows("SELECT delivery_id, spend_usd FROM delivery_report WHERE ad_id=? AND scope_id=? AND delivery_date<=?",
                            [ad_id, scope_id, as_of])
    spend = sum(d["spend_usd"] for d in dels)
    outcomes, num, den, complete_o, complete_s = 0, 0, 0, True, True
    for d in dels:
        r = ds.outcomes.rows("SELECT count, reported_on, settles_on FROM outcome_reports WHERE delivery_id=? AND event=? "
                             "AND stage='outcome' AND reported_on<=? ORDER BY reported_on DESC, report_id DESC LIMIT 1",
                             [d["delivery_id"], req["success_event"], as_of])
        if not r or r[0]["count"] is None or (r[0]["settles_on"] and d10(r[0]["settles_on"]) > as_of):
            complete_o = False
        else:
            outcomes += r[0]["count"]
        s = ds.secondary.rows("SELECT numerator, denominator, settles_on FROM secondary_reports WHERE delivery_id=? AND metric=? "
                              "AND reported_on<=? ORDER BY reported_on DESC, report_id DESC LIMIT 1",
                              [d["delivery_id"], req["secondary_metric"], as_of])
        if not s or s[0]["numerator"] is None or not s[0]["denominator"] or (s[0]["settles_on"] and d10(s[0]["settles_on"]) > as_of):
            complete_s = False
        else:
            num += s[0]["numerator"]
            den += s[0]["denominator"]
    out = {"spend": round(spend, 2), "outcomes": outcomes if complete_o and dels else None,
           "rate": round(100 * num / den, 2) if complete_s and den and dels else None}
    if out["outcomes"] is not None:
        obj = req["objective"]
        if obj == "cost_per_outcome":
            out["primary"] = round(spend / outcomes, 2) if outcomes else None
        elif obj == "net_value" and req["outcome_value_usd"] is not None:
            out["primary"] = round(outcomes * (req["outcome_value_usd"] - (req["incentive_cost_usd"] or 0)) - spend, 2)
        elif obj == "max_confirmed_outcomes":
            out["primary"] = outcomes
    return out


def close(a, b, tol=0.011) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


# ------------------------------------------------------------------------------ per-case audit
def audit_case(req: dict, row: dict | None, ds: Dataset, trace_dir: Path, allow_offline: bool) -> Result:
    res = Result(req["case_id"])
    if row is None:
        res.add("S1", "fail", "no output row for this case_id")
        return res
    case = ds.build_case(req)
    budget = req["budget_usd"]

    # S1 / B1 schema and reconciliation (shared validator, so the writer and the evaluator agree)
    problems = validate_row(row, budget, case.visible_ids)
    for p in problems:
        res.add("B1" if p.startswith(("budget", "unallocated")) else "E3" if p.startswith("evidence_refs") else "S1", "fail", p)
    for c in ("S1", "B1", "E3"):
        res.ok(c)
    try:
        allocs = json.loads(row["allocations_json"])
        metrics = json.loads(row["decision_metrics_json"])
        creative = json.loads(row["creative_recommendations_json"])
        comps = json.loads(row["comparisons_json"])
        refs = json.loads(row["evidence_refs_json"])
    except ValueError:
        res.add("S1", "fail", "JSON cells unreadable; remaining checks skipped")
        return res
    plan = [{"ad_variant_id": a["ad_variant_id"], "scope_id": a["scope"]["scope_id"], "allocation_usd": float(a["allocation_usd"])}
            for a in allocs if isinstance(a.get("scope"), dict)]
    if len(plan) != len(allocs):
        res.add("S1", "fail", "allocation without scope object")
    funded = {(a["ad_variant_id"], a["scope_id"]) for a in plan}

    # E2 / D1 / D2 / B1: funding rules, recomputed from the evidence
    for v in validate_plan(case, plan):
        chk = {"UNKNOWN_PLACEMENT": "E2", "NOT_FUNDABLE": "D1", "CAP_EXCEEDED": "D2", "SCOPE_CAP_EXCEEDED": "D2",
               "OVER_BUDGET": "B1", "DUPLICATE": "S1", "NON_POSITIVE": "S1"}[v.code]
        res.add(chk, "fail", str(v))
    for c in ("E2", "D1", "D2"):
        res.ok(c)

    # D3: divergence from the rule baseline is informational
    base = {(a["ad_variant_id"], a["scope_id"]): a["allocation_usd"] for a in case.baseline_plan()}
    mine = {(a["ad_variant_id"], a["scope_id"]): a["allocation_usd"] for a in plan}
    if base != mine:
        unalloc = float(row["unallocated_budget_usd"])
        base_unalloc = round(budget - sum(base.values()), 2)
        lvl = "warn" if unalloc > base_unalloc + EPS and not comps and not row["rationale"] else "note"
        res.add("D3", lvl, f"differs from rule baseline: plan={sorted(mine.items())} baseline={sorted(base.items())}")
    res.ok("D3")

    # M1 / M2: metrics against recomputation and against a second SQL implementation
    groups = {(g["ad_variant_id"], g["scope_id"]): g for g in case.groups}
    seen_keys = set()
    for m in metrics:
        key = (m.get("ad_variant_id"), (m.get("scope") or {}).get("scope_id"))
        seen_keys.add(key)
        g = groups.get(key)
        if g is None:
            res.add("M1", "fail", f"metrics for {key} have no delivery evidence by the cutoff")
            continue
        p, s, gp, gs = m["primary"], m["secondary"], g["primary"], g["secondary"]
        bad = []
        if not close(p.get("value"), gp["value"]) or p.get("status") != gp["status"] or p.get("name") != gp["name"]:
            bad.append(f"primary {p.get('value')}/{p.get('status')} vs {gp['value']}/{gp['status']}")
        if not close(s.get("value"), gs["value"]) or s.get("status") != gs["status"] or s.get("meets_limit") != gs["meets_limit"]:
            bad.append(f"secondary {s.get('value')}/{s.get('status')}/{s.get('meets_limit')} vs {gs['value']}/{gs['status']}/{gs['meets_limit']}")
        if not close(m.get("spend_usd"), g["spend_usd"]):
            bad.append(f"spend {m.get('spend_usd')} vs {g['spend_usd']}")
        if m.get("qualifying_outcomes") != g["outcomes"]:
            bad.append(f"outcomes {m.get('qualifying_outcomes')} vs {g['outcomes']}")
        if s.get("operator") != req["secondary_operator"] or not close(s.get("limit"), req["secondary_limit"]):
            bad.append("secondary operator/limit differ from the request")
        if bad:
            res.add("M1", "fail", f"{key[0]}/{key[1]}: " + "; ".join(bad))
        ind = independent_metrics(ds, req, *key)
        ibad = []
        if not close(ind["spend"], m.get("spend_usd")):
            ibad.append(f"spend {m.get('spend_usd')} vs {ind['spend']}")
        if p.get("status") == "confirmed" and not close(ind.get("primary"), p.get("value")):
            ibad.append(f"primary {p.get('value')} vs {ind.get('primary')}")
        if s.get("status") == "confirmed" and not close(ind["rate"], s.get("value")):
            ibad.append(f"secondary {s.get('value')} vs {ind['rate']}")
        if p.get("status") != "confirmed" and ind.get("outcomes") is not None and p.get("status") in ("pending", "unavailable") and p.get("value") is None and g["outcomes"] is None:
            ibad.append("independent query found a settled outcome count that the output marks as not settled")
        if ibad:
            res.add("M2", "fail", f"{key[0]}/{key[1]}: " + "; ".join(ibad))
    res.ok("M1"); res.ok("M2")
    for k in funded - seen_keys:
        res.add("M1", "fail", f"funded placement {k} missing from decision_metrics_json")
    missing = {k for k, g in groups.items() if g["is_client_ad"]} - seen_keys
    if missing:
        res.add("M1", "note", f"{len(missing)} client placements not listed in decision metrics")

    # E3 / E4: citations respect the cutoff and cover the funded placements
    cited = {r["source_id"]: r.get("detail", "") for r in refs}
    future_reports = {r["report_id"]: d10(r["reported_on"]) for r in case._out_rows + case._sec_rows if d10(r["reported_on"]) > req["as_of"]}
    for sid, detail in cited.items():
        if sid in future_reports and not re.search(r"pending|expected|not (yet )?(settled|available)|unavailable", detail, re.I):
            res.add("E3", "fail", f"{sid} was published {future_reports[sid]}, after the cutoff {req['as_of']}, but is cited as if usable")
    for key in funded:
        g = groups.get(key)
        if not g:
            continue
        need = set(g["outcome_report_ids"]) | set(g["secondary_report_ids"])
        if need - set(cited):
            res.add("E4", "fail", f"funded {key[0]}/{key[1]} does not cite {sorted(need - set(cited))}")
    res.ok("E3"); res.ok("E4")

    # C1: completed comparisons
    ab = {t["comparison_id"]: t for t in case.ab_tests}
    for c in comps:
        if c.get("status") == "analyzed":
            t = ab.get(c.get("comparison_id"))
            if not t:
                res.add("C1", "fail", f"analyzed comparison {c.get('comparison_id')!r} is not a completed test visible at the cutoff")
                continue
            if not set(c.get("arms", [])) <= {a["arm_id"] for a in t["arms"]} or len(c.get("arms", [])) < 2:
                res.add("C1", "fail", "analyzed comparison does not list the recorded arm ids")
            if not c.get("finding") or not c.get("varied") or not c.get("held_fixed"):
                res.add("C1", "fail", "analyzed comparison lacks finding, varied or held_fixed")
            if c.get("comparison_id") not in cited:
                res.add("C1", "warn", "analyzed comparison is not cited in evidence_refs_json")
    res.ok("C1")

    # C2: proposed tests, cost and timing
    unalloc = float(row["unallocated_budget_usd"])
    for c in comps:
        if c.get("status") != "proposed":
            continue
        if not (c.get("arms") and c.get("varied") and c.get("held_fixed") and c.get("decision_rule")):
            res.add("C2", "fail", "proposed test lacks arms, varied, held_fixed or decision_rule")
        words = {w for w in req["secondary_metric"].split("_") if w not in ("rate", "day", "seven", "pct", "percent")}
        rule = _norm(c.get("decision_rule", ""))
        if not any(w in rule for w in words) and str(int(req["secondary_limit"])) not in rule:
            res.add("C2", "warn", "decision_rule does not mention the secondary metric or its limit")
        if "estimated_cost_usd" in c:
            if not close(c.get("available_for_test_usd"), unalloc):
                res.add("C2", "fail", f"available_for_test_usd {c.get('available_for_test_usd')} != unallocated {unalloc}")
        elif re.search(r"\$\s?\d", req["question"]) and re.search(r"test|arm|compar", req["question"], re.I):
            res.add("C2", "warn", "question mentions prices but the proposed test has no cost estimate (check the question)")
    res.ok("C2")

    # R1: creative claims
    trace_path = trace_dir / f"{req['case_id']}.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None
    inspected = {c["args"].get("ad_id") for c in (trace or {}).get("investigation", {}).get("tool_calls", []) if c["name"] == "inspect_creative"}
    for r in creative:
        ad = r.get("ad_variant_id")
        if not r.get("element") or not r.get("proposed_change"):
            res.add("R1", "fail", "creative recommendation lacks element or proposed_change")
        if ad and ad not in case.ads:
            res.add("R1", "fail", f"creative recommendation names {ad}, which is not an ad of this case")
        ref = r.get("reference") or ""
        m = TS.search(ref)
        if m:
            s_ms = (int(m[1]) * 60 + int(m[2])) * 1000
            e_ms = (int(m[3]) * 60 + int(m[4])) * 1000
            segs = [x for x in case.segments if not ad or x["ad_id"] == ad]
            aligned = any(x["start_ms"] == s_ms for x in segs) and any(x["end_ms"] == e_ms for x in segs)
            if not aligned:
                if ad in inspected:
                    res.add("R1", "note", f"timestamp {ref} is not a recorded segment but the video was inspected")
                else:
                    res.add("R1", "fail", f"timestamp {ref} matches no recorded segment and the video was never inspected")
        elif ref and ad in case.ads:
            ad_text = _norm((case.ads[ad].get("ad_copy") or "") + " " + (case.ads[ad].get("cta") or ""))
            quoted = re.findall(r"[\"\u201c\u2018']([^\"\u201d\u2019']{6,})[\"\u201d\u2019']", ref) or ([ref] if len(ref.split()) >= 3 else [])
            for q in quoted:
                if _norm(q) not in ad_text and ad not in inspected:
                    res.add("R1", "warn", f"reference {q!r} is not found in {ad}'s copy or CTA")
        if ad and ad not in inspected and re.search(r"image|photo|scene|shot|visual|opening|background|audio|voice", (r.get("proposed_change", "") + r.get("element", "")), re.I):
            res.add("R1", "warn", f"{ad}: visual or audio change proposed without an inspect_creative call in the trace")
    res.ok("R1")

    # X1: rationale
    n = len(row["rationale"])
    if n < 40 or n > 1500:
        res.add("X1", "warn", f"rationale length {n} looks off")
    res.ok("X1")

    # E1: retrieval trace
    if trace is None:
        res.add("E1", "fail", f"no trace file {trace_path.name}")
    else:
        if trace.get("mode") != "llm" and not allow_offline:
            res.add("E1", "fail", "trace shows an offline (no-model) run")
        if "error" in trace:
            res.add("E1", "fail", f"agent error recorded: {trace['error'][:120]}")
        if trace.get("row") and any(trace["row"].get(c) != row.get(c) for c in config.OUTPUT_COLUMNS if c != "unallocated_budget_usd") :
            res.add("E1", "fail", "output.csv row differs from the row stored in the trace (stale or hand-edited output)")
        if trace.get("dossier_stats", {}).get("placements", 0) == 0 and funded:
            res.add("E1", "fail", "funded placements but the trace retrieved no deliveries")
        if trace.get("violations_first_pass"):
            res.add("E1", "note", f"first model plan broke rules and was repaired: {'; '.join(trace['violations_first_pass'])[:160]}")
    res.ok("E1")
    return res


# ------------------------------------------------------------------------------ optional LLM judge
JUDGE_SYSTEM = ("You audit a marketing budget plan. Check only against the evidence summary provided. Flag: claims in the rationale, "
                "creative recommendations or comparisons that the evidence does not support; a question that the rationale ignores; "
                "A/B findings that credit an element the test did not isolate; test designs that do not answer the client's question "
                "or ignore stated cost/timing; numbers that contradict the metrics. Be concise and do not invent issues.")
JUDGE_SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["pass", "warn", "fail"]},
                                                 "issues": {"type": "array", "items": {"type": "string"}}},
                "required": ["verdict", "issues"]}


def judge_case(llm, req: dict, row: dict) -> tuple[str, list[str]]:
    metrics = [{"ad": m["ad_variant_id"], "scope": m["scope"]["scope_id"], "primary": m["primary"].get("value"),
                "primary_status": m["primary"]["status"], "secondary": m["secondary"].get("value"),
                "secondary_status": m["secondary"]["status"], "meets_limit": m["secondary"].get("meets_limit")}
               for m in json.loads(row["decision_metrics_json"])]
    payload = {"question": req["question"], "objective": req["objective"], "budget_usd": req["budget_usd"], "as_of": req["as_of"],
               "secondary": f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit']}",
               "allocations": json.loads(row["allocations_json"]), "unallocated_budget_usd": row["unallocated_budget_usd"],
               "metrics": metrics, "creative_recommendations": json.loads(row["creative_recommendations_json"]),
               "comparisons": json.loads(row["comparisons_json"]), "evidence": json.loads(row["evidence_refs_json"]),
               "rationale": row["rationale"]}
    out = llm.generate_json(JUDGE_SYSTEM, json.dumps(payload, ensure_ascii=False), JUDGE_SCHEMA, req["case_id"], role="judge")
    return out.get("verdict", "warn"), [str(i) for i in out.get("issues", [])]


# ------------------------------------------------------------------------------ report
def write_report(results: list[Result], global_msgs: list[tuple[str, str]], path: Path, meta: dict) -> None:
    counts = {v: sum(r.verdict == v for r in results) for v in ("PASS", "WARN", "FAIL")}
    by_check: dict[str, dict[str, int]] = {}
    for r in results:
        for c, lvl in r.level.items():
            by_check.setdefault(c, {"ok": 0, "note": 0, "warn": 0, "fail": 0})[lvl] += 1
    lines = ["# Evaluation report", "",
             f"- Output file: `{meta['output']}`", f"- Requests file: `{meta['requests']}`",
             f"- Cases audited: {len(results)}  |  PASS {counts['PASS']}  |  WARN {counts['WARN']}  |  FAIL {counts['FAIL']}",
             f"- LLM judge: {'on' if meta['judge'] else 'off (deterministic checks only)'}", "",
             "Verdict rules: FAIL = a hard rule is broken (budget, cap, eligibility, secondary limit, cutoff, schema, recomputed metric, "
             "missing or inconsistent trace). WARN = suspicious or not verifiable deterministically. PASS = every check passed. "
             "Notes (n) are informational and never change a verdict.", "", "## Global checks", ""]
    lines += [f"- **{lvl.upper()}** {msg}" for lvl, msg in global_msgs] or ["- all global checks passed"]
    lines += ["", "## Check summary (cases per outcome)", "", "| Check | What it verifies | ok | note | warn | fail |", "|---|---|---|---|---|---|"]
    for c in CHECKS:
        if c in by_check:
            b = by_check[c]
            lines.append(f"| {c} | {CHECKS[c]} | {b['ok']} | {b['note']} | {b['warn']} | {b['fail']} |")
    lines += ["", "## Verdict per case", ""]
    for r in results:
        problems = [(c, l, m) for c, l, m in r.msgs if l in ("fail", "warn")]
        notes = [(c, l, m) for c, l, m in r.msgs if l == "note"]
        steps = " · ".join(f"{c} {'ok' if l in ('ok', 'note') else l}" for c, l in sorted(r.level.items()))
        reason = "; ".join(f"[{c}] {m}" for c, _, m in problems) or "every check passed."
        lines += [f"### {r.case_id} — {r.verdict}", f"- Reason: {reason}", f"- Steps: {steps}"]
        if notes:
            lines.append("- Notes: " + "; ".join(f"[{c}] {m}" for c, _, m in notes))
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    path.with_name("evaluation_results.json").write_text(json.dumps(
        [{"case_id": r.case_id, "verdict": r.verdict, "checks": r.level,
          "messages": [{"check": c, "level": l, "message": m} for c, l, m in r.msgs]} for r in results],
        ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--requests", type=Path)
    ap.add_argument("--dataset", type=Path, default=config.DATASET_DIR)
    ap.add_argument("--traces", type=Path, default=config.TRACE_DIR)
    ap.add_argument("--out", type=Path, default=config.EVAL_DIR / "evaluation.md")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--allow-offline", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out_csv = args.output or (config.REPO_ROOT / ("output_sample.csv" if args.sample else "output.csv"))
    req_csv = args.requests or (args.dataset / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv"))
    ds = Dataset(args.dataset)
    with open(req_csv, newline="", encoding="utf-8-sig") as f:
        requests = [parse_request(r) for r in csv.DictReader(f)]

    glob: list[tuple[str, str]] = []
    raw = out_csv.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        glob.append(("fail", "G1 output file has a UTF-8 BOM"))
    if b"\r" in raw:
        glob.append(("fail", "G1 output file contains CR characters (needs LF line endings)"))
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        glob.append(("fail", "G1 output file is not valid UTF-8"))
    with open(out_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        rows = list(reader)
    if header != config.OUTPUT_COLUMNS:
        glob.append(("fail", f"G1 header {header} != {config.OUTPUT_COLUMNS}"))
    ids = [r["case_id"] for r in rows]
    want = [r["case_id"] for r in requests]
    if len(ids) != len(set(ids)):
        glob.append(("fail", "G1 duplicate case_id rows"))
    if set(ids) != set(want):
        glob.append(("fail", f"G1 case_id mismatch: missing {sorted(set(want) - set(ids))[:5]}, extra {sorted(set(ids) - set(want))[:5]}"))
    if len(rows) != len(requests):
        glob.append(("fail", f"G1 {len(rows)} data rows but {len(requests)} requests"))
    by_id = {r["case_id"]: r for r in rows}

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(lambda q: audit_case(q, by_id.get(q["case_id"]), ds, args.traces, args.allow_offline), requests))

    if args.judge:
        from llm_client import GeminiClient
        llm = GeminiClient()

        def run_judge(pair):
            res, req = pair
            if res.case_id not in by_id:
                return
            try:
                verdict, issues = judge_case(llm, req, by_id[res.case_id])
            except Exception as exc:  # noqa: BLE001
                res.add("J1", "warn", f"judge call failed: {type(exc).__name__}")
                return
            res.add("J1", {"pass": "ok", "warn": "warn", "fail": "warn"}[verdict], "; ".join(issues) if verdict != "pass" else "")
            res.ok("J1")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            list(pool.map(run_judge, zip(results, requests)))

    write_report(results, glob, args.out, {"output": out_csv.name, "requests": req_csv.name, "judge": args.judge})
    counts = {v: sum(r.verdict == v for r in results) for v in ("PASS", "WARN", "FAIL")}
    print(f"audited {len(results)} cases: {counts}; global issues: {len(glob)}; report: {args.out}")
    return 1 if counts["FAIL"] or any(l == "fail" for l, _ in glob) else 0


if __name__ == "__main__":
    raise SystemExit(main())

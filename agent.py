"""Per-case agent: build evidence -> LLM investigates (tools, optional media) -> LLM writes the plan ->
deterministic validation/repair -> deterministic assembly of the output row."""
from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

import config
import schemas
from db import CaseData, Dataset, d10
from validator import EPS, compact, num, repair_plan, validate_plan, validate_row

SYSTEM_PROMPT = """You are a marketing-budget analyst agent. You decide which client ads to fund, where to run them, and how to split a fixed budget, using only the evidence dossier and tools you are given.

HARD RULES
1. Evidence cutoff. Every value in the dossier is as of `request.as_of`. Items with status pending, partial_window or unavailable have no usable value: never treat them as passing or failing, and never fund a placement whose secondary metric is not confirmed and within the limit. A report that arrives after the cutoff (or after `decision_deadline`) cannot change today's plan; you may say when it arrives and what it would need to show.
2. Funding. You may allocate only to placements with `fundable: true`. Keep each amount within the placement's `caps.effective_cap_usd`, each scope's total within `scope_cap_usd`, and the total within `request.budget_usd`. Leave unsupported budget unallocated; do not pad. Peer ads (`is_client_ad: false`) are benchmarks only.
3. Objective. cost_per_outcome: lower is better. net_value: rank by `net_value_per_dollar_spend`, not total net value, unless the question says otherwise. max_confirmed_outcomes: more confirmed outcomes is better. Apply the secondary limit (`secondary_operator`, `secondary_limit`) to every placement. Follow explicit ordering or scoping requests in the question when they do not break these rules.
4. Eligibility. Check `scope_eligible`, the audience, region, language and placement in `scopes`. A good number from an ineligible audience or the wrong market is not a reason to fund it. For language questions compare the ad copy language with the scope language setting.
5. Numbers. Every number comes from the dossier. Never do your own arithmetic on money or rates beyond simple sums of dossier values; `baseline_plan` is a rule-based reference you may keep or change with a reason.
6. Comparisons. Completed tests are in `ab_tests` (both arms). For status "analyzed" use that comparison_id and its arm_ids, and report primary and secondary results for each arm, which arms met the limit, and anything pending. Give credit to a specific element only when `changed_element`/`held_fixed` show the test isolated it; otherwise compare the full ads. For status "proposed" use comparison_id null, short arm names, what varies, what is held fixed, and a decision_rule that names the primary and secondary results that would make you switch. Propose a test only when the question asks for one or when new evidence would change the decision.
7. Test cost and timing. When the question or brief gives test prices, minimums or fees, list every cost in `cost_components_usd` (one number per arm and per one-time fee; the system sums them and compares with the unallocated budget). If a date for using the result is given, set `fits_deadline` after counting delivery plus reporting time; otherwise leave it null.
8. Creative. Recommend a creative change only when the question asks or the evidence supports it. Cite the exact segment window as `reference` (e.g. "00:03\u201300:04"), the exact line of copy, or the image detail, and put the matching id in `source_id` (video-segment id, ad id or delivery id). Never describe a visual or audio detail you have not inspected with inspect_creative. If asked for a new creative, give a brief: scene, headline/copy, call to action.
9. Peer ads inform ideas; use their performance as a benchmark only when goal, audience and measurement window (see `other_outcome_events_seen` and tool detail) are comparable.
10. Rationale: 2-4 plain sentences that directly answer what the question asks, state why the plan fits the objective, budget and secondary limit, and mention what would change it. No line breaks, no markdown.
11. `extra_evidence_refs`: only for evidence behind creative, A/B, peer or pending-report claims (ids that appear in the dossier). Standard metric evidence is added automatically."""

TOOLS = [
    {"name": "inspect_creative",
     "description": "Return an ad's copy and CTA and attach its image or video so you can look at it. Use it only when a creative detail could change what you fund or test.",
     "parameters": {"ad_id": {"type": "string", "description": "e.g. ad_13"}}, "required": ["ad_id"]},
    {"name": "get_delivery_detail",
     "description": "Return every outcome and secondary report row visible at the cutoff for one delivery, including measurement definitions and settle dates.",
     "parameters": {"delivery_id": {"type": "string", "description": "e.g. delivery_04"}}, "required": ["delivery_id"]},
]


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)


# ------------------------------------------------------------------------------ tool executor
def make_executor(case: CaseData, ds: Dataset):
    used = {"media": 0}

    def execute(name: str, args: dict) -> tuple[dict, list[Path]]:
        if name == "inspect_creative":
            ad = case.ads.get(str(args.get("ad_id")))
            if not ad:
                return {"error": f"ad {args.get('ad_id')!r} is not part of this case"}, []
            res = {k: ad.get(k) for k in ("ad_id", "ad_source", "brand", "ad_copy", "cta", "media_path")}
            media: list[Path] = []
            path = ds.root / str(ad["media_path"])
            if used["media"] >= config.MAX_MEDIA_PER_CASE:
                res["note"] = "media limit reached for this case; copy and CTA only"
            elif not path.exists():
                res["note"] = "media file not found; copy and CTA only"
            else:
                used["media"] += 1
                media.append(path)
                res["note"] = "media attached in the next message"
            return res, media
        if name == "get_delivery_detail":
            return case.delivery_detail(str(args.get("delivery_id"))), []
        return {"error": f"unknown tool {name!r}"}, []

    return execute


# ------------------------------------------------------------------------------ prompts
def _investigate_prompt(dossier: dict) -> str:
    return ("EVIDENCE DOSSIER (JSON):\n" + _dumps(dossier) +
            "\n\nTASK\nThe client's question is in request.question. First investigate: call inspect_creative only if a "
            "creative detail could change the decision, and get_delivery_detail only if a report needs a closer look. "
            "Then write concise analysis notes (under 350 words): which placements are fundable and why others are blocked, "
            "how the question's specific asks should be answered, any A/B findings with both arms' results, creative "
            "observations with exact timestamps or quoted copy, and test ideas with costs. Do not output JSON yet.")


def _plan_prompt(dossier: dict, notes: str, extra: str = "") -> str:
    return ("EVIDENCE DOSSIER (JSON):\n" + _dumps(dossier) + "\n\nYOUR ANALYSIS NOTES:\n" + (notes or "(none)") +
            extra + "\n\nNow return the final plan as JSON following the schema. Allocations must respect all caps and the "
            "budget; leave unsupported budget unallocated.")


# ------------------------------------------------------------------------------ assembly helpers
def _metric_entry(g: dict) -> dict:
    s = g["secondary"]
    return {
        "ad_variant_id": g["ad_variant_id"], "scope": {"scope_id": g["scope_id"]},
        "spend_usd": g["spend_usd"], "qualifying_outcomes": g["outcomes"],
        "primary": dict(g["primary"]),
        "secondary": {"name": s["name"], "value": s["value"], "unit": s["unit"], "status": s["status"],
                      "operator": s["operator"], "limit": s["limit"], "meets_limit": s["meets_limit"],
                      "numerator": s["numerator"], "denominator": s["denominator"]},
    }


def build_decision_metrics(case: CaseData, funded: set[tuple[str, str]]) -> list[dict]:
    groups = [g for g in case.groups if g["is_client_ad"]]
    groups.sort(key=lambda g: ((g["ad_variant_id"], g["scope_id"]) not in funded, not g["fundable"],
                               g["scope_id"], g["ad_variant_id"]))
    return [_metric_entry(g) for g in groups]


def _scope_text(s: dict) -> str:
    where = s.get("region") or s.get("country")
    cap = "no scope cap" if s.get("max_spend_usd") is None else f"spend cap ${num(s['max_spend_usd'])}"
    return f"{where}, {s['audience']}, {s['platform']} {s['channel']}; {'eligible' if s.get('eligible') else 'not eligible'}; {cap}"


def _arm_finding(case: CaseData, comparison_id: str) -> str:
    t = next((t for t in case.ab_tests if t["comparison_id"] == comparison_id), None)
    if not t:
        return ""
    sec = case.req["secondary_metric"].replace("_", " ")
    parts = []
    for a in t["arms"]:
        m = a["metrics"] or {}
        p, s = m.get("primary", {}), m.get("secondary", {})
        sv = "pending" if s.get("value") is None else f"{s['value']}%"
        parts.append(f"{a['arm_id']}: {p.get('name')} {p.get('value')} ({p.get('status')}), {sec} {sv} ({s.get('status')}), "
                     f"spend ${m.get('spend_usd')}, outcomes {m.get('outcomes')}")
    return "; ".join(parts)


def build_comparisons(case: CaseData, plan: dict, unallocated: float, notes: list[str]) -> list[dict]:
    out = []
    ab_ids = {t["comparison_id"]: t for t in case.ab_tests}
    for c in plan["comparisons"]:
        if c["status"] == "analyzed":
            test = ab_ids.get(c["comparison_id"])
            if not test:
                notes.append(f"dropped analyzed comparison with unknown id {c['comparison_id']!r}")
                continue
            real_arms = [a["arm_id"] for a in test["arms"]]
            arms = c["arms"] if c["arms"] and set(c["arms"]) <= set(real_arms) else real_arms
            out.append({"status": "analyzed", "comparison_id": c["comparison_id"], "arms": arms, "varied": c["varied"],
                        "held_fixed": c["held_fixed"], "finding": c["finding"] or _arm_finding(case, c["comparison_id"])})
        else:
            item = {"status": "proposed", "comparison_id": None, "arms": c["arms"], "varied": c["varied"],
                    "held_fixed": c["held_fixed"], "decision_rule": c["decision_rule"] or ""}
            comps = c.get("cost_components_usd")
            if comps:
                est = round(sum(comps), 2)
                item.update(estimated_cost_usd=num(est), available_for_test_usd=num(unallocated),
                            fits_budget=est <= unallocated + EPS)
            if c.get("fits_deadline") is not None:
                item["fits_deadline"] = c["fits_deadline"]
            out.append(item)
    return out


def build_evidence(case: CaseData, plan: dict, funded: set[tuple[str, str]], comparisons: list[dict],
                   creative: list[dict]) -> list[dict]:
    req, refs, seen = case.req, [], set()

    def add(sid: str | None, detail: str):
        if sid and sid in case.visible_ids and sid not in seen and detail:
            seen.add(sid)
            refs.append({"source_id": sid, "detail": detail})

    add(req["case_id"], f"Budget ${num(req['budget_usd'])}, evidence cutoff {req['as_of']}, decision deadline "
        f"{req['decision_deadline']}; goal {req['objective'].replace('_', ' ')}; {req['secondary_metric'].replace('_', ' ')} "
        f"{req['secondary_operator']} {num(req['secondary_limit'])}%.")
    client_groups = [g for g in case.groups if g["is_client_ad"]]
    for sid in sorted({g["scope_id"] for g in client_groups}):
        add(sid, _scope_text(case.scopes[sid]))
    sec_name = req["secondary_metric"].replace("_", " ")
    for g in client_groups:
        region = case.scopes[g["scope_id"]].get("region") or case.scopes[g["scope_id"]].get("country")
        for did in g["delivery_ids"]:
            o, s = case.info[did]["outcome"], case.info[did]["secondary"]
            if o["status"] in ("confirmed", "partial_window"):
                add(o["report_id"], f"{g['ad_variant_id']} in {region} had {o['count']} {req['success_event'].replace('_', ' ')} "
                    f"({o['status'].replace('_', ' ')}).")
            else:
                add(o["report_id"], f"{g['ad_variant_id']} in {region}: outcome count is {o['status']}"
                    + (f", expected {o['expected_on']}." if o["expected_on"] else "."))
            if s["status"] in ("confirmed", "partial_window"):
                add(s["report_id"], f"{g['ad_variant_id']} in {region}: {sec_name} {s['numerator']} of {s['denominator']} "
                    f"over {s['window_days']} days ({s['status'].replace('_', ' ')}).")
            else:
                add(s["report_id"], f"{g['ad_variant_id']} in {region}: {sec_name} is {s['status']}"
                    + (f", expected {s['expected_on']}." if s["expected_on"] else "."))
            if (g["ad_variant_id"], g["scope_id"]) in funded:
                d = case.deliveries[did]
                add(did, f"{g['ad_variant_id']} ran in {region} on {d['delivery_date']}: ${num(d['spend_usd'])} spent, "
                    f"{d['impressions']:,} impressions, {d['clicks']:,} clicks.")
        if g["caps"]["limit_id"] and (g["fundable"] or (g["ad_variant_id"], g["scope_id"]) in funded):
            add(g["caps"]["limit_id"], f"{g['ad_variant_id']} in {region}: {g['caps']['limit_reason']}")
    for c in comparisons:
        if c["status"] == "analyzed":
            t = next(t for t in case.ab_tests if t["comparison_id"] == c["comparison_id"])
            add(t["comparison_id"], "Completed comparison: " + "; ".join(c["varied"] or [a["changed_element"][:90] for a in t["arms"][:1]]))
    for r in creative:
        sid = r.get("source_id")
        seg = next((s for s in case.segments if s["segment_report_id"] == sid), None)
        if seg:
            add(sid, f"{seg['ad_id']} segment {seg['window']}: {seg['cta_clicks']} CTA clicks, "
                f"{seg['playbacks_at_start']} playbacks at start, {seg['playbacks_at_end']} at end.")
        elif sid in case.ads:
            ad = case.ads[sid]
            add(sid, f"Creative copy and CTA for {sid}: \u201c{(ad.get('ad_copy') or '')[:110]}\u201d / {ad.get('cta')}")
        elif sid in case.deliveries:
            d = case.deliveries[sid]
            add(sid, f"Delivery of {d['ad_id']} on {d['delivery_date']} used for the creative recommendation.")
        if r.get("ad_variant_id") in case.ads:
            ad = case.ads[r["ad_variant_id"]]
            add(r["ad_variant_id"], f"Creative reviewed: {ad.get('brand')} ad with CTA {ad.get('cta')}.")
    for e in plan["extra_evidence_refs"]:
        add(e["source_id"], e["detail"])
    return refs


def assemble_row(case: CaseData, plan: dict, notes: list[str]) -> dict[str, Any]:
    req = case.req
    allocs = [{"ad_variant_id": a["ad_variant_id"], "scope_id": a["scope_id"], "allocation_usd": a["allocation_usd"]}
              for a in plan["allocations"]]
    total = round(sum(a["allocation_usd"] for a in allocs), 2)
    unallocated = round(req["budget_usd"] - total, 2)
    funded = {(a["ad_variant_id"], a["scope_id"]) for a in allocs}
    comparisons = build_comparisons(case, plan, unallocated, notes)
    creative = []
    for r in plan["creative_recommendations"]:
        item = {"ad_variant_id": r["ad_variant_id"], "element": r["element"], "proposed_change": r["proposed_change"]}
        if r.get("reference"):
            item["reference"] = r["reference"]
        if r.get("reason"):
            item["reason"] = r["reason"]
        if r.get("source_id") and r["source_id"] in case.visible_ids:
            item["source_id"] = r["source_id"]
        creative.append(item)
    return {
        "case_id": req["case_id"],
        "allocations_json": compact([{"ad_variant_id": a["ad_variant_id"], "scope": {"scope_id": a["scope_id"]},
                                      "allocation_usd": num(a["allocation_usd"])} for a in allocs]),
        "unallocated_budget_usd": num(unallocated),
        "decision_metrics_json": compact(build_decision_metrics(case, funded)),
        "creative_recommendations_json": compact(creative),
        "comparisons_json": compact(comparisons),
        "evidence_refs_json": compact(build_evidence(case, plan, funded, comparisons, creative)),
        "rationale": " ".join(str(plan["rationale"]).split()),
    }


def _fallback_rationale(case: CaseData, plan: list[dict]) -> str:
    if not plan:
        return ("Hold the budget: no placement has a confirmed primary result and a confirmed secondary result "
                "within the client limit at the cutoff.")
    names = ", ".join(f"{a['ad_variant_id']} in {a['scope_id']} (${num(a['allocation_usd'])})" for a in plan)
    return (f"Fund {names}. These are the best eligible placements by {case.req['objective'].replace('_', ' ')} whose "
            f"{case.req['secondary_metric'].replace('_', ' ')} is confirmed and within the limit; the rest is left unallocated.")


# ------------------------------------------------------------------------------ orchestration
def run_case(req: dict, ds: Dataset, llm=None, trace_dir: Path | None = None) -> dict[str, Any]:
    """Return {'row': ..., 'trace': ...}. llm=None runs the rule-based baseline only (offline / testing)."""
    trace: dict[str, Any] = {"case_id": req["case_id"], "mode": "offline" if llm is None else "llm", "events": []}
    notes: list[str] = []
    case = None
    try:
        case = ds.build_case(req)
        dossier = case.dossier()
        trace["dossier_stats"] = {"placements": len(case.groups), "fundable": sum(g["fundable"] for g in case.groups),
                                  "ab_tests": len(case.ab_tests), "segments": len(case.segments)}
        baseline = case.baseline_plan()
        if llm is None:
            plan = schemas.normalize_plan({"allocations": [{**a} for a in baseline],
                                           "rationale": _fallback_rationale(case, baseline)})
        else:
            inv = llm.run_tool_loop(SYSTEM_PROMPT, _investigate_prompt(dossier), TOOLS, make_executor(case, ds),
                                    req["case_id"], role="investigate")
            trace["investigation"] = {"notes": inv["text"], "tool_calls": inv["calls"]}
            raw = llm.generate_json(SYSTEM_PROMPT, _plan_prompt(dossier, inv["text"]), schemas.PLAN_SCHEMA,
                                    req["case_id"], role="plan")
            trace["plan_raw"] = raw
            plan = schemas.normalize_plan(raw)
            violations = validate_plan(case, plan["allocations"])
            if violations:
                trace["violations_first_pass"] = [str(v) for v in violations]
                extra = ("\n\nYOUR PREVIOUS PLAN BROKE HARD RULES:\n" + "\n".join(f"- {v}" for v in violations) +
                         "\nPREVIOUS PLAN:\n" + _dumps(raw) + "\nFix only what is needed.")
                raw2 = llm.generate_json(SYSTEM_PROMPT, _plan_prompt(dossier, inv["text"], extra), schemas.PLAN_SCHEMA,
                                         req["case_id"], role="repair")
                trace["plan_repaired"] = raw2
                plan = schemas.normalize_plan(raw2)
        fixed, repair_notes = repair_plan(case, plan["allocations"])
        notes += repair_notes
        plan["allocations"] = fixed
        if not plan["rationale"]:
            plan["rationale"] = _fallback_rationale(case, fixed)
        row = assemble_row(case, plan, notes)
        problems = validate_row(row, req["budget_usd"], case.visible_ids)
        if problems:
            trace["row_problems"] = problems
    except Exception as exc:  # noqa: BLE001  never lose a case: fall back to a safe row
        trace["error"] = f"{type(exc).__name__}: {exc}"
        trace["traceback"] = traceback.format_exc()
        row = _safe_hold_row(req, str(exc), case)
        notes.append("fell back to safe plan after error")
    trace["notes"] = notes
    trace["row"] = row
    if trace_dir:
        trace_dir.mkdir(parents=True, exist_ok=True)
        (trace_dir / f"{req['case_id']}.json").write_text(
            json.dumps(trace, ensure_ascii=False, indent=1, default=str), encoding="utf-8", newline="\n")
    return {"row": row, "trace": trace}


def _safe_hold_row(req: dict, error: str, case: CaseData | None) -> dict[str, Any]:
    """Last-resort row: baseline allocations if evidence loaded, otherwise hold the full budget."""
    plan = {"allocations": [], "creative_recommendations": [], "comparisons": [], "extra_evidence_refs": [],
            "rationale": "Hold the budget: the evidence for this request could not be processed reliably, so nothing is committed."}
    if case is not None:
        try:
            base = case.baseline_plan()
            plan["allocations"] = base
            plan["rationale"] = _fallback_rationale(case, base)
            return assemble_row(case, plan, [])
        except Exception:  # noqa: BLE001
            pass
    return {"case_id": req["case_id"], "allocations_json": "[]", "unallocated_budget_usd": num(req["budget_usd"]),
            "decision_metrics_json": "[]", "creative_recommendations_json": "[]", "comparisons_json": "[]",
            "evidence_refs_json": compact([{"source_id": req["case_id"], "detail": "Request record; evidence could not be processed."}]),
            "rationale": plan["rationale"]}

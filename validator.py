"""Deterministic guard rails.

validate_plan / repair_plan  -> hard constraints on the allocations the model proposed.
validate_row                 -> final check of a serialized output row (also reused by the evaluator).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import config
from db import INF, compare, floor2

EPS = 0.005


@dataclass
class Violation:
    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


def compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def num(x: float):
    """Whole dollars print as ints (matches the sample output); everything else keeps 2 decimals."""
    x = round(float(x), 2)
    return int(x) if x == int(x) else x


# ------------------------------------------------------------------------------ plan-level checks
def _cap(g: dict) -> float:
    c = g["caps"]["effective_cap_usd"]
    return INF if c is None else float(c)


def validate_plan(case, allocations: list[dict]) -> list[Violation]:
    v: list[Violation] = []
    budget = case.req["budget_usd"]
    seen: set[tuple[str, str]] = set()
    per_scope: dict[str, float] = {}
    total = 0.0
    for a in allocations:
        key = (a["ad_variant_id"], a["scope_id"])
        amt = a["allocation_usd"]
        g = case.group(*key)
        if key in seen:
            v.append(Violation("DUPLICATE", f"{key[0]} in {key[1]} is listed more than once"))
        seen.add(key)
        if amt is None or not math.isfinite(amt) or amt <= 0:
            v.append(Violation("NON_POSITIVE", f"{key[0]} in {key[1]} has allocation {amt}"))
            continue
        if g is None:
            v.append(Violation("UNKNOWN_PLACEMENT", f"{key[0]} in {key[1]} has no delivery evidence for this case"))
            continue
        if not g["fundable"]:
            v.append(Violation("NOT_FUNDABLE", f"{key[0]} in {key[1]}: {'; '.join(g['block_reasons'])}"))
        if amt > _cap(g) + EPS:
            v.append(Violation("CAP_EXCEEDED", f"{key[0]} in {key[1]}: {amt} exceeds effective cap {_cap(g)}"))
        per_scope[key[1]] = per_scope.get(key[1], 0.0) + amt
        total += amt
    for sid, amt in per_scope.items():
        if amt > case.scope_cap(sid) + EPS:
            v.append(Violation("SCOPE_CAP_EXCEEDED", f"{sid}: {amt:.2f} exceeds scope cap {case.scope_cap(sid)}"))
    if total > budget + EPS:
        v.append(Violation("OVER_BUDGET", f"total {total:.2f} exceeds budget {budget:.2f}"))
    return v


def repair_plan(case, allocations: list[dict]) -> tuple[list[dict], list[str]]:
    """Always-safe repair: merge duplicates, drop unfundable lines, clip DOWN to caps and budget."""
    notes: list[str] = []
    merged: dict[tuple[str, str], float] = {}
    for a in allocations:
        key = (a["ad_variant_id"], a["scope_id"])
        if a["allocation_usd"] and a["allocation_usd"] > 0:
            merged[key] = merged.get(key, 0.0) + a["allocation_usd"]
    left = case.req["budget_usd"]
    scope_left: dict[str, float] = {}
    out = []
    for (ad, sid), amt in merged.items():
        g = case.group(ad, sid)
        if g is None or not g["fundable"]:
            notes.append(f"dropped {ad}/{sid}: {'unknown placement' if g is None else '; '.join(g['block_reasons'])}")
            continue
        scope_left.setdefault(sid, case.scope_cap(sid))
        clipped = floor2(min(amt, _cap(g), scope_left[sid], left))
        if clipped < amt - EPS:
            notes.append(f"clipped {ad}/{sid} from {amt:.2f} to {clipped:.2f}")
        if clipped >= 1:
            out.append({"ad_variant_id": ad, "scope_id": sid, "allocation_usd": clipped})
            left = round(left - clipped, 2)
            scope_left[sid] -= clipped
        elif clipped > 0:
            notes.append(f"dropped {ad}/{sid}: clipped amount {clipped:.2f} is below $1")
    return out, notes


# ------------------------------------------------------------------------------ row-level checks
JSON_COLUMNS = ["allocations_json", "decision_metrics_json", "creative_recommendations_json",
                "comparisons_json", "evidence_refs_json"]


def validate_row(row: dict[str, Any], budget: float, visible_ids: set[str] | None = None) -> list[str]:
    """Return a list of problems with one serialized output row (empty list = clean)."""
    problems: list[str] = []
    missing = [c for c in config.OUTPUT_COLUMNS if c not in row]
    if missing:
        return [f"missing columns {missing}"]
    parsed: dict[str, list] = {}
    for col in JSON_COLUMNS:
        cell = row[col]
        try:
            data = json.loads(cell)
        except (TypeError, ValueError):
            problems.append(f"{col}: not valid JSON")
            continue
        if not isinstance(data, list) or not all(isinstance(i, dict) for i in data):
            problems.append(f"{col}: must be an array of objects")
            continue
        if compact(data) != cell:
            problems.append(f"{col}: not compact single-line JSON")
        if "\n" in cell or "\r" in cell:
            problems.append(f"{col}: contains a line break")
        parsed[col] = data
    if "\n" in str(row["rationale"]) or "\r" in str(row["rationale"]):
        problems.append("rationale: contains a line break")
    if not str(row["rationale"]).strip():
        problems.append("rationale: empty")

    allocs = parsed.get("allocations_json", [])
    try:
        total = sum(float(a["allocation_usd"]) for a in allocs)
        if abs(total + float(row["unallocated_budget_usd"]) - budget) > EPS:
            problems.append(f"budget mismatch: allocations {total:.2f} + unallocated {row['unallocated_budget_usd']} != {budget:.2f}")
        if float(row["unallocated_budget_usd"]) < -EPS:
            problems.append("unallocated_budget_usd is negative")
    except (KeyError, TypeError, ValueError):
        problems.append("allocations_json: bad allocation records")

    for m in parsed.get("decision_metrics_json", []):
        for part in ("primary", "secondary"):
            p = m.get(part)
            if not isinstance(p, dict):
                problems.append(f"decision_metrics: missing {part}")
                continue
            if p.get("status") in ("pending", "unavailable") and p.get("value") is not None:
                problems.append(f"decision_metrics: {part} {p.get('status')} must have null value")
            if p.get("status") == "confirmed" and p.get("value") is None and part == "secondary":
                problems.append("decision_metrics: confirmed secondary has null value")
        s = m.get("secondary") or {}
        if s.get("status") == "confirmed" and s.get("value") is not None and s.get("operator"):
            expected = compare(float(s["value"]), s["operator"], float(s["limit"]))
            if expected != s.get("meets_limit") and abs(float(s["value"]) - float(s["limit"])) > 0.011:
                problems.append(f"decision_metrics: meets_limit wrong for {m.get('ad_variant_id')}/{(m.get('scope') or {}).get('scope_id')}")
        if s.get("status") != "confirmed" and s.get("meets_limit") is not None:
            problems.append("decision_metrics: meets_limit must be null unless the secondary is confirmed")

    for c in parsed.get("comparisons_json", []):
        if c.get("status") == "proposed" and c.get("comparison_id") is not None:
            problems.append("comparisons: proposed test must use a null comparison_id")
        if c.get("status") == "analyzed" and not c.get("comparison_id"):
            problems.append("comparisons: analyzed test needs a comparison_id")
        if c.get("status") not in ("analyzed", "proposed"):
            problems.append(f"comparisons: bad status {c.get('status')!r}")
        if "fits_budget" in c:
            left = float(row["unallocated_budget_usd"])
            if bool(c["fits_budget"]) != (float(c.get("estimated_cost_usd", 0)) <= left + EPS):
                problems.append("comparisons: fits_budget disagrees with the unallocated budget")

    if visible_ids is not None:
        for e in parsed.get("evidence_refs_json", []):
            if e.get("source_id") not in visible_ids:
                problems.append(f"evidence_refs: unknown or not-yet-visible source_id {e.get('source_id')!r}")
    return problems

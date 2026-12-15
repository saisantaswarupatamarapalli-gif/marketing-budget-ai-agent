"""Plain-dict helpers for the LLM plan (no pydantic needed) and the Gemini response schema."""
from __future__ import annotations

from typing import Any

# JSON-schema-like description of the plan the model must return (types in lower case).
PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "allocations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ad_variant_id": {"type": "string"},
                    "scope_id": {"type": "string"},
                    "allocation_usd": {"type": "number"},
                },
                "required": ["ad_variant_id", "scope_id", "allocation_usd"],
            },
        },
        "creative_recommendations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ad_variant_id": {"type": "string", "nullable": True},
                    "element": {"type": "string"},
                    "proposed_change": {"type": "string"},
                    "reference": {"type": "string", "nullable": True},
                    "reason": {"type": "string", "nullable": True},
                    "source_id": {"type": "string", "nullable": True},
                },
                "required": ["element", "proposed_change"],
            },
        },
        "comparisons": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["analyzed", "proposed"]},
                    "comparison_id": {"type": "string", "nullable": True},
                    "arms": {"type": "array", "items": {"type": "string"}},
                    "varied": {"type": "array", "items": {"type": "string"}},
                    "held_fixed": {"type": "array", "items": {"type": "string"}},
                    "finding": {"type": "string", "nullable": True},
                    "decision_rule": {"type": "string", "nullable": True},
                    "cost_components_usd": {
                        "type": "array",
                        "items": {"type": "number"},
                        "nullable": True,
                    },
                    "fits_deadline": {"type": "boolean", "nullable": True},
                },
                "required": ["status", "arms", "varied", "held_fixed"],
            },
        },
        "extra_evidence_refs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"source_id": {"type": "string"}, "detail": {"type": "string"}},
                "required": ["source_id", "detail"],
            },
        },
        "rationale": {"type": "string"},
    },
    "required": [
        "allocations",
        "creative_recommendations",
        "comparisons",
        "extra_evidence_refs",
        "rationale",
    ],
}


def _num(x: Any):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def _strs(x: Any) -> list[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return [str(i) for i in x]


def normalize_plan(raw: Any) -> dict[str, Any]:
    """Coerce whatever the model returned into the exact shape the pipeline expects."""
    raw = raw if isinstance(raw, dict) else {}
    plan: dict[str, Any] = {"allocations": [], "creative_recommendations": [], "comparisons": [],
                            "extra_evidence_refs": [], "rationale": str(raw.get("rationale") or "").strip()}
    for a in raw.get("allocations") or []:
        if not isinstance(a, dict):
            continue
        scope = a.get("scope_id") or (a.get("scope") or {}).get("scope_id")
        ad = a.get("ad_variant_id") or a.get("ad_id")
        amt = _num(a.get("allocation_usd"))
        if ad and scope and amt is not None:
            plan["allocations"].append({"ad_variant_id": str(ad), "scope_id": str(scope), "allocation_usd": amt})
    for c in raw.get("creative_recommendations") or []:
        if isinstance(c, dict) and c.get("element") and c.get("proposed_change"):
            plan["creative_recommendations"].append({
                "ad_variant_id": c.get("ad_variant_id") or None,
                "element": str(c["element"]),
                "proposed_change": str(c["proposed_change"]),
                "reference": c.get("reference") or None,
                "reason": c.get("reason") or None,
                "source_id": c.get("source_id") or None,
            })
    for c in raw.get("comparisons") or []:
        if not isinstance(c, dict):
            continue
        status = str(c.get("status") or "").lower()
        if status not in ("analyzed", "proposed"):
            continue
        comps = c.get("cost_components_usd")
        plan["comparisons"].append({
            "status": status,
            "comparison_id": c.get("comparison_id") or None,
            "arms": _strs(c.get("arms")),
            "varied": _strs(c.get("varied")),
            "held_fixed": _strs(c.get("held_fixed")),
            "finding": c.get("finding") or None,
            "decision_rule": c.get("decision_rule") or None,
            "cost_components_usd": [float(v) for v in comps if _num(v) is not None] if comps else None,
            "fits_deadline": c.get("fits_deadline") if isinstance(c.get("fits_deadline"), bool) else None,
        })
    for e in raw.get("extra_evidence_refs") or []:
        if isinstance(e, dict) and e.get("source_id") and e.get("detail"):
            plan["extra_evidence_refs"].append({"source_id": str(e["source_id"]), "detail": str(e["detail"])})
    return plan

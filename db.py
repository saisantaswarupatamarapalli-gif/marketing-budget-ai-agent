"""Read-only data access, as_of filtering and deterministic metric math.

Everything the LLM sees about numbers is computed here, never by the model.
Hidden-by-design: any report published after `as_of` is exposed only as "pending, expected on <date>";
its values are never returned.
"""
from __future__ import annotations

import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

import config

STATUS_ORDER = ["confirmed", "partial_window", "pending", "unavailable"]
INF = math.inf


# ------------------------------------------------------------------------------ small helpers
def d10(value: Any) -> str:
    """ISO date prefix ('YYYY-MM-DD'); empty string for None."""
    return (str(value) if value is not None else "")[:10]


def worst(statuses: list[str]) -> str:
    if not statuses:
        return "unavailable"
    return max(statuses, key=lambda s: STATUS_ORDER.index(s))


def fmt_ms(ms: int) -> str:
    s = int(ms) // 1000
    return f"{s // 60:02d}:{s % 60:02d}"


def money(x: float | None) -> float | None:
    return None if x is None else round(float(x), 2)


def floor2(x: float) -> float:
    return math.floor(x * 100 + 1e-9) / 100


def compare(value: float, operator: str, limit: float) -> bool:
    eps = 1e-9
    if operator == "<=":
        return value <= limit + eps
    if operator == ">=":
        return value >= limit - eps
    if operator == "<":
        return value < limit - eps
    if operator == ">":
        return value > limit + eps
    raise ValueError(f"unsupported operator {operator!r}")


class _DB:
    """One lazily opened read-only connection per thread."""

    def __init__(self, path: Path):
        self.path = path
        self._local = threading.local()

    def rows(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return [dict(r) for r in conn.execute(sql, list(params))]


def _in(values: list[str]) -> str:
    return ",".join("?" for _ in values) or "NULL"


# ------------------------------------------------------------------------------ request parsing
def _opt_float(v: Any) -> float | None:
    if v is None or str(v).strip() == "":
        return None
    return float(v)


def parse_request(row: dict[str, str]) -> dict[str, Any]:
    return {
        "case_id": row["case_id"],
        "campaign_id": row["campaign_id"],
        "question": row["question"],
        "as_of": d10(row["as_of"]),
        "decision_deadline": d10(row["decision_deadline"]),
        "budget_usd": float(row["budget_usd"]),
        "objective": row["objective"],
        "success_event": row["success_event"],
        "outcome_value_usd": _opt_float(row.get("outcome_value_usd")),
        "incentive_cost_usd": _opt_float(row.get("incentive_cost_usd")),
        "secondary_metric": row["secondary_metric"],
        "secondary_operator": row["secondary_operator"],
        "secondary_limit": float(row["secondary_limit_pct"]),
    }


# ------------------------------------------------------------------------------ per-delivery resolution
def _latest(rows: list[dict], as_of: str):
    """Split rows into (latest visible row, earliest future row) by reported_on."""
    visible = [r for r in rows if d10(r["reported_on"]) <= as_of]
    future = [r for r in rows if d10(r["reported_on"]) > as_of]
    best = max(visible, key=lambda r: (d10(r["reported_on"]), r.get("report_id", ""))) if visible else None
    nxt = min(future, key=lambda r: (d10(r["reported_on"]), r.get("report_id", ""))) if future else None
    return best, nxt


def resolve_outcome(rows: list[dict], as_of: str) -> dict[str, Any]:
    """Outcome count for one delivery at the cutoff. Future snapshots only yield an expected date."""
    best, nxt = _latest(rows, as_of)
    out = {"count": None, "status": "unavailable", "report_id": None, "expected_on": None, "settles_on": None}
    if best is None:
        if nxt:
            out.update(status="pending", report_id=nxt["report_id"], expected_on=d10(nxt["reported_on"]))
        return out
    out["report_id"] = best["report_id"]
    out["settles_on"] = d10(best.get("settles_on")) or None
    if best["count"] is None:
        exp = out["settles_on"] or (d10(nxt["reported_on"]) if nxt else None)
        out.update(status="pending" if exp else "unavailable", expected_on=exp)
        return out
    out["count"] = int(best["count"])
    if out["settles_on"] and out["settles_on"] > as_of:
        out.update(status="partial_window", expected_on=out["settles_on"])
    else:
        out["status"] = "confirmed"
    return out


def resolve_secondary(rows: list[dict], as_of: str) -> dict[str, Any]:
    best, nxt = _latest(rows, as_of)
    out = {"numerator": None, "denominator": None, "window_days": None, "status": "unavailable",
           "report_id": None, "expected_on": None, "settles_on": None}
    if best is None:
        if nxt:
            out.update(status="pending", report_id=nxt["report_id"], expected_on=d10(nxt["reported_on"]),
                       window_days=nxt.get("window_days"))
        return out
    out.update(report_id=best["report_id"], window_days=best.get("window_days"),
               settles_on=d10(best.get("settles_on")) or None)
    if best["numerator"] is None or best["denominator"] is None:
        exp = out["settles_on"] or (d10(nxt["reported_on"]) if nxt else None)
        out.update(status="pending" if exp else "unavailable", expected_on=exp)
        return out
    out["numerator"], out["denominator"] = int(best["numerator"]), int(best["denominator"])
    if out["denominator"] == 0:
        out["status"] = "unavailable"
    elif out["settles_on"] and out["settles_on"] > as_of:
        out.update(status="partial_window", expected_on=out["settles_on"])
    else:
        out["status"] = "confirmed"
    return out


# ------------------------------------------------------------------------------ pooled metrics
def pool_metrics(req: dict, dels: list[dict], info: dict[str, dict]) -> dict[str, Any]:
    """Pool several deliveries (a placement or an A/B arm) into primary + secondary metrics."""
    spend = round(sum(float(d["spend_usd"] or 0) for d in dels), 2)
    total = {k: sum(int(d[k] or 0) for d in dels) for k in ("impressions", "clicks", "interactions", "video_starts")}

    ostat = [info[d["delivery_id"]]["outcome"]["status"] for d in dels]
    counts = [info[d["delivery_id"]]["outcome"]["count"] for d in dels]
    o_status = worst(ostat)
    outcomes = sum(counts) if o_status in ("confirmed", "partial_window") and all(c is not None for c in counts) else None
    o_exp = sorted({info[d["delivery_id"]]["outcome"]["expected_on"] for d in dels
                    if info[d["delivery_id"]]["outcome"]["expected_on"]})

    name = req["objective"]
    unit = "count" if name == "max_confirmed_outcomes" else "USD"
    value, p_status = None, o_status
    cpo = None
    if outcomes is not None:
        if outcomes > 0:
            cpo = round(spend / outcomes, 2)
        if name == "cost_per_outcome":
            if outcomes > 0:
                value = cpo
            else:
                p_status = "unavailable"
        elif name == "net_value":
            ov = req.get("outcome_value_usd")
            if ov is None:
                p_status = "unavailable"
            else:
                value = round(outcomes * (ov - (req.get("incentive_cost_usd") or 0.0)) - spend, 2)
        elif name == "max_confirmed_outcomes":
            value = outcomes
        else:
            p_status = "unavailable"

    sstat = [info[d["delivery_id"]]["secondary"]["status"] for d in dels]
    s_status = worst(sstat)
    nums = [info[d["delivery_id"]]["secondary"]["numerator"] for d in dels]
    dens = [info[d["delivery_id"]]["secondary"]["denominator"] for d in dels]
    s_value = s_num = s_den = None
    meets = None
    if s_status in ("confirmed", "partial_window") and all(n is not None for n in nums):
        s_num, s_den = sum(nums), sum(dens)
        if s_den > 0:
            ratio = 100.0 * s_num / s_den
            s_value = round(ratio, 2)
            if s_status == "confirmed":
                meets = compare(ratio, req["secondary_operator"], req["secondary_limit"])
        else:
            s_status = "unavailable"
    s_exp = sorted({info[d["delivery_id"]]["secondary"]["expected_on"] for d in dels
                    if info[d["delivery_id"]]["secondary"]["expected_on"]})
    windows = sorted({info[d["delivery_id"]]["secondary"]["window_days"] for d in dels
                      if info[d["delivery_id"]]["secondary"]["window_days"] is not None})

    return {
        "spend_usd": spend, **total,
        "outcomes": outcomes,
        "cost_per_outcome_observed": cpo,
        "primary": {"name": name, "value": value, "unit": unit, "status": p_status},
        "secondary": {"name": req["secondary_metric"], "value": s_value, "unit": "percent", "status": s_status,
                      "operator": req["secondary_operator"], "limit": _clean(req["secondary_limit"]),
                      "meets_limit": meets, "numerator": s_num, "denominator": s_den,
                      "window_days": windows},
        "outcome_report_ids": [info[d["delivery_id"]]["outcome"]["report_id"] for d in dels
                               if info[d["delivery_id"]]["outcome"]["report_id"]],
        "secondary_report_ids": [info[d["delivery_id"]]["secondary"]["report_id"] for d in dels
                                 if info[d["delivery_id"]]["secondary"]["report_id"]],
        "outcome_expected_on": o_exp, "secondary_expected_on": s_exp,
    }


def _clean(x: float):
    return int(x) if float(x).is_integer() else x


# ------------------------------------------------------------------------------ dataset
class Dataset:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root or config.DATASET_DIR)
        r = self.root
        self.ab = _DB(r / "ab_tests.sqlite")
        self.limits = _DB(r / "ad_limits.sqlite")
        self.ads = _DB(r / "ads.sqlite")
        self.scopes = _DB(r / "case_scopes.sqlite")
        self.delivery = _DB(r / "delivery_report.sqlite")
        self.outcomes = _DB(r / "outcome_reports.sqlite")
        self.secondary = _DB(r / "secondary_reports.sqlite")
        self.segments = _DB(r / "video_segment_metrics.sqlite")
        self._briefs: dict[str, str] | None = None
        self._lock = threading.Lock()

    # -- briefs ------------------------------------------------------------------------------
    def brief(self, campaign_id: str) -> str:
        with self._lock:
            if self._briefs is None:
                self._briefs = {}
                for p in sorted((self.root / "campaign_briefs").glob("*.md")):
                    text = p.read_text(encoding="utf-8", errors="replace")
                    m = re.search(r"Campaign ID\*{0,2}\s*`([^`]+)`", text)
                    if m:
                        self._briefs[m.group(1)] = text
        return self._briefs.get(campaign_id, "")

    # -- the full case bundle ------------------------------------------------------------------
    def build_case(self, req: dict[str, Any]) -> "CaseData":
        as_of = req["as_of"]
        scopes = self.scopes.rows("SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", [req["case_id"]])
        scope_ids = [s["scope_id"] for s in scopes]
        dels = self.delivery.rows(
            f"SELECT * FROM delivery_report WHERE scope_id IN ({_in(scope_ids)}) AND delivery_date <= ? "
            "ORDER BY delivery_date, delivery_id", scope_ids + [as_of]) if scope_ids else []
        del_ids = [d["delivery_id"] for d in dels]
        ad_ids = sorted({d["ad_id"] for d in dels})
        ads = {a["ad_id"]: a for a in self.ads.rows(
            f"SELECT * FROM ads WHERE ad_id IN ({_in(ad_ids)})", ad_ids)} if ad_ids else {}
        out_rows = self.outcomes.rows(
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({_in(del_ids)}) ORDER BY report_id", del_ids) if del_ids else []
        sec_rows = self.secondary.rows(
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({_in(del_ids)}) ORDER BY report_id", del_ids) if del_ids else []
        all_limits = self.limits.rows(
            f"SELECT * FROM ad_limits WHERE scope_id IN ({_in(scope_ids)}) ORDER BY limit_id", scope_ids) if scope_ids else []
        ab_rows = self.ab.rows(
            f"SELECT * FROM ab_tests WHERE delivery_id IN ({_in(del_ids)}) ORDER BY comparison_id, arm_id, delivery_id",
            del_ids) if del_ids else []
        seg_rows = self.segments.rows(
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({_in(del_ids)}) "
            "ORDER BY delivery_id, segment_start_ms", del_ids) if del_ids else []
        return CaseData(self, req, self.brief(req["campaign_id"]), scopes, dels, ads, out_rows, sec_rows,
                        all_limits, ab_rows, seg_rows)


class CaseData:
    """All evidence for one case, already filtered to the cutoff, plus deterministic analytics."""

    def __init__(self, ds: Dataset, req, brief, scopes, dels, ads, out_rows, sec_rows, all_limits, ab_rows, seg_rows):
        self.ds, self.req, self.brief = ds, req, brief
        as_of = req["as_of"]
        self.scopes = {s["scope_id"]: s for s in scopes}
        self.deliveries = {d["delivery_id"]: d for d in dels}
        self.ads = ads

        # -- per-delivery resolution of outcome / secondary / funnel ----------------------------
        out_by: dict[str, list] = {}
        for r in out_rows:
            out_by.setdefault(r["delivery_id"], []).append(r)
        sec_by: dict[str, list] = {}
        for r in sec_rows:
            sec_by.setdefault(r["delivery_id"], []).append(r)
        self.info: dict[str, dict] = {}
        self.other_secondary: dict[str, list] = {}
        for did in self.deliveries:
            rows = out_by.get(did, [])
            primary_rows = [r for r in rows if r["event"] == req["success_event"] and r["stage"] == "outcome"]
            funnel: dict[str, int | None] = {}
            for ev in sorted({r["event"] for r in rows} - {req["success_event"]}):
                best, _ = _latest([r for r in rows if r["event"] == ev], as_of)
                funnel[ev] = None if best is None else best["count"]
            srows = [r for r in sec_by.get(did, []) if r["metric"] == req["secondary_metric"]]
            self.other_secondary[did] = sorted({r["metric"] for r in sec_by.get(did, [])} - {req["secondary_metric"]})
            self.info[did] = {"outcome": resolve_outcome(primary_rows, as_of),
                              "secondary": resolve_secondary(srows, as_of), "funnel": funnel,
                              "other_outcome_events": sorted({r["event"] for r in rows if r["stage"] == "outcome"}
                                                             - {req["success_event"]})}
        self._out_rows, self._sec_rows = out_rows, sec_rows

        # -- ad limits: only rows in force and reported by the cutoff -----------------------------
        self.limits = [l for l in all_limits if d10(l["effective_on"]) <= as_of and d10(l["reported_on"]) <= as_of]

        # -- A/B tests: visible once every row has been reported -----------------------------------
        self.ab_tests = self._build_ab(ab_rows)

        # -- video segments ----------------------------------------------------------------------------
        self.segments = []
        for s in seg_rows:
            if d10(s["reported_on"]) > as_of:
                continue
            start, end = fmt_ms(s["segment_start_ms"]), fmt_ms(s["segment_end_ms"])
            ps, pe, clicks = s["playbacks_at_start"], s["playbacks_at_end"], s["cta_clicks"]
            d = self.deliveries[s["delivery_id"]]
            self.segments.append({
                "segment_report_id": s["segment_report_id"], "delivery_id": s["delivery_id"], "ad_id": d["ad_id"],
                "window": f"{start}\u2013{end}", "start_ms": s["segment_start_ms"], "end_ms": s["segment_end_ms"],
                "playbacks_at_start": ps, "playbacks_at_end": pe,
                "retention_pct": round(100 * pe / ps, 2) if ps else None,
                "cta_clicks": clicks,
                "cta_clicks_per_100_start_playbacks": round(100 * clicks / ps, 2) if (ps and clicks is not None) else None,
            })

        self.groups = self._build_groups()
        self.visible_ids = self._collect_ids()

    # -- A/B ---------------------------------------------------------------------------------------------
    def _build_ab(self, ab_rows):
        as_of = self.req["as_of"]
        tests: dict[str, list] = {}
        for r in ab_rows:
            tests.setdefault(r["comparison_id"], []).append(r)
        result = []
        for cid, rows in sorted(tests.items()):
            if any(d10(r["reported_on"]) > as_of for r in rows):
                continue  # not completed by the cutoff
            arms: dict[str, list] = {}
            for r in rows:
                arms.setdefault(r["arm_id"], []).append(r)
            arm_out = []
            for arm_id, arows in sorted(arms.items()):
                dl = [self.deliveries[r["delivery_id"]] for r in arows if r["delivery_id"] in self.deliveries]
                m = pool_metrics(self.req, dl, self.info) if dl else None
                arm_out.append({
                    "arm_id": arm_id, "delivery_ids": [r["delivery_id"] for r in arows],
                    "ad_ids": sorted({d["ad_id"] for d in dl}), "scope_ids": sorted({d["scope_id"] for d in dl}),
                    "assignment_method": arows[0]["assignment_method"], "changed_element": arows[0]["changed_element"],
                    "held_fixed": arows[0]["held_fixed"], "metrics": _arm_view(m),
                })
            result.append({"comparison_id": cid, "reported_on": max(d10(r["reported_on"]) for r in rows), "arms": arm_out})
        return result

    # -- caps ------------------------------------------------------------------------------------------------
    def _limit_row(self, scope_id: str, ad_id: str):
        rows = [l for l in self.limits if l["scope_id"] == scope_id and l["ad_id"] == ad_id]
        return max(rows, key=lambda l: (d10(l["effective_on"]), d10(l["reported_on"]), l["limit_id"])) if rows else None

    # -- groups = (ad, scope) placements ----------------------------------------------------------------------
    def _build_groups(self):
        req = self.req
        by: dict[tuple[str, str], list] = {}
        for d in self.deliveries.values():
            by.setdefault((d["ad_id"], d["scope_id"]), []).append(d)
        groups = []
        for (ad_id, scope_id), dl in sorted(by.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            ad, scope = self.ads.get(ad_id, {}), self.scopes[scope_id]
            m = pool_metrics(req, dl, self.info)
            funnel: dict[str, int] = {}
            for d in dl:
                for ev, c in self.info[d["delivery_id"]]["funnel"].items():
                    if c is not None:
                        funnel[ev] = funnel.get(ev, 0) + int(c)
            is_client = ad.get("ad_source") == config.CLIENT_AD_SOURCE and ad.get("campaign_id") == req["campaign_id"]
            eligible = bool(scope.get("eligible"))
            lim = self._limit_row(scope_id, ad_id)
            scope_cap = INF if scope.get("max_spend_usd") is None else float(scope["max_spend_usd"])
            ad_cap = INF if (lim is None or lim["max_spend_usd"] is None) else float(lim["max_spend_usd"])
            cap_cap = INF
            if lim is not None and lim["remaining_capacity"] is not None and config.CAPACITY_AS_SPEND_CAP:
                cpo = m["cost_per_outcome_observed"]
                cap_cap = floor2(lim["remaining_capacity"] * cpo) if cpo else 0.0
            group_cap = min(ad_cap, cap_cap, scope_cap)

            reasons = []
            if not is_client:
                reasons.append("peer ad: benchmark only, not bookable")
            if not eligible:
                reasons.append("scope is not eligible for booking")
            if m["primary"]["status"] != "confirmed" or m["primary"]["value"] is None:
                reasons.append(f"primary metric is {m['primary']['status']}")
            if m["secondary"]["status"] != "confirmed":
                reasons.append(f"secondary metric is {m['secondary']['status']}")
            elif m["secondary"]["meets_limit"] is False:
                reasons.append("secondary metric misses the client limit")
            if group_cap <= 0:
                reasons.append("no spend allowed by caps")
            if req["objective"] == "max_confirmed_outcomes" and not m["outcomes"]:
                reasons.append("no confirmed outcomes")

            spend = m["spend_usd"]
            net_per_dollar = None
            if req["objective"] == "net_value" and m["primary"]["value"] is not None and spend:
                net_per_dollar = round(m["primary"]["value"] / spend, 4)
            groups.append({
                "ad_variant_id": ad_id, "scope_id": scope_id, "ad_source": ad.get("ad_source"), "brand": ad.get("brand"),
                "is_client_ad": is_client, "scope_eligible": eligible, "delivery_ids": [d["delivery_id"] for d in dl],
                **m, "funnel": funnel, "net_value_per_dollar_spend": net_per_dollar,
                "caps": {
                    "scope_cap_usd": None if scope_cap == INF else scope_cap,
                    "ad_limit_usd": None if ad_cap == INF else ad_cap,
                    "remaining_capacity_outcomes": None if lim is None else lim["remaining_capacity"],
                    "capacity_as_spend_usd": None if cap_cap == INF else cap_cap,
                    "limit_id": None if lim is None else lim["limit_id"],
                    "limit_reason": None if lim is None else lim["reason"],
                    "effective_cap_usd": None if group_cap == INF else group_cap,
                },
                "fundable": not reasons, "block_reasons": reasons,
                "other_outcome_events_seen": sorted({e for d in dl for e in self.info[d["delivery_id"]]["other_outcome_events"]}),
                "other_secondary_metrics_seen": sorted({e for d in dl for e in self.other_secondary.get(d["delivery_id"], [])}),
            })
        return groups

    def group(self, ad_id: str, scope_id: str):
        for g in self.groups:
            if g["ad_variant_id"] == ad_id and g["scope_id"] == scope_id:
                return g
        return None

    def scope_cap(self, scope_id: str) -> float:
        cap = self.scopes.get(scope_id, {}).get("max_spend_usd")
        return INF if cap is None else float(cap)

    # -- ranking & baseline plan -------------------------------------------------------------------------------
    def rank_key(self, g: dict):
        obj = self.req["objective"]
        if obj == "cost_per_outcome":
            return (g["primary"]["value"],)
        if obj == "net_value":
            return (-(g["net_value_per_dollar_spend"] or -1e9), -g["primary"]["value"])
        return (-(g["outcomes"] or 0), g["cost_per_outcome_observed"] or 1e9)

    def baseline_plan(self) -> list[dict]:
        """Greedy plan: fundable placements, best first, clipped by caps and the remaining budget."""
        left = self.req["budget_usd"]
        scope_left: dict[str, float] = {}
        plan = []
        for g in sorted([g for g in self.groups if g["fundable"]], key=self.rank_key):
            sid = g["scope_id"]
            scope_left.setdefault(sid, self.scope_cap(sid))
            cap = INF if g["caps"]["effective_cap_usd"] is None else g["caps"]["effective_cap_usd"]
            amt = floor2(min(cap, scope_left[sid], left))
            if amt >= 1:
                plan.append({"ad_variant_id": g["ad_variant_id"], "scope_id": sid, "allocation_usd": amt})
                left = round(left - amt, 2)
                scope_left[sid] = scope_left[sid] - amt
        return plan

    # -- ids ----------------------------------------------------------------------------------------------------------
    def _collect_ids(self) -> set[str]:
        ids = {self.req["case_id"], *self.scopes, *self.deliveries, *self.ads}
        ids |= {r["report_id"] for r in self._out_rows} | {r["report_id"] for r in self._sec_rows}
        ids |= {l["limit_id"] for l in self.limits}
        ids |= {t["comparison_id"] for t in self.ab_tests}
        ids |= {s["segment_report_id"] for s in self.segments}
        return ids

    # -- views for the LLM ------------------------------------------------------------------------------------------------
    def dossier(self) -> dict[str, Any]:
        req = self.req
        scope_keys = ("scope_id", "country", "region", "audience", "platform", "channel", "device", "os",
                      "language", "age_band", "eligible", "max_spend_usd")
        ad_keys = ("ad_id", "ad_source", "brand", "ad_copy", "cta", "media_path")
        return {
            "request": {**req, "secondary_limit": _clean(req["secondary_limit"])},
            "brief_markdown": self.brief,
            "scopes": [{k: s.get(k) for k in scope_keys} for s in self.scopes.values()],
            "placements": self.groups,
            "deliveries": [{**{k: d[k] for k in ("delivery_id", "ad_id", "scope_id", "delivery_date", "impressions",
                                                  "clicks", "interactions", "video_starts", "spend_usd")}}
                           for d in self.deliveries.values()],
            "ads": [{k: a.get(k) for k in ad_keys} for a in self.ads.values()],
            "ab_tests": self.ab_tests,
            "video_segments": self.segments,
            "baseline_plan": self.baseline_plan(),
        }

    def delivery_detail(self, delivery_id: str) -> dict[str, Any]:
        d = self.deliveries.get(delivery_id)
        if d is None:
            return {"error": f"unknown delivery_id {delivery_id!r} for this case"}
        as_of = self.req["as_of"]

        def vis(r):  # hide values of reports published after the cutoff
            if d10(r["reported_on"]) > as_of:
                return {"report_id": r["report_id"], "status": "pending", "expected_on": d10(r["reported_on"])}
            return {k: v for k, v in r.items() if k != "delivery_id"}
        return {
            "delivery": d, "resolved": self.info[delivery_id],
            "outcome_reports": [vis(r) for r in self._out_rows if r["delivery_id"] == delivery_id],
            "secondary_reports": [vis(r) for r in self._sec_rows if r["delivery_id"] == delivery_id],
        }


def _arm_view(m: dict | None) -> dict | None:
    if m is None:
        return None
    keep = ("spend_usd", "impressions", "clicks", "outcomes", "primary", "secondary",
            "outcome_report_ids", "secondary_report_ids", "outcome_expected_on", "secondary_expected_on")
    return {k: m[k] for k in keep}

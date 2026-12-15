"""Entry point.

  py code/main.py --sample                  run the 37 sample requests, compare with dataset/sample_output.csv
  py code/main.py --full                    run all 500 requests and write output.csv at the repo root
  py code/main.py --dossier case_01         print the evidence dossier for one case (no model call)
  add --offline to skip the model and use the rule-based baseline (pipeline test only, NOT for submission)
  add --cases case_01,case_13 / --limit 5 / --workers 4 / --resume to control a run
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from agent import run_case  # noqa: E402
from db import Dataset, parse_request  # noqa: E402


def read_requests(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [parse_request(r) for r in csv.DictReader(f)]


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(config.OUTPUT_COLUMNS)
        for r in rows:
            w.writerow([r[c] for c in config.OUTPUT_COLUMNS])


def load_trace_row(case_id: str):
    p = config.TRACE_DIR / f"{case_id}.json"
    if p.exists():
        try:
            t = json.loads(p.read_text(encoding="utf-8"))
            if "error" not in t and t.get("row"):
                return t["row"]
        except ValueError:
            return None
    return None


# ------------------------------------------------------------------------------ sample comparison
def compare_with_sample(rows: dict[str, dict], sample_path: Path) -> None:
    with open(sample_path, newline="", encoding="utf-8-sig") as f:
        gold = {r["case_id"]: r for r in csv.DictReader(f)}

    def allocs(r):
        return {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in json.loads(r["allocations_json"])}

    def metrics(r):
        return {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(r["decision_metrics_json"])}

    exact = same_set = unalloc_ok = metric_ok = metric_n = 0
    print(f"\n{'case':<10}{'alloc exact':<13}{'same placements':<17}{'unalloc':<10}{'metrics match':<15}notes")
    for cid, mine in rows.items():
        g = gold.get(cid)
        if not g:
            continue
        a, b = allocs(mine), allocs(g)
        e, s = a == b, set(a) == set(b)
        u = abs(float(mine["unallocated_budget_usd"]) - float(g["unallocated_budget_usd"])) < 0.01
        ma, mb = metrics(mine), metrics(g)
        agree = tot = 0
        for k, gm in mb.items():
            if k in ma:
                tot += 1
                x, y = ma[k], gm
                if (x["primary"]["value"] == y["primary"]["value"] and x["secondary"]["status"] == y["secondary"]["status"]
                        and x["secondary"]["meets_limit"] == y["secondary"]["meets_limit"]):
                    agree += 1
        exact += e; same_set += s; unalloc_ok += u; metric_ok += agree; metric_n += tot
        note = "" if e else f"mine={sorted(a.items())} gold={sorted(b.items())}"
        print(f"{cid:<10}{str(e):<13}{str(s):<17}{str(u):<10}{f'{agree}/{tot}':<15}{note[:110]}")
    n = len([c for c in rows if c in gold])
    print(f"\nSAMPLE SUMMARY ({n} cases): exact allocations {exact}/{n}, same placement set {same_set}/{n}, "
          f"unallocated equal {unalloc_ok}/{n}, metric rows matching {metric_ok}/{metric_n}")


# ------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sample", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--dossier", metavar="CASE_ID")
    ap.add_argument("--offline", action="store_true", help="no model calls (baseline plan only)")
    ap.add_argument("--cases", help="comma-separated case ids")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="reuse finished traces instead of re-running those cases")
    ap.add_argument("--dataset", type=Path, default=config.DATASET_DIR)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    ds = Dataset(args.dataset)
    req_file = "sample_marketing_requests.csv" if (args.sample or args.dossier) and \
        (args.dataset / "sample_marketing_requests.csv").exists() else "marketing_requests.csv"
    if args.dossier:  # look in both files
        reqs = [r for f in ("marketing_requests.csv", "sample_marketing_requests.csv")
                if (args.dataset / f).exists() for r in read_requests(args.dataset / f)]
        req = next((r for r in reqs if r["case_id"] == args.dossier), None)
        if not req:
            print(f"{args.dossier} not found")
            return 1
        print(json.dumps(ds.build_case(req).dossier(), ensure_ascii=False, indent=1, default=str))
        return 0

    requests = read_requests(args.dataset / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv"))
    if args.cases:
        wanted = set(args.cases.split(","))
        requests = [r for r in requests if r["case_id"] in wanted]
    if args.limit:
        requests = requests[: args.limit]

    llm = None
    if not args.offline:
        from llm_client import GeminiClient
        llm = GeminiClient()
    if not args.resume and not args.cases and not args.limit:
        config.USAGE_LOG.unlink(missing_ok=True)  # a full run starts a fresh usage log
        config.USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    todo = []
    for r in requests:
        cached = load_trace_row(r["case_id"]) if args.resume else None
        if cached:
            results[r["case_id"]] = cached
        else:
            todo.append(r)
    print(f"{len(requests)} requests, {len(results)} resumed, {len(todo)} to run "
          f"({'offline baseline' if llm is None else config.MODEL}), {args.workers} workers")

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(run_case, r, ds, llm, config.TRACE_DIR): r["case_id"] for r in todo}
        for fut in as_completed(futs):
            cid = futs[fut]
            res = fut.result()
            results[cid] = res["row"]
            done += 1
            flag = "ERROR " + res["trace"]["error"][:80] if "error" in res["trace"] else (
                "check: " + "; ".join(res["trace"]["row_problems"])[:100] if res["trace"].get("row_problems") else "ok")
            print(f"[{done}/{len(todo)}] {cid}: {flag}")

    ordered = [results[r["case_id"]] for r in requests]
    out = args.out or (config.OUTPUT_CSV if args.full else config.REPO_ROOT / "output_sample.csv")
    write_csv(ordered, out)
    print(f"wrote {len(ordered)} rows to {out}")
    if args.sample:
        compare_with_sample(results, args.dataset / "sample_output.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
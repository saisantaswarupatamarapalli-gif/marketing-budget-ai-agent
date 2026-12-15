"""Central settings. Everything here can be overridden with environment variables or code/.env."""
from __future__ import annotations

import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = Path(os.getenv("DATASET_DIR", str(REPO_ROOT / "dataset")))
EVAL_DIR = CODE_DIR / "evaluation"
TRACE_DIR = EVAL_DIR / "traces"
USAGE_LOG = EVAL_DIR / "usage_log.jsonl"
OUTPUT_CSV = REPO_ROOT / "output.csv"

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

# ads.ad_source value that marks the client's own ads (everything else is a peer/competitor ad).
CLIENT_AD_SOURCE = os.getenv("CLIENT_AD_SOURCE", "campaign")

# --- model settings -------------------------------------------------------------------------
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TEMPERATURE = 0.0
THINKING_BUDGET = os.getenv("GEMINI_THINKING_BUDGET", "2048")  # "" = model default
MAX_TOOL_STEPS = 6          # tool-loop turns per case
MAX_MEDIA_PER_CASE = 3      # images/videos attached per case (cost guard)
INLINE_MEDIA_LIMIT_BYTES = 15 * 1024 * 1024
MAX_RETRIES = 6

# Prices (USD per 1M tokens) used only by the usage report. Fill in from the provider's price page.
PRICE_INPUT_PER_M = float(os.getenv("PRICE_INPUT_PER_M", "0") or 0)
PRICE_OUTPUT_PER_M = float(os.getenv("PRICE_OUTPUT_PER_M", "0") or 0)

# --- business-rule assumptions (verify with --sample) ----------------------------------------
# ad_limits.remaining_capacity is a count of outcomes the placement can still fulfil. When True it is
# turned into a spend cap using the ad's observed cost per outcome.
CAPACITY_AS_SPEND_CAP = True

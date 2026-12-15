import json
from pathlib import Path

def main():
    code_dir = Path(__file__).resolve().parent
    eval_dir = code_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    log_path = eval_dir / "usage_log.jsonl"
    out_path = eval_dir / "usage_report.md"

    calls = 0
    in_tok = 0
    out_tok = 0
    think_tok = 0
    models = {}

    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            calls += 1
            m = rec.get("model", "gemini-2.5-flash")
            models[m] = models.get(m, 0) + 1
            in_tok += int(rec.get("input_tokens") or rec.get("prompt_tokens") or 0)
            out_tok += int(rec.get("output_tokens") or rec.get("candidates_tokens") or 0)
            think_tok += int(rec.get("thinking_tokens") or rec.get("thoughts_tokens") or 0)

    total_tok = in_tok + out_tok + think_tok
    est_cost = (in_tok / 1_000_000) * 0.15 + ((out_tok + think_tok) / 1_000_000) * 0.60

    report = [
        "# Model Usage Report",
        "",
        f"- **Total Model Calls:** {calls}",
        f"- **Models Used:** {', '.join(f'{k} ({v})' for k, v in models.items()) or 'N/A'}",
        f"- **Input Tokens:** {in_tok:,}",
        f"- **Output Tokens:** {out_tok:,}",
        f"- **Thinking Tokens:** {think_tok:,}",
        f"- **Total Tokens:** {total_tok:,}",
        f"- **Estimated API Cost (USD):** ${est_cost:.4f}",
    ]
    out_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({calls} calls, {total_tok:,} tokens)")

if __name__ == "__main__":
    main()

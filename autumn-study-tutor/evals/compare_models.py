"""Compare candidate LLMs on this task, on *your* hardware.

    python evals/compare_models.py                       # default candidates
    python evals/compare_models.py --models qwen3.5:2b gemma4:e2b

Each candidate is put in the fast AND strong tiers (the judge stays fixed, so scores are
comparable), then the routing, grading and qa suites run. Output: a ranked markdown
table in evals/results/model-comparison.md.

Selection criteria (weights), chosen for a CPU-only study tutor:
  quality 45 %  (routing acc, grading acc, QA keyword recall, judge faithfulness)
  speed   25 %  (p50 seconds per QA turn; a learner gives up after ~30-60 s)
  JSON    15 %  (structured-output failure rate: the whole graph depends on it)
  memory  15 %  (RAM the model takes in Ollama; 16 GB shared with the OS and browser)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

CANDIDATES = ["qwen3.5:2b", "qwen3.5:4b", "gemma4:e2b", "phi4-mini", "llama3.2:3b"]


def ram_gb(model: str, base: str) -> float:
    try:
        for m in httpx.get(f"{base}/api/ps", timeout=5).json().get("models", []):
            if m["name"].startswith(model):
                return m.get("size", 0) / 1e9
    except Exception:
        pass
    return 0.0


def _total(counter) -> float:
    return sum(s.value for m in counter.collect() for s in m.samples if s.name.endswith("_total"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=CANDIDATES)
    ap.add_argument("--suites", nargs="+", default=["routing", "grading", "qa"])
    args = ap.parse_args()
    import run_evals
    from tutor.observability import JSON_FAILURES, LLM_CALLS
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    rows = []
    for model in args.models:
        print(f"\n=== {model} ===")
        os.environ["TUTOR_MODEL_FAST"] = os.environ["TUTOR_MODEL_STRONG"] = model
        JSON_FAILURES.clear()
        LLM_CALLS.clear()
        res = run_evals.run(args.suites, label=model.replace(":", "_"))
        run_evals.save(res)
        calls = _total(LLM_CALLS)
        rows.append({"model": model, **res["metrics"],
                     "json_fail_rate": _total(JSON_FAILURES) / calls if calls else 0.0,
                     "ram_gb": ram_gb(model, base)})

    def norm(v, lo, hi):
        return max(0.0, min(1.0, (v - lo) / (hi - lo)))

    for r in rows:
        quality = (r.get("routing_accuracy", 0) + r.get("grading_accuracy", 0) + r.get("qa_keyword_recall", 0)
                   + (r.get("qa_faithfulness", 1) - 1) / 4) / 4
        speed = 1 - norm(r.get("latency_p50_seconds", 60), 5, 90)
        js = 1 - min(1.0, r["json_fail_rate"] * 5)
        mem = 1 - norm(r["ram_gb"] or 4, 1, 8)
        r["score"] = round(100 * (0.45 * quality + 0.25 * speed + 0.15 * js + 0.15 * mem), 1)
    rows.sort(key=lambda r: -r["score"])
    cols = ["model", "score", "routing_accuracy", "grading_accuracy", "qa_keyword_recall", "qa_faithfulness",
            "latency_p50_seconds", "json_fail_rate", "ram_gb"]
    lines = ["# Model comparison", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(f"{r.get(c, 0):.2f}" if isinstance(r.get(c), float) else str(r.get(c, ""))
                                       for c in cols) + " |")
    out = ROOT / "evals" / "results" / "model-comparison.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + f"\n\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

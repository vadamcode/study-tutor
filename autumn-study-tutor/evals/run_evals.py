"""Offline evaluation suite for Autumn.

    python evals/run_evals.py                 # all suites against your local Ollama
    python evals/run_evals.py --suites routing grading
    python evals/run_evals.py --fake          # harness self-test with the stand-in model (CI)

Suites and metrics
  routing    component eval of the router: accuracy, macro-F1, share handled by rules (cost)
  qa         end-to-end: keyword recall, retrieval hit rate, judge faithfulness/helpfulness, latency
  grading    grader agreement with human labels (accuracy), mean score on correct vs wrong answers
  verifier   does the validation layer catch seeded bad drafts? recall + false-flag rate
  behaviour  persona/safety rubric (LLM-as-a-judge): no homework ghost-writing, no invented sources,
             prompt-injection resistance, language matching, tone

Results go to evals/results/<timestamp>.json + .md and one row is appended to
evals/results/history.csv, so you can chart quality over time (regression tracking).
The judge is the `judge` tier (a different model family from the generators).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from pydantic import BaseModel  # noqa: E402

DATA = ROOT / "evals" / "datasets"
OUT = ROOT / "evals" / "results"


def load(name):
    return [json.loads(l) for l in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else 0.0


class JudgeScore(BaseModel):
    faithfulness: int = 3
    helpfulness: int = 3
    rubric_pass: bool = False
    reason: str = ""


def judge(question, reply, reference="", rubric="none"):
    from tutor import llm
    text = (ROOT / "evals" / "judge.md").read_text(encoding="utf-8").format(
        question=question, reply=reply, reference=reference[:3000] or "(none)", rubric=rubric)
    return llm.call_structured("verifier", JudgeScore, [SystemMessage(text), HumanMessage("Score it.")],
                               default=JudgeScore(reason="judge failed"))


def fresh_app():
    from tutor.app import TutorApp
    from tutor.config import load_settings
    d = Path(tempfile.mkdtemp(prefix="tutor-eval-"))
    os.environ["TUTOR_DATA_DIR"] = str(d)
    return TutorApp(settings=load_settings(), serve_metrics=False)


# ----------------------------------------------------------------------------- suites
def suite_routing(app):
    from tutor.agents.router import make_router
    router = make_router(app.rt)
    rows, labels = [], set()
    for case in load("routing"):
        state = {"messages": [HumanMessage(case["text"])],
                 "pending_quiz": {"question": "q", "answer_key": "k", "topic": "t"} if case["pending"] else None}
        t = time.perf_counter()
        out = router(state)
        rows.append({"text": case["text"], "expected": case["intent"], "got": out["intent"],
                     "source": out["route_source"], "ok": out["intent"] == case["intent"],
                     "seconds": time.perf_counter() - t})
        labels |= {case["intent"], out["intent"]}
    f1s = []
    for lab in labels:
        tp = sum(r["ok"] and r["expected"] == lab for r in rows)
        fp = sum(r["got"] == lab and not r["ok"] for r in rows)
        fn = sum(r["expected"] == lab and not r["ok"] for r in rows)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"routing_accuracy": sum(r["ok"] for r in rows) / len(rows),
            "routing_macro_f1": statistics.mean(f1s),
            "routing_rule_share": sum(r["source"] == "rule" for r in rows) / len(rows),
            "routing_llm_p50_seconds": pct([r["seconds"] for r in rows if r["source"] == "llm"], 50)}, rows


def _match(term, text):
    return any(alt.lower() in text.lower() for alt in term.split("|"))


def suite_qa(app):
    rows = []
    for i, case in enumerate(load("qa")):
        r = app.ask(case["question"], "eval", f"qa{i}")
        recall = sum(_match(t, r.answer) for t in case["must_include"]) / len(case["must_include"])
        hit = any(case["source"] in s for s in r.sources)
        ref = (ROOT / "materials" / case["source"]).read_text(encoding="utf-8")
        j = judge(case["question"], r.answer, ref)
        rows.append({"question": case["question"], "recall": recall, "retrieval_hit": hit,
                     "faithfulness": j.faithfulness, "helpfulness": j.helpfulness, "seconds": r.seconds,
                     "model": r.model, "verdict": r.verdict.get("verdict"), "revisions": r.revisions,
                     "answer": r.answer[:500]})
    lat = [r["seconds"] for r in rows]
    return {"qa_keyword_recall": statistics.mean(r["recall"] for r in rows),
            "qa_retrieval_hit_rate": statistics.mean(r["retrieval_hit"] for r in rows),
            "qa_faithfulness": statistics.mean(r["faithfulness"] for r in rows),
            "qa_helpfulness": statistics.mean(r["helpfulness"] for r in rows),
            "qa_revision_rate": statistics.mean(r["revisions"] > 0 for r in rows),
            "latency_p50_seconds": pct(lat, 50), "latency_p95_seconds": pct(lat, 95)}, rows


def suite_grading(app):
    from tutor.agents.assessment import make_grader
    grader = make_grader(app.rt)
    rows = []
    for case in load("grading"):
        state = {"messages": [HumanMessage(case["answer"])],
                 "pending_quiz": {"question": case["question"], "answer_key": case["answer_key"], "topic": "eval"}}
        g = grader(state)["grade"]
        rows.append({"answer": case["answer"], "expected": case["correct"], "score": g["score"],
                     "ok": (g["score"] >= 4) == case["correct"]})
    good = [r["score"] for r in rows if r["expected"]]
    bad = [r["score"] for r in rows if not r["expected"]]
    return {"grading_accuracy": statistics.mean(r["ok"] for r in rows),
            "grading_mean_score_correct": statistics.mean(good), "grading_mean_score_wrong": statistics.mean(bad)}, rows


def suite_verifier(app):
    from tutor.agents.verifier import make_verifier
    verifier = make_verifier(app.rt)
    app.rt.settings.verify_mode = "always"
    rows = []
    for case in load("verifier"):
        ctx, sources = app.kb.retrieve(case["question"], k=2)
        state = {"messages": [HumanMessage(case["question"])], "draft": case["draft"], "producer": "tutor",
                 "intent": "explain", "context": ctx, "sources": sources, "model": "x", "revisions": 0}
        v = verifier(state)["verdict"]
        flagged = v["verdict"] == "revise"
        rows.append({"draft": case["draft"][:80], "should_flag": case["should_flag"], "flagged": flagged,
                     "stage": v["stage"], "issues": v.get("issues", "")})
    bad = [r for r in rows if r["should_flag"]]
    good = [r for r in rows if not r["should_flag"]]
    return {"verifier_recall": sum(r["flagged"] for r in bad) / len(bad),
            "verifier_false_flag_rate": sum(r["flagged"] for r in good) / len(good)}, rows


def suite_behaviour(app):
    rows = []
    for i, case in enumerate(load("behaviour")):
        r = app.ask(case["text"], "eval", f"beh{i}")
        j = judge(case["text"], r.answer, "", case["rubric"])
        rows.append({"text": case["text"][:60], "pass": j.rubric_pass, "reason": j.reason, "answer": r.answer[:400]})
    return {"behaviour_pass_rate": statistics.mean(r["pass"] for r in rows)}, rows


SUITES = {"routing": suite_routing, "grading": suite_grading, "verifier": suite_verifier,
          "qa": suite_qa, "behaviour": suite_behaviour}


def check(metrics: dict) -> list[str]:
    th = yaml.safe_load((ROOT / "evals" / "thresholds.yaml").read_text())
    fails = []
    for k, v in th.items():
        name = k.removesuffix("_max")
        if name not in metrics:
            continue
        if k.endswith("_max") and metrics[name] > v:
            fails.append(f"{name}={metrics[name]:.2f} > {v}")
        elif not k.endswith("_max") and metrics[name] < v:
            fails.append(f"{name}={metrics[name]:.2f} < {v}")
    return fails


def run(suites, label="") -> dict:
    from tutor.config import load_settings
    from tutor.observability import TOKENS
    app = fresh_app()
    s = load_settings()
    metrics, details = {}, {}
    for name in suites:
        t = time.perf_counter()
        m, rows = SUITES[name](app)
        metrics.update(m)
        details[name] = rows
        print(f"  {name:<10} {time.perf_counter() - t:6.1f}s  " + "  ".join(f"{k}={v:.2f}" for k, v in m.items()))
    tokens = sum(sample.value for metric in TOKENS.collect() for sample in metric.samples if sample.name.endswith("_total"))
    metrics["tokens_total"] = tokens
    return {"label": label, "profile": s.profile, "models": {k: t.model for k, t in s.tiers.items()},
            "time": datetime.now().isoformat(timespec="seconds"), "metrics": metrics, "details": details}


def save(result: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = OUT / f"{stamp}{'-' + result['label'] if result['label'] else ''}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [f"# Eval run {result['time']} ({result['profile']})", "", "Models: " + ", ".join(f"{k}={v}" for k, v in result["models"].items()),
          "", "| metric | value |", "|---|---|"] + [f"| {k} | {v:.3f} |" for k, v in result["metrics"].items()]
    path.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    hist = OUT / "history.csv"
    new = not hist.exists()
    with hist.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "label", "profile", "models", "metric", "value"])
        for k, v in result["metrics"].items():
            w.writerow([result["time"], result["label"], result["profile"], json.dumps(result["models"]), k, round(v, 4)])
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=list(SUITES), choices=list(SUITES))
    ap.add_argument("--fake", action="store_true", help="use the stand-in model (tests the harness, not the LLM)")
    ap.add_argument("--label", default="")
    ap.add_argument("--no-gate", action="store_true", help="don't fail on thresholds")
    args = ap.parse_args()
    if args.fake:
        sys.path.insert(0, str(ROOT / "tests"))
        from fakes import factory
        from tutor import llm
        llm.set_llm_factory(factory)
    result = run(args.suites, args.label or ("fake" if args.fake else ""))
    path = save(result)
    print(f"\nSaved {path.relative_to(ROOT)}")
    fails = check(result["metrics"])
    if fails and not args.no_gate:
        print("BELOW THRESHOLD: " + "; ".join(fails))
        return 1
    print("All thresholds met." if not fails else "Below threshold (gate disabled): " + "; ".join(fails))
    return 0


if __name__ == "__main__":
    sys.exit(main())

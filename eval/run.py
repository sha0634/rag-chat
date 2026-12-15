"""Evaluation harness.

Retrieval eval (free, no LLM): does search find the chunk containing the evidence?
    python -m eval.run --retrieval
    python -m eval.run --retrieval --modes vector hybrid --k 3 --min-hit-rate 0.85

Answer eval (calls an LLM): does the answer contain the expected facts?
    python -m eval.run --answers --backend ollama
    python -m eval.run --answers --backend claude --agent

Uses its own vector store (eval/.chroma_eval) built from docs/, so results don't
depend on what you've uploaded in the app. Results are saved to eval/results/.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from rag import config

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"

UNKNOWN_PHRASES = [
    "don't know", "do not know", "not mention", "doesn't mention", "does not mention",
    "n't mention", "no information", "any information", "not provide", "n't provide",
    "not covered", "doesn't cover", "does not cover", "not specified",
    "not include", "doesn't include", "does not include", "not contain", "doesn't contain",
    "does not contain", "not provided", "no mention", "unable to find", "couldn't find",
    "could not find", "not available", "not found", "doesn't say", "does not say",
    "don't have information", "do not have information", "not in the",
]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_questions() -> list[dict]:
    with open(QUESTIONS, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def setup_index(rebuild: bool) -> None:
    """Point the package at the eval store and (re)build it from docs/."""
    config.DB_PATH = EVAL_DIR / ".chroma_eval"
    from rag.documents import get_collection, ingest_folder

    if rebuild or get_collection().count() == 0:
        counts = ingest_folder(config.ROOT / "docs")
        print(f"Indexed {sum(counts.values())} chunks from {len(counts)} docs")


def evidence_found(evidence: dict, chunks) -> bool:
    needle = norm(evidence["text"])
    return any(c.source == evidence["source"] and needle in norm(c.text) for c in chunks)


# ---------------- retrieval ----------------

def eval_retrieval(questions, modes, k) -> dict:
    from rag.search import search

    qs = [q for q in questions if q["evidence"]]
    summary, details = {}, {}
    for mode in modes:
        hits, recall_sum, rr_sum, rows = 0, 0.0, 0.0, []
        t0 = time.time()
        for q in qs:
            chunks = search(q["question"], k=k, mode=mode)
            found = [evidence_found(e, chunks) for e in q["evidence"]]
            recall = sum(found) / len(found)
            # reciprocal rank of the first evidence chunk (single-evidence questions)
            rank = next(
                (i for i, c in enumerate(chunks, 1) if any(evidence_found(e, [c]) for e in q["evidence"])), None
            )
            hits += all(found)
            recall_sum += recall
            rr_sum += 1 / rank if rank else 0
            rows.append({"id": q["id"], "hit": all(found), "recall": recall, "rank": rank,
                         "retrieved": [f"{c.source}#{c.chunk}" for c in chunks]})
        n = len(qs)
        summary[mode] = {
            "hit_rate": hits / n,
            "recall": recall_sum / n,
            "mrr": rr_sum / n,
            "seconds": round(time.time() - t0, 2),
        }
        details[mode] = rows
    return {"k": k, "n_questions": len(qs), "summary": summary, "details": details}


def print_retrieval(report) -> None:
    print(f"\nRetrieval @k={report['k']} over {report['n_questions']} questions\n")
    print(f"{'mode':<15}{'hit rate':>10}{'recall':>10}{'MRR':>8}{'time(s)':>10}")
    for mode, s in report["summary"].items():
        print(f"{mode:<15}{s['hit_rate']:>10.0%}{s['recall']:>10.0%}{s['mrr']:>8.2f}{s['seconds']:>10}")
    for mode, rows in report["details"].items():
        misses = [r["id"] for r in rows if not r["hit"]]
        if misses:
            print(f"  {mode} missed: {', '.join(misses)}")


# ---------------- answers ----------------

def grade_answer(q: dict, answer: str) -> tuple[bool, str]:
    a = norm(answer)
    if q.get("expect_unknown"):
        ok = any(p in a for p in UNKNOWN_PHRASES)
        return ok, "" if ok else "expected an 'I don't know' style answer"
    # each item is a required string, or a list of acceptable alternatives
    missing = [m for m in q["must_contain"]
               if not any(norm(alt) in a for alt in (m if isinstance(m, list) else [m]))]
    return not missing, f"missing: {missing}" if missing else ""


def eval_answers(questions, backend, agent, mode, k, limit) -> dict:
    from rag.agent import run_agent
    from rag.llm import answer
    from rag.search import search

    rows, t0 = [], time.time()
    for q in questions[:limit] if limit else questions:
        start = time.time()
        try:
            if agent:
                result = run_agent(backend, q["question"], k=k, mode=mode)
                text, n_searches = result.answer, len(result.searches)
            else:
                text = "".join(answer(backend, q["question"], search(q["question"], k=k, mode=mode)))
                n_searches = 1
            ok, why = grade_answer(q, text)
        except Exception as e:  # noqa: BLE001 - record any failure as a failed question
            text, ok, why, n_searches = "", False, f"error: {type(e).__name__}: {e}", 0
        rows.append({"id": q["id"], "pass": ok, "why": why, "searches": n_searches,
                     "seconds": round(time.time() - start, 1), "answer": text})
        print(f"  {q['id']} {'PASS' if ok else 'FAIL'} {why}")
    n = len(rows)
    return {
        "backend": backend, "model": config.CLAUDE_MODEL if backend == "claude" else config.OLLAMA_MODEL,
        "agent": agent, "mode": mode, "k": k,
        "accuracy": sum(r["pass"] for r in rows) / n,
        "avg_searches": sum(r["searches"] for r in rows) / n,
        "seconds": round(time.time() - t0, 1),
        "details": rows,
    }


def save(report: dict, name: str) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for n in range(1000):  # never overwrite an earlier result from the same second
        path = RESULTS_DIR / f"{stamp}{'' if n == 0 else f'-{n}'}-{name}.json"
        try:
            with open(path, "x", encoding="utf-8") as f:
                f.write(json.dumps(report, indent=2))
            return path
        except FileExistsError:
            continue
    raise RuntimeError("could not find a free results filename")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retrieval", action="store_true", help="run the retrieval eval (free)")
    p.add_argument("--answers", action="store_true", help="run the answer eval (calls the LLM)")
    p.add_argument("--modes", nargs="+", default=config.SEARCH_MODES, choices=config.SEARCH_MODES)
    p.add_argument("--mode", default=config.DEFAULT_SEARCH_MODE, choices=config.SEARCH_MODES,
                   help="search mode for the answer eval")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--backend", default="ollama", choices=["claude", "ollama"])
    p.add_argument("--ollama-model", default=None)
    p.add_argument("--agent", action="store_true", help="answer eval in agent mode")
    p.add_argument("--limit", type=int, default=0, help="only the first N questions")
    p.add_argument("--rebuild", action="store_true", help="rebuild the eval index")
    p.add_argument("--min-hit-rate", type=float, default=None,
                   help="exit non-zero if the last mode in --modes scores below this hit rate (for CI)")
    args = p.parse_args(argv)
    if not (args.retrieval or args.answers):
        p.error("choose --retrieval and/or --answers")
    if args.ollama_model:
        config.OLLAMA_MODEL = args.ollama_model

    setup_index(args.rebuild)
    questions = load_questions()
    exit_code = 0

    if args.retrieval:
        report = eval_retrieval(questions, args.modes, args.k)
        print_retrieval(report)
        print(f"Saved {save(report, 'retrieval')}")
        if args.min_hit_rate is not None:
            gate_mode = args.modes[-1]
            rate = report["summary"][gate_mode]["hit_rate"]
            if rate < args.min_hit_rate:
                print(f"FAIL: {gate_mode} hit rate {rate:.0%} < {args.min_hit_rate:.0%}")
                exit_code = 1

    if args.answers:
        label = f"{args.backend}{'-agent' if args.agent else ''}"
        print(f"\nAnswer eval: {label}, search={args.mode}, k={args.k}")
        report = eval_answers(questions, args.backend, args.agent, args.mode, args.k, args.limit)
        print(f"\nAccuracy {report['accuracy']:.0%} | avg searches {report['avg_searches']:.1f} "
              f"| {report['seconds']}s total")
        print(f"Saved {save(report, 'answers-' + label)}")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())

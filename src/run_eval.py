"""Evaluation on eval/questions.jsonl.

1) Retrieval: how often is an expected source among the top-N chunks given to the LLM (hit@N).
2) Out-of-scope question: does the reranker threshold reject it (0 chunks kept)?
3) With --answers: generates all answers with timing into eval/answers_<model>.md for manual review.

  python src/run_eval.py
  python src/run_eval.py --answers
  python src/run_eval.py --answers --model qwen3.5:9b
"""
import argparse
import json
import sys

import config as cfg
from rag import answer, retrieve


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="also generate answers (slow: ~30 s each)")
    parser.add_argument("--model", default=cfg.LLM_MODEL)
    args = parser.parse_args()
    cfg.LLM_MODEL = args.model

    with (cfg.ROOT / "eval" / "questions.jsonl").open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    answerable = [q for q in questions if q["expected"]]

    print(f"Retrieval hit@{cfg.TOP_N} on {len(answerable)} questions "
          f"(is at least one expected source among the top-{cfg.TOP_N} chunks?)")
    misses = [q["question"] for q in answerable
              if not {d.metadata["source"] for _, d in retrieve(q["question"])} & set(q["expected"])]
    hits = len(answerable) - len(misses)
    print(f"  {hits}/{len(answerable)} = {hits / len(answerable):.0%}")
    for m in misses:
        print(f"  miss: {m}")

    for q in questions:
        if not q["expected"]:
            kept = len(retrieve(q["question"]))
            print(f"Out-of-scope {q['question']!r}: reranker kept {kept} chunks (0 = correctly rejected)")

    if args.answers:
        out = cfg.ROOT / "eval" / f"answers_{cfg.LLM_MODEL.replace(':', '_')}.md"
        lines = [f"# Answers of {cfg.LLM_MODEL}\n"]
        total = 0.0
        for i, q in enumerate(questions, 1):
            r = answer(q["question"])
            total += r["seconds"]
            print(f"[{i}/{len(questions)}] {r['seconds']} s  {q['question']}")
            lines += [f"## {i}. {q['question']}\n", r["answer"] + "\n",
                      f"*Sources:* {'; '.join(r['sources']) or '-'}  ", f"*Time:* {r['seconds']} s\n"]
        lines.append(f"\n**Average time per question: {total / len(questions):.1f} s**\n")
        out.write_text("\n".join(lines), encoding="utf-8")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()

"""
llm_layer/eval/run_comparison.py - runs the test sets through every model.

Same prompts, same retrieved rows, temperature 0 for every model, so the comparison is fair.
Out-of-scope and empty-result items get the pipeline's own fixed replies (no model call),
exactly as in the app.

From the repository root:
  python -m llm_layer.eval.run_comparison --tag v1                    chat answers, prompt v1, zero- and few-shot
  python -m llm_layer.eval.run_comparison --tag v2                    same with the improved prompt v2 (Step 7)
  python -m llm_layer.eval.run_comparison --tag explain --task explain   prediction explanations
Options: --models <ids...>   --styles zero few   --pause 1.0

Answers go to llm_layer/eval/results/run_<tag>.jsonl (one line per answer). The script can be
stopped and started again: saved answers are skipped, failed calls are retried. That matters
on Groq's free tier (tokens per minute and per day are limited).
"""
import argparse
import json
import os
import time
from dataclasses import asdict

from integration.pipeline import NO_DATA, REFUSE
from llm_layer.generate import MODEL_IDS, generate_answer, generate_explanation

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True, help="name of this run: v1, v2, explain ...")
ap.add_argument("--task", default="qa", choices=["qa", "explain"])
ap.add_argument("--prompt", default=None, choices=["v1", "v2"], help="default: the tag if it is v1/v2, else v2")
ap.add_argument("--models", nargs="*", default=MODEL_IDS)
ap.add_argument("--styles", nargs="*", default=["zero", "few"], choices=["zero", "few"])
ap.add_argument("--pause", type=float, default=1.0, help="seconds between model calls")
args = ap.parse_args()
version = args.prompt or (args.tag if args.tag in ("v1", "v2") else "v2")
styles = args.styles if args.task == "qa" else ["zero"]

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
out_path = os.path.join(HERE, "results", f"run_{args.tag}.jsonl")
items = json.load(open(os.path.join(HERE, "test_cases.json" if args.task == "qa" else "explain_cases.json"),
                       encoding="utf-8"))

done = set()
if os.path.exists(out_path):
    for line in open(out_path, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error"):
            done.add((r["id"], r["model"], r["style"]))

print(f"Task {args.task} | prompt {version if args.task == 'qa' else 'explain'} | -> {out_path}")
total, n = len(items) * len(args.models) * len(styles), 0
with open(out_path, "a", encoding="utf-8") as out:
    for model in args.models:
        for style in styles:
            print(f"\n=== {model} | {style}-shot ===")
            for it in items:
                n += 1
                if (it["id"], model, style) in done:
                    continue
                called = False
                if args.task == "explain":
                    res, called = generate_explanation(model, it["payload"], retries=6), True
                elif it["kind"] == "out_of_scope":
                    res = {"model": model, "text": REFUSE, "error": False, "fallback": False,
                           "latency_s": 0.0, "tokens_in": 0, "tokens_out": 0, "prompt": ""}
                elif not it["rows"]:
                    res = {"model": model, "text": NO_DATA, "error": False, "fallback": False,
                           "latency_s": 0.0, "tokens_in": 0, "tokens_out": 0, "prompt": ""}
                else:
                    ctx = {k: it[k] for k in ("question", "intent", "template", "entities", "rows", "scope")}
                    res, called = generate_answer(model, ctx, prompt_version=version,
                                                  few_shot=(style == "few"), retries=6), True
                rec = res if isinstance(res, dict) else asdict(res)
                rec.pop("prompt", None)                      # long; the app's turn log keeps prompts
                rec.update(id=it["id"], kind=it.get("kind", "explain"), style=style, tag=args.tag,
                           prompt_version=version if args.task == "qa" else "explain", model=model,
                           source="llm" if called else "fixed")
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                flag = "   <-- FAILED (API connection error)" if rec["error"] else ""
                print(f"[{n}/{total}] {it['id']} {rec['latency_s']:6.2f}s  {(rec['text'] or '')[:90]!r}{flag}")
                if called:
                    time.sleep(args.pause)

print(f"\nSaved to {out_path}")
print("Next: python -m llm_layer.eval.evaluate --tag " + args.tag + (" --task explain" if args.task == "explain" else ""))

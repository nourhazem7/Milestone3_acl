"""
eval/eval_intents.py - intent classifier comparison (Member 1, Sections 1.a and 6).

Runs both classifiers on the SAME labelled set (eval/intent_labelled_set.json) and reports, for each:
accuracy, a confusion matrix (printed, saved as CSV and PNG) and every mistake.

    python -m eval.eval_intents                 # both approaches (embedding needs sentence-transformers)
    python -m eval.eval_intents --only rules    # rule-based only

It also checks the brief's rules for the labelled set: at least 50 questions, at least 4 per
intent, out-of-scope included, and no question copied from the classifiers' example phrasings.
Outputs go to eval/results/.
"""
import argparse
import csv
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from nlu.examples import EXAMPLES  # noqa: E402
from nlu.rules import INTENTS  # noqa: E402

OUT = os.path.join(ROOT, "eval", "results")
UNSURE = "(rephrase)"          # the classifier asked the user to rephrase instead of guessing


def _words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def check_labelled_set(items):
    problems = []
    if len(items) < 50:
        problems.append(f"only {len(items)} questions (need at least 50)")
    for intent in INTENTS:
        n = sum(1 for it in items if it["intent"] == intent)
        if n < 4:
            problems.append(f"{intent}: only {n} questions (need at least 4)")
    examples = [e for ex in EXAMPLES.values() for e in ex]
    worst = (0.0, "", "")
    for it in items:
        for ex in examples:
            a, b = _words(it["question"]), _words(ex)
            sim = len(a & b) / len(a | b)
            if sim > worst[0]:
                worst = (sim, it["question"], ex)
    if worst[0] >= 0.6:
        problems.append(f"too close to an example ({worst[0]:.2f}): '{worst[1]}' ~ '{worst[2]}'")
    return problems, worst


def evaluate(name, classify, items, tag=""):
    labels = INTENTS + [UNSURE]
    matrix = {t: {p: 0 for p in labels} for t in INTENTS}
    mistakes, t0 = [], time.time()
    for it in items:
        res = classify(it["question"])
        pred = res.label if (res.status != "rephrase" and res.label) else UNSURE
        matrix[it["intent"]][pred] += 1
        if pred != it["intent"]:
            mistakes.append((it["id"], it["question"], it["intent"], pred, res.score))
    correct = sum(matrix[t][t] for t in INTENTS)
    acc = correct / len(items)
    secs = (time.time() - t0) / len(items)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"confusion_{name}{tag}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true \\ predicted"] + labels)
        for t in INTENTS:
            w.writerow([t] + [matrix[t][p] for p in labels])
    _plot(name + tag, matrix, labels, acc)

    print(f"\n=== {name}{tag}: accuracy {correct}/{len(items)} = {acc:.1%}   ({secs * 1000:.1f} ms per question)")
    short = {l: l.replace("_performance", "_perf").replace("race_circuit_facts", "race_facts")
             .replace("qualifying_grid", "quali").replace("season_history", "season")
             .replace("driver_records", "records").replace("podium_prediction", "podium")
             .replace("out_of_scope", "OOS").replace("head_to_head", "h2h") for l in labels}
    print(" " * 16 + "".join(f"{short[p][:8]:>9}" for p in labels))
    for t in INTENTS:
        print(f"{short[t]:<16}" + "".join(f"{matrix[t][p] or '.':>9}" for p in labels))
    for m in mistakes:
        print(f"  MISS {m[0]}: '{m[1]}'  true={m[2]}  predicted={m[3]}  score={m[4]}")
    return {"method": name, "set": tag.strip("_") or "labelled", "accuracy": acc, "correct": correct, "total": len(items),
            "ms_per_question": round(secs * 1000, 2), "mistakes": mistakes, "matrix": matrix}


def _plot(name, matrix, labels, acc):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    data = [[matrix[t][p] for p in labels] for t in INTENTS]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(INTENTS)), INTENTS, fontsize=8)
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=9,
                        color="white" if v > max(map(max, data)) / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Intent classification - {name} (accuracy {acc:.1%})")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"confusion_{name}.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["rules", "embedding"])
    args = ap.parse_args()

    items = json.load(open(os.path.join(ROOT, "eval", "intent_labelled_set.json"), encoding="utf-8"))
    problems, worst = check_labelled_set(items)
    hold = json.load(open(os.path.join(ROOT, "eval", "intent_holdout_set.json"), encoding="utf-8"))
    hp, hworst = check_labelled_set(hold)
    problems += [p for p in hp if p.startswith("too close")]
    print(f"Held-out set: {len(hold)} questions. Closest question to an example: {hworst[0]:.2f} word overlap.")
    print(f"Labelled set: {len(items)} questions, {len(INTENTS)} intents. "
          f"Closest question to an example: {worst[0]:.2f} word overlap.")
    for p in problems:
        print("  PROBLEM:", p)

    holdout = json.load(open(os.path.join(ROOT, "eval", "intent_holdout_set.json"), encoding="utf-8"))
    methods = []
    if args.only in (None, "rules"):
        from nlu.rules import classify_rules
        methods.append(("rules", classify_rules))
    if args.only in (None, "embedding"):
        try:
            from nlu.embedding import classify_embedding
            classify_embedding("warm up")                      # loads the model once
        except ImportError as err:
            print(f"\nEmbedding classifier skipped ({err}). Install: pip install sentence-transformers")
        else:
            methods.append(("embedding", classify_embedding))
            from nlu.hybrid import classify_hybrid               # evaluated improvement, not deployed
            methods.append(("hybrid", classify_hybrid))
    results = []
    for name, fn in methods:
        results.append(evaluate(name, fn, items))
    print("\n\n##### Held-out set: written AFTER the rules were frozen, never used to tune anything #####")
    for name, fn in methods:
        results.append(evaluate(name, fn, holdout, tag="_holdout"))
    print("\nSummary")
    for r in results:
        print(f"  {r['method']:<10} {r['set']:<9} {r['correct']}/{r['total']} = {r['accuracy']:.1%}")

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "intent_comparison.json"), "w", encoding="utf-8") as fh:
        json.dump([{k: v for k, v in r.items() if k != "matrix"} for r in results], fh, indent=1)
    print(f"\nSaved confusion matrices (CSV/PNG) and intent_comparison.json to {OUT}")


if __name__ == "__main__":
    main()

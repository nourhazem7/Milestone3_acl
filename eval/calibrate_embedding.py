"""
eval/calibrate_embedding.py - choose MIN_SCORE and MARGIN for the embedding classifier (Member 1).

Uses ONLY the example phrasings (nlu/examples.py), never the labelled evaluation set:
each example is classified against all OTHER examples (leave-one-out), for a grid of thresholds.
A good setting keeps accuracy high while asking "please rephrase" rarely.

    python -m eval.calibrate_embedding
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from nlu import embedding as E  # noqa: E402


def main():
    E.load()
    labels, texts = list(E._state["labels"]), E._state["texts"]
    cached = [E.intent_scores(t, exclude_index=i) for i, t in enumerate(texts)]
    print(f"Leave-one-out on {len(texts)} example phrasings ({E.MODEL_NAME})\n")
    print(f"{'min_score':>9} {'margin':>7} {'correct':>8} {'wrong':>6} {'rephrase':>9}")
    best = None
    for min_score in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        for margin in (0.0, 0.01, 0.02, 0.03, 0.05):
            right = wrong = unsure = 0
            for text, true, scores in zip(texts, labels, cached):
                r = E.decide(text, scores, min_score, margin)
                if r.status == "rephrase":
                    unsure += 1
                elif r.label == true:
                    right += 1
                else:
                    wrong += 1
            print(f"{min_score:>9.2f} {margin:>7.2f} {right:>8} {wrong:>6} {unsure:>9}")
            key = (right - 2 * wrong, -unsure)            # a wrong answer costs more than a rephrase
            if best is None or key > best[0]:
                best = (key, min_score, margin, right, wrong, unsure)
    _, ms, mg, r, w, u = best
    print(f"\nSuggested: MIN_SCORE = {ms:.2f}, MARGIN = {mg:.2f}  ({r} correct, {w} wrong, {u} rephrase)")
    print("Set these two constants at the top of nlu/embedding.py.")


if __name__ == "__main__":
    main()

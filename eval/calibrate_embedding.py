"""
eval/calibrate_embedding.py - choose MIN_SCORE and MARGIN for the embedding classifier (Member 1).

Uses ONLY the example phrasings (nlu/examples.py) plus a small control set of off-topic messages,
never the labelled evaluation sets.
  * MARGIN: leave-one-out on the examples (each example classified against all the OTHER examples).
    The brief requires a margin, so 0 is not allowed.
  * MIN_SCORE: the leave-one-out examples are all genuine F1 questions, so they cannot set it alone.
    We compare where genuine questions score with where off-topic messages WITHOUT obvious keywords
    score, and put MIN_SCORE in the gap.

    python -m eval.calibrate_embedding            # masking ON (deployed setting)
    python -m eval.calibrate_embedding --both     # also masking OFF, for the report
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from nlu import embedding as E  # noqa: E402

# Off-topic messages with no out-of-scope keyword, so only the minimum score can stop them.
CONTROL = [
    "What should I cook for dinner tonight?", "How do plants make their food?",
    "Explain how a refrigerator works", "Who painted the Mona Lisa?",
    "What is the tallest mountain on Earth?", "How many legs does a spider have?",
    "Can you help me plan a birthday party?", "What does a dentist do?",
    "How do I learn to play the guitar?", "Why is the sky blue?",
    "Which language is spoken in Brazil?", "How long does it take to boil an egg?",
]
MIN_GRID = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
MARGIN_GRID = (0.01, 0.02, 0.03, 0.05)


def run(mask_on):
    E.MASK_ENTITIES = mask_on
    E.load()
    labels, texts = list(E._state["labels"]), E._state["texts"]
    loo = [E.intent_scores(t, exclude_index=i) for i, t in enumerate(texts)]
    ctrl = [E.intent_scores(t) for t in CONTROL]
    best_in = np.array([max(s.values()) for s in loo])
    best_ctrl = np.array([max(s.values()) for s in ctrl])
    print(f"\n##### {E.MODEL_NAME}, entity masking {'ON' if mask_on else 'OFF'}")
    print(f"Best-intent score of genuine F1 examples : min {best_in.min():.2f}, 5th pct {np.percentile(best_in, 5):.2f}, median {np.median(best_in):.2f}")
    print(f"Best-intent score of off-topic controls  : min {best_ctrl.min():.2f}, median {np.median(best_ctrl):.2f}, max {best_ctrl.max():.2f}")

    print(f"\n{'min_score':>9} {'margin':>7} {'correct':>8} {'wrong':>6} {'rephrase':>9} {'off-topic stopped':>18}")
    best = None
    for ms in MIN_GRID:
        for mg in MARGIN_GRID:
            right = wrong = unsure = 0
            for text, true, scores in zip(texts, labels, loo):
                r = E.decide(text, scores, ms, mg)
                if r.status in ("rephrase", "follow_up"):
                    unsure += 1
                elif r.label == true:
                    right += 1
                else:
                    wrong += 1
            stopped = sum(1 for t, s in zip(CONTROL, ctrl) if E.decide(t, s, ms, mg).status != "ok")
            print(f"{ms:>9.2f} {mg:>7.2f} {right:>8} {wrong:>6} {unsure:>9} {stopped:>12}/{len(CONTROL)}")
            key = (right - 2 * wrong - 2 * (len(CONTROL) - stopped), -unsure)
            if best is None or key > best[0]:
                best = (key, ms, mg, right, wrong, unsure, stopped)
    _, ms, mg, r, w, u, st = best
    print(f"\nSuggested: MIN_SCORE = {ms:.2f}, MARGIN = {mg:.2f}  ({r} correct, {w} wrong, {u} rephrase "
          f"on {len(texts)} examples; {st}/{len(CONTROL)} off-topic messages stopped)")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--both", action="store_true", help="also run with masking OFF")
    args = ap.parse_args()
    if args.both:
        run(False)
    run(True)
    print("Set MIN_SCORE and MARGIN at the top of nlu/embedding.py to the suggested values.")


if __name__ == "__main__":
    main()

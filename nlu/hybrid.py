"""
nlu/hybrid.py - rules first, embedding only when the rules are unsure (Member 1).

EVALUATED AS AN IMPROVEMENT, NOT DEPLOYED: the brief asks for one approach to be justified and
deployed (the rules, see docs/MEMBER1_REPORT.md), and this combination would make the app depend on
PyTorch at runtime.

    classify_hybrid(message) -> IntentResult(method="hybrid")
  * The rules decide whenever they are sure (status ok / out_of_scope) or the message is a follow-up.
  * Only when the rules return "rephrase" is the embedding asked; its own safeguards (minimum score,
    margin, no out-of-scope by similarity alone) still apply, so it can also answer "rephrase".
"""
from dataclasses import replace

from .rules import classify_rules


def classify_hybrid(message):
    r = classify_rules(message)
    if r.status != "rephrase":
        return replace(r, method="hybrid")
    from .embedding import classify_embedding
    e = classify_embedding(message)
    return replace(e, method="hybrid")

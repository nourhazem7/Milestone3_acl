"""
nlu/intent.py - the intent classifier the app uses (Member 1).

integration/registry.py imports `classify` from here. Both approaches stay available for the
comparison in eval/eval_intents.py; DEPLOYED names the one the app uses (justified in the report
from the accuracy and confusion matrices on the labelled set).
"""
from .rules import classify_rules

DEPLOYED = "rules"          # "rules" or "embedding" - set from the evaluation results


def classify(message):
    if DEPLOYED == "embedding":
        try:
            from .embedding import classify_embedding
            return classify_embedding(message)
        except ImportError:          # sentence-transformers not installed: never break the app
            return classify_rules(message)
    return classify_rules(message)

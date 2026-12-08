"""
nlu/embedding.py - neural intent classifier by embedding similarity (Member 1, Section 1.a, approach 2).

    classify_embedding(message) -> IntentResult(label, status, score, method="embedding")

How it decides (the brief's rules):
  * The example phrasings (nlu/examples.py) are embedded ONCE, when the model is first loaded.
  * Names and years are MASKED first ("How many points did [DRIVER] score in [YEAR]?"), using the
    entity extractor, so similarity reflects the question TYPE, not which driver or season is named.
  * A message is embedded and compared by cosine similarity with every example. An intent's score
    is the mean of its TOP_K most similar examples (more stable than a single nearest example).
  * MIN_SCORE: if the best intent scores below it, ask the user to rephrase instead of guessing.
  * MARGIN: if the best and second-best intents are closer than this, ask to rephrase.
  * OUT OF SCOPE IS NEVER DECIDED BY SIMILARITY ALONE. A message is out of scope only with
    independent evidence: an explicit out-of-scope rule fires (salary, sprint, weather, ...), or the
    nearest intent is out_of_scope AND the message has no F1 vocabulary and names no F1 entity.
    Otherwise the user is asked to rephrase.
  * A message in follow-up FORM with no intent words ("And in 2020?", "What about Norris?") returns "follow_up"
    with no label, so the pipeline keeps the cached intent. Being UNSURE (below MIN_SCORE, inside MARGIN)
    returns "rephrase", and the pipeline must ask the user (same contract as the rule-based classifier).

Embedding model: sentence-transformers/all-MiniLM-L6-v2 - small (~80 MB, 384 dimensions), fast on a
laptop CPU, free and offline after the first download, and trained for sentence similarity, which is
exactly this task. MIN_SCORE and MARGIN were chosen by leave-one-out on the EXAMPLE phrasings
(python -m eval.calibrate_embedding), never on the labelled evaluation set.
"""
import re

import numpy as np

from integration.contracts import IntentResult, OUT_OF_SCOPE

from .entities import extract, looks_like_follow_up, mask
from .examples import EXAMPLES
from .rules import _F1_WORDS, _OOS, _scores

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 2
# Calibrated by eval/calibrate_embedding.py (eval/results/embedding_calibration_v2.txt), never on the labelled sets:
#   genuine F1 examples score 0.56+ (5th percentile, median 0.83); off-topic messages at most 0.45,
#   so MIN_SCORE sits in the middle of that gap. MARGIN 0.01: 170/200 correct, 9 wrong, 21 rephrase
#   by leave-one-out; larger margins remove few wrong answers but cost many correct ones.
MIN_SCORE = 0.50
MARGIN = 0.01
MASK_ENTITIES = True      # compare question TYPES: names and years become [DRIVER], [YEAR], ...

_state = {"encode": None, "labels": None, "matrix": None}


def _default_encoder():
    from sentence_transformers import SentenceTransformer        # imported only when needed
    model = SentenceTransformer(MODEL_NAME)
    return lambda texts: model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)


def load(encoder=None, examples=None):
    """Embed the example phrasings once. `encoder` can be replaced in tests."""
    examples = examples or EXAMPLES
    encode = encoder or _default_encoder()
    labels, texts = [], []
    for intent, phrases in examples.items():
        for p in phrases:
            labels.append(intent)
            texts.append(p)
    matrix = np.asarray(encode([_prep(t) for t in texts]), dtype=float)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    _state.update(encode=encode, labels=np.array(labels, dtype=object), matrix=matrix, texts=texts)


def _prep(text):
    return mask(text) if MASK_ENTITIES else text


def intent_scores(message, exclude_index=None):
    """Cosine similarity of the message to each intent (mean of its TOP_K closest examples)."""
    if _state["encode"] is None:
        load()
    v = np.asarray(_state["encode"]([_prep(message)]), dtype=float)[0]
    v /= np.linalg.norm(v) + 1e-12
    sims = _state["matrix"] @ v
    if exclude_index is not None:
        sims = sims.copy()
        sims[exclude_index] = -np.inf                              # leave-one-out calibration
    out = {}
    for intent in dict.fromkeys(str(x) for x in _state["labels"]):
        s = np.sort(sims[_state["labels"] == intent])[::-1]
        s = s[np.isfinite(s)][:TOP_K]
        out[intent] = float(s.mean()) if len(s) else -1.0
    return out


def decide(message, scores, min_score=None, margin=None):
    """Turn similarity scores into an IntentResult, applying the brief's safeguards."""
    min_score = MIN_SCORE if min_score is None else min_score
    margin = MARGIN if margin is None else margin
    ext = extract(message, None)
    names_entity = bool(ext.slots or ext.ambiguous)

    # explicit out-of-scope evidence (not similarity)
    if any(rx.search(message) for rx in _OOS):
        return IntentResult(OUT_OF_SCOPE, "out_of_scope", 1.0, "embedding")
    # a follow-up that names no intent keeps the cached one (no intent keyword at all + an entity, or very short)
    keyword_scores = _scores(message, ext)
    if not any(keyword_scores.values()) and (names_entity or ext.features) and looks_like_follow_up(message):
        return IntentResult(None, "follow_up", 0.0, "embedding")

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    (best, s1), (_, s2) = ranked[0], ranked[1]
    best = str(best)
    if best == OUT_OF_SCOPE:
        # similarity alone is not enough: also require no F1 vocabulary and no F1 entity
        if not names_entity and not _F1_WORDS.search(message):
            return IntentResult(OUT_OF_SCOPE, "out_of_scope", round(s1, 3), "embedding")
        return IntentResult(None, "rephrase", round(s1, 3), "embedding")
    if s1 < min_score and not names_entity and not _F1_WORDS.search(message):
        # independent evidence, not similarity alone: low score AND no F1 vocabulary AND no F1 entity
        return IntentResult(OUT_OF_SCOPE, "out_of_scope", round(s1, 3), "embedding")
    if s1 < min_score or (s1 - s2) < margin:
        return IntentResult(None, "rephrase", round(s1, 3), "embedding")
    return IntentResult(best, "ok", round(s1, 3), "embedding")


def classify_embedding(message):
    text = message or ""
    return decide(text, intent_scores(text))

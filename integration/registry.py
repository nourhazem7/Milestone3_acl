"""
integration/registry.py - the ONLY file that knows where the other members' code lives.

Looks for the real modules first, falls back to stubs.py and reports which is which, so the
sidebar can show "stub" banners until every part is plugged in.
    nlu/intent.py        classify(message) -> IntentResult
    nlu/entities.py      extract(message, intent) -> Extraction
    llm_layer/generate.py  MODEL_IDS, generate_answer(model_id, ctx), generate_explanation(model_id, payload)
If a teammate's module has other names, change the imports below (nothing else).
"""
from . import stubs


def load_components(db):
    """Returns dict(classify, extract, generate_answer, generate_explanation, model_ids, status)."""
    status = {}
    try:
        from nlu.intent import classify
        from nlu.entities import extract
        status["nlu"] = "real"
    except ImportError:
        catalog = stubs.Catalog([], [], [], [])        # no database: the chat is disabled anyway
        if db is not None:
            with db.session() as s:
                catalog = stubs.Catalog.load(s)
        nlu = stubs.StubNLU(catalog)
        classify, extract = nlu.classify, nlu.extract
        status["nlu"] = "stub"
    try:
        from llm_layer.generate import MODEL_IDS, generate_answer, generate_explanation
        status["llm"] = "real"
    except ImportError:
        MODEL_IDS = stubs.MODEL_IDS
        generate_answer = stubs.stub_generate_answer
        generate_explanation = stubs.stub_generate_explanation
        status["llm"] = "stub"
    return {"classify": classify, "extract": extract, "generate_answer": generate_answer,
            "generate_explanation": generate_explanation, "model_ids": list(MODEL_IDS),
            "status": status}

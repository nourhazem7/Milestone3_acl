# Member 4 - session state and integration

Run (repo root, venv active, config.txt filled, Neo4j running):

    streamlit run streamlit_app.py
    python -m tests.test_integration        # offline tests, no database needed

Files: `streamlit_app.py` (both views) - `integration/pipeline.py` (the turn flow) -
`integration/session_state.py` (entity cache) - `integration/evidence.py` (subgraph) -
`integration/turn_logger.py` (logs/turns.jsonl) - `integration/registry.py` (plug-in point) -
`integration/stubs.py` (placeholders) - `integration/contracts.py` (interfaces).

## What the other members must provide (only `registry.py` needs editing if names differ)
| Member | File | Signature |
|---|---|---|
| 1 | nlu/intent.py   | classify(message) -> IntentResult(label, status "ok"/"rephrase"/"out_of_scope", score, method) |
| 1 | nlu/entities.py | extract(message, intent) -> Extraction(slots, labels, ambiguous, features) - only what THIS message names, in template parameter names |
| 3 | llm_layer/generate.py | MODEL_IDS; generate_answer(model_id, ctx) -> AnswerResult; generate_explanation(model_id, payload) -> AnswerResult (set error=True on any failure; fill prompt, latency_s, tokens_in/out) |

## Rules implemented
- Follow-up that names no intent keeps the cached intent and question type ("And in 2020?").
- A named slot replaces only its group; season is one group (a year clears a range).
- Out-of-domain never touches the cache; ambiguous or missing entities are asked, never guessed.
- On a fresh question, optional slots must be named in that message (a cached driver does not leak into "who got the most poles?").
- Failed call or missing key: the UI shows only "API connection error" and the wording from the retrieved rows.

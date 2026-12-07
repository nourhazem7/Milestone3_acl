# Formula 1 Graph-RAG Assistant (ACL Milestone 3)

> Sections marked **TODO** must be completed before final submission. This README explains how to run the app, tests, and evaluation scripts, how the pre-race features and form defaults work, how session state and integration are wired, that the Milestone 2 knowledge graph schema is unchanged, and which questions are refused or return no data.

## Repository layout

| Folder / File | Contents | Owner |
|---|---|---|
| `kg/` | `create_kg.py` and the 9 CSVs from Milestone 2 (rebuilds the knowledge graph) | all |
| `nlu/` *(plug-in)* | Intent classifier (`intent.py`) and entity extractor (`entities.py`); falls back to `integration/stubs.py` until plugged in | Member 1 |
| `retrieval/` | 18 parameterised Cypher templates and query runner (`templates.py`) | Member 2 |
| `prediction/` | Saved Milestone 1 podium model loader, input validation, chat pre-fill, live SHAP & LIME, and pre-race KG facts (`predictor.py`) | Member 2 |
| `llm_layer/` *(plug-in)* | Grounded-answer and prediction-explanation prompts and model calls (`generate.py`); falls back to `integration/stubs.py` until plugged in | Member 3 |
| `integration/` | Turn pipeline (`pipeline.py`), session entity cache (`session_state.py`), subgraph evidence (`evidence.py`), turn logger (`turn_logger.py`), Neo4j helper (`db.py`), fallback wording (`fallback.py`), contracts (`contracts.py`), stubs (`stubs.py`), and plug-in registry (`registry.py`) | Member 4 |
| `streamlit_app.py` | Streamlit application (Chat view and Podium Prediction view) | Member 4 |
| `eval/` | 36-item Q&A test set (`qa_test_set.json`), 6 prediction test cases (`prediction_test_cases.json`), live gold-fact evaluator & Member 3 context exporter (`eval_member2.py`) | Member 2 / all |
| `tests/` | Offline integration test suite (`test_integration.py`, no database needed) | Member 4 |
| `models/` | `podium_model.joblib`, saved from the Milestone 1 notebook | |
| `data/` | `modelling_table.csv`: the Milestone 1 pre-race features for every driver in every race, 1990–2024 | |
| `docs/` | `INTENTS.md` and project documentation | |

## Setup

Run all commands from the repository root with your virtual environment active (`scikit-learn==1.6.1` is required to load the saved Milestone 1 bundle):

1. Create an environment and install the exact versions:
   ```bash
   python -m venv m3env
   m3env\Scripts\activate          # Windows  |  source m3env/bin/activate (Mac/Linux)
   pip install -r requirements.txt
   ```
2. Build the knowledge graph (Milestone 2 schema, unchanged): copy `kg/config.example.txt` to `kg/config.txt`, fill in your Neo4j details, then run:
   ```bash
   python kg/create_kg.py
   ```
   Expected: **51,113 nodes** and **163,510 relationships**.
3. Copy `config.example.txt` to `config.txt` in the repository root and fill in Neo4j and the LLM API keys (`config.txt` is ignored by git).
4. Verify the Milestone 1 podium model, input validation, and live SHAP/LIME explanations:
   ```bash
   python -m prediction.predictor
   ```
   Expected: Gradient boosting (threshold `0.398`), highest 2020 test prediction Bottas at the 2020 Sakhir GP → **`0.928` (`92.8%`)**, invalid inputs refused with `ValidationError`, and live SHAP & LIME figures generated.
5. Verify all 18 Cypher templates (including the pre-2011 empty-result path) and Member 4's offline integration suite:
   ```bash
   python -m retrieval.templates
   python -m tests.test_integration
   ```
6. Run the Streamlit app:
   ```bash
   streamlit run streamlit_app.py
   ```
7. Run Member 2's live evaluation & Member 3 context exports:
   ```bash
   python -m eval.eval_member2
   python -m eval.eval_member2 --run-pipeline
   ```

## Knowledge graph schema & retrieval (Member 2)

The Milestone 2 schema is used **unchanged**: no node label (`Driver`, `Constructor`, `Circuit`, `Season`, `Status`, `Race`, `Result`, `Qualifying`, `PitStop`), relationship type (`AT_CIRCUIT`, `IN_SEASON`, `FOR_RACE`, `BY_DRIVER`, `FOR_CONSTRUCTOR`, `HAS_STATUS`), or property is renamed, removed, or added. Pre-race features that require data outside the graph (championship standings) come from `data/modelling_table.csv`, not from modifying the graph.

- `retrieval/templates.py` defines **18 deterministic, parameterised Cypher templates** across 8 retrieval intents (`driver_performance`, `constructor_performance`, `head_to_head`, `race_circuit_facts`, `qualifying_grid`, `pit_stops`, `season_history`, `driver_records`), plus `podium_prediction` and `out_of_scope` (10 intents total).
- User text is never concatenated into Cypher; all entities arrive as typed parameters (`$driver_id`, `$driver_id_2`, `$constructor_id`, `$circuit_id`, `$race_name`, `$year`, `$year_from`, `$year_to`, `$before_date`). - Every template returns named columns, ends with `LIMIT` or an aggregation, and returns `[]` when no records exist. - `before_date` enforces strict pre-race filtering (`ra.date < date($before_date)`) so no target-race or post-race information leaks into prediction explanations.

## How the pre-race features are computed & filled in the form (Member 2)

The podium model is the Milestone 1 Gradient Boosting model, loaded with its fitted preprocessing (`ClipToTrainRange` and scaling/imputation pipeline), decision threshold (`0.398`), LIME background, and global SHAP values from `models/podium_model.joblib`. It is never retrained in the app. It uses 11 features, all known strictly before the race starts:

- **Grid:** the starting position (`grid`, `1` = pole).
- **Championship standings before the race:** `pre_race_driver_pos`, `pre_race_driver_wins`, `pre_race_constructor_pos`, `pre_race_constructor_wins`, plus two binary flags (`driver_no_prior_standing`, `constructor_no_prior_standing`). Taken from standings shifted back one round so a race never sees its own result.
- **Recent form:** `driver_podiums_last5`, `driver_avg_finish_last5`, and `constructor_podiums_last5`, computed strictly from earlier races using `shift(1)`.
- **Experience:** `driver_prev_races` (earlier career Grand Prix starts).

These values were computed in the Milestone 1 notebook under its leakage rules and saved in `data/modelling_table.csv` for every driver in every race from 1990 to 2024.

### Form pre-fill, defaults, validation & live explanations (`prediction/predictor.py`)
- **Pre-fill priority (`prefill`):** When opening the prediction view from Chat, each field is filled in priority order and tagged with its source:
  1. `user` — pre-race values named directly in the user's message (e.g., *"starting from pole"* → `grid = 1`).
  2. `lookup` — historical pre-race values for `(driver_id, race_id)` read from `data/modelling_table.csv`.
  3. `default` — the training median (`train_medians` from `podium_model.joblib`), shown in gray in the UI when a race row is not found or when entering manual values.
- **No-prior-standing flags & debuts:** Ticking `driver_no_prior_standing` or `constructor_no_prior_standing` automatically fills the corresponding championship position and wins fields from the saved `no_standing_fill` mapping. For a career debut (`driver_prev_races == 0`), `driver_avg_finish_last5` may be left empty and is imputed with the training median just as in training.
- **Input validation (`validate`):** Every numeric field is checked against its observed `[min, max]` range in `data/modelling_table.csv`, integer constraints, and `driver_podiums_last5 <= min(5, driver_prev_races)`. Any missing or out-of-range value raises `ValidationError` and returns no probability.
- **Live SHAP/LIME & pre-race KG facts:** `explain()` computes live local SHAP (`TreeExplainer`) and LIME (`LimeTabularExplainer`) contributions and plots alongside Milestone 1 global SHAP importance. `graph_facts()` queries Neo4j for `driver_circuit_stats` and `constructor_reliability` bounded strictly by `before_date = Race.date`, and `actual_finish()` retrieves the historical finish strictly for post-prediction display.

## Session state, integration & Streamlit UI (Member 4)

The Streamlit interface (`streamlit_app.py`) renders both the **Chat View** (with side-by-side LLM answers and graphical retrieval trace) and the **Podium Prediction View** (with form pre-fill, live SHAP/LIME plots, and explanation). Core integration modules live in `integration/`:

- `integration/pipeline.py`: End-to-end turn flow (`message -> classify -> extract -> merge session cache -> select template -> clarify if missing/ambiguous -> run Cypher -> fetch subgraph -> LLM answers or fallback -> log turn`), plus routing `podium_prediction` turns to pre-fill the prediction view.
- `integration/session_state.py`: Session entity cache, slot-group replacement, season normalization, and ambiguity choice resolution.
- `integration/evidence.py`: Fetches subgraphs and renders Graphviz DOT diagrams, node/edge tables, and relationship statements for graph-backed templates (`race_podium`, `grid_gain`, `fastest_pit_stop`, `youngest_winner`, `driver_profile`, `circuit_info`).
- `integration/turn_logger.py`: Writes one JSON line per turn and prediction run to `logs/turns.jsonl`.
- `integration/fallback.py`: Builds direct, non-causal wording from retrieved rows and prediction payloads whenever an LLM call fails or an API key is missing.
- `integration/registry.py`, `integration/contracts.py`, `integration/stubs.py`, `integration/db.py`: Shared dataclasses, Neo4j connection wrapper, working stubs, and the single plug-in point for all team modules.

### Module plug-in interfaces (only `integration/registry.py` needs editing if names differ)

| Member | File | Signature |
|---|---|---|
| 1 | `nlu/intent.py` | `classify(message) -> IntentResult(label, status "ok"/"rephrase"/"out_of_scope", score, method)` |
| 1 | `nlu/entities.py` | `extract(message, intent) -> Extraction(slots, labels, ambiguous, features)` — only what THIS message names, in template parameter names |
| 2 | `retrieval/templates.py` | `TEMPLATES`, `missing_params(name, entities)`, `build_params(name, entities)`, `run_template(session, name, entities)` *(integrated)* |
| 2 | `prediction/predictor.py` | `feature_specs()`, `validate(values)`, `predict(values)`, `explain(clean)`, `lookup(driver_id, race_id)`, `prefill(...)`, `graph_facts(...)`, `actual_finish(...)` *(integrated)* |
| 3 | `llm_layer/generate.py` | `MODEL_IDS`, `generate_answer(model_id, ctx) -> AnswerResult`, `generate_explanation(model_id, payload) -> AnswerResult` (set `error=True` on any failure; fill `prompt`, `latency_s`, `tokens_in`/`out`) |

### Session & pipeline rules implemented
- A follow-up that names no intent keeps the cached intent and question type (e.g., *"And in 2020?"*).
- A named slot replaces only its slot group; season is one group (naming a single year clears a previous range and vice versa).
- Out-of-domain messages never touch the session cache; ambiguous surnames (e.g., *"Schumacher"*) or missing required entities trigger a clarifying question and are never guessed.
- On a fresh question, optional slots must be named in that message (a cached driver does not leak into *"Who got the most pole positions in 2020?"*).
- On a failed LLM call or missing API key, the UI shows only `"API connection error"` alongside the direct wording taken from the retrieved rows or model payload.

## Evaluation & Member 3 handoff (Member 2)

- `eval/qa_test_set.json`: 36 test items spanning all 18 Cypher templates, multi-turn follow-ups, ambiguous driver surnames, empty-result queries (pre-2011 pit stops, pre-2006 Q3, pre-debut seasons), and out-of-scope refusals.
- `eval/prediction_test_cases.json`: 6 test-split (2020–2024) driver-and-race cases (3 predicted podiums, 3 predicted non-podiums), including Bottas at the 2020 Sakhir GP.
- `eval/eval_member2.py`: Computes live gold facts directly from Neo4j at evaluation time (no hard-coded answers), exports `eval/member3_qa_context.json` and `eval/member3_prediction_context.json` for Member 3's model and prompt comparisons, prints the report Question Types table, and runs end-to-end stage-by-stage error analysis via `Assistant` (`eval/error_analysis_results.json`).

## Questions the assistant refuses & empty results

- **Out of scope (`out_of_scope`):** Refused without querying Neo4j and without modifying the session cache:
  - Anything not about Formula 1 (e.g., general knowledge, weather, other sports).
  - Formula 1 questions the knowledge graph cannot answer: lap-by-lap times, sprint races, full championship standings tables, driver salaries, car technical specifications, and seasons after 2024.
- **Empty graph results (`no_data`):** Any valid template returning zero rows (e.g., pit stops before 2011, qualifying before 1994, Q3 before 2006, or a driver in a season they did not race) receives `"The knowledge graph has no data for that question."` The language model is never asked to fill the gap.
- **Ambiguous or missing entities (`clarify`):** Ambiguous names or missing required parameters trigger a clarifying question before querying Neo4j.

## Report

**TODO**
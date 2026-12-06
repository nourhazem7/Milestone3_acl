# Formula 1 Graph-RAG Assistant (ACL Milestone 3)

> Work in progress. Sections marked **TODO** must be completed before submission. The brief requires the README to explain how to run the app and the report, how the pre-race features are computed, that the graph schema is unchanged, and which kinds of questions are refused.

## Repository layout

| Folder | Contents | Owner |
|---|---|---|
| `kg/` | `create_kg.py` and the 9 CSVs from Milestone 2 (rebuilds the knowledge graph) | all |
| `src/preprocessing/` | intent classifiers, entity extraction, session cache | Members 1 and 4 |
| `src/retrieval/` | Cypher templates (`templates.py`) and query execution | Member 2 |
| `src/llm/` | grounded-answer prompts, model calls, model comparison | Member 3 |
| `src/prediction/` | loading the Milestone 1 model, SHAP/LIME, explanation | Member 2 |
| `app/` | Streamlit application (chat view and prediction view) | Member 4 |
| `eval/` | test sets and evaluation scripts | all |
| `models/` | `podium_model.joblib`, saved from the Milestone 1 notebook | |
| `data/` | `modelling_table.csv`: the Milestone 1 pre-race features for every driver in every race, 1990–2024 | |
| `docs/` | `INTENTS.md`: the intent list, entity format and data coverage | |

## Setup

1. Create an environment and install the exact versions:
   ```
   python -m venv m3env
   m3env\Scripts\activate          (Windows)   |   source m3env/bin/activate   (Mac/Linux)
   pip install -r requirements.txt
   ```
2. Build the knowledge graph (Milestone 2 schema, unchanged): copy `kg/config.example.txt` to `kg/config.txt`, fill in your Neo4j details, then run `python kg/create_kg.py`. It should report 51,113 nodes and 163,510 relationships.
3. Copy `config.example.txt` to `config.txt` in the repository root and fill in Neo4j and the LLM keys. `config.txt` is ignored by git.
4. Check the model loads: `python src/prediction/check_bundle.py`. Expected: Bottas, 2020 Sakhir GP → 92.8%.
5. Check the templates: `python eval/check_templates.py`. Expected: every template OK.
6. Run the app: **TODO**.

## Knowledge graph schema

The Milestone 2 schema is used **unchanged**: no label, relationship type or property is renamed, removed or added. Pre-race features that need data outside the graph (championship standings) come from the Milestone 1 CSVs, not from the graph (see below).

## How the pre-race features are computed

The podium model is the Milestone 1 gradient-boosting model, loaded with its fitted preprocessing from `models/podium_model.joblib`. It is never retrained in the app. It uses 11 features, all known before the race starts:

- **Grid:** the starting position.
- **Championship standings before the race:** driver and constructor position and wins, plus two "no standing yet" flags. Taken from the standings tables shifted back one round, so a race never sees its own result.
- **Recent form:** the driver's podiums and average finish in the previous 5 races, and the team's podiums in its previous 5 races. Computed only from strictly earlier races.
- **Experience:** the number of earlier races.

These values were computed in the Milestone 1 notebook with its leakage rules and saved in `data/modelling_table.csv` for every driver in every race from 1990 to 2024. **TODO:** explain how the form fills these values and the defaults it uses.

## Questions the assistant refuses

**TODO** (final list). Out of scope:

- anything not about Formula 1;
- Formula 1 questions the graph cannot answer: lap-by-lap times, sprint races, championship standings tables, salaries, car specifications, future seasons.

Questions whose template returns no rows get "the knowledge graph has no data for that question". The language model is never asked to fill the gap.

## Report

**TODO**

# Handoff from Member 1 (intent classification and entity extraction)

Read this first if you work on the pipeline, the templates, the test sets or the report.
Last update: 8 Dec 2026.

## What exists now

| File | What it is |
|---|---|
| `nlu/intent.py` | **`classify(message)`**: what `integration/registry.py` imports. Deployed approach: **rules** (`DEPLOYED = "rules"`). |
| `nlu/entities.py` | **`extract(message, intent)`**, plus `mask()` and `looks_like_follow_up()`. Imported by the registry. |
| `nlu/rules.py` | Rule-based classifier (deployed). |
| `nlu/embedding.py` | Embedding classifier (all-MiniLM-L6-v2). Evaluated, not deployed. |
| `nlu/hybrid.py` | Rules first, embedding when unsure. Evaluated as an improvement, not deployed. |
| `nlu/lexicon.py` | Name tables built from `kg/*.csv`. The IDs are the graph's IDs. |
| `nlu/examples.py` | 200 example phrasings, used to build the classifiers. |
| `eval/intent_labelled_set.json`, `eval/intent_holdout_set.json` | 60 + 30 evaluation questions. |
| `eval/eval_intents.py` | Accuracy and confusion matrices: `python -m eval.eval_intents`. |
| `tests/test_nlu_entities.py` | 23 entity tests: `python -m tests.test_nlu_entities`. |
| `docs/MEMBER1_REPORT.md` | Report section for Member 1's part. |

Because `nlu/` exists, `registry.py` now loads the **real** NLU instead of `integration/stubs.py`.

## The contract (integration/contracts.py), including one change

`classify(message) -> IntentResult(label, status, score, method)`

| status | meaning | what the pipeline must do |
|---|---|---|
| `"ok"` | `label` is one of the 10 intents | route it |
| `"out_of_scope"` | not answerable from the graph | refuse; no retrieval; leave the cache untouched |
| `"follow_up"` | **NEW.** The message names no intent, only entities ("And in 2020?", "What about Norris?", "2021?") | keep the **cached** intent and merge the entities |
| `"rephrase"` | the classifier is **unsure** | **ask the user to rephrase. Never reuse the cached intent for it** (brief 1.a: "ask instead of guessing") |

`extract(message, intent) -> Extraction(slots, labels, ambiguous, features)`

- **slots** hold only what *this* message names: `driver_id`, `driver_id_2`, `constructor_id`,
  `circuit_id`, `race_name`, `year`, `year_from`, `year_to`. Every ID comes from the CSVs.
- **ambiguous** is filled for a surname shared by several drivers ("Schumacher", **"Hamilton"**,
  "Verstappen", "Hill", "Rosberg") and for "Lotus" (3 teams). The app must ask; it must never guess.
  A full name is never ambiguous.
- **features** pre-fill the prediction view: `{"grid": 1}` for "from pole", `{"grid": 5}` for
  "starting P5".

## To do, per member

**Member 4 (integration)**

1. Apply `member4_followup_patch.zip`, sent by Member 1. Step (c) of `pipeline.py` must reuse the cached
   intent only for `"follow_up"`; `"rephrase"` always asks. The zip contains a test that fails on the
   current pipeline and passes with the patch. It also makes the ambiguity question say
   "Which team/circuit/driver" depending on the slot.
2. In `tests/test_integration.py`, use "Lewis Hamilton" in tests 1 and 12. "Hamilton" alone is now
   ambiguous and asks, as the brief requires (the stub's "3x more starts" guess conflicts with the brief).
   Test 7 must expect Ralf Schumacher = **23**, the real ID.
3. `grid_gain` takes `circuit_id + year`. In 2020, Silverstone held two races (the British GP and the
   70th Anniversary GP), so the results get mixed. Your race resolver (Grand Prix or circuit + year ->
   one race, ask when there are two) would fix this in the current version.

**Member 2 (retrieval and test set)**

1. `eval/qa_test_set.json`, qa_30: `driver_id` 31 is Juan Pablo Montoya. Ralf Schumacher is **23**.
2. qa_03 and qa_29/30 use a bare surname ("Hamilton", "Schumacher"). The app now asks which driver, so
   their gold answer comes after the clarification.

**Member 3 (LLM layer)**

Nothing changes for you. The entity labels in the context are readable names ("Lewis Hamilton"), and
`race_name` is a Grand Prix name.

**Whole team:** keep **one** template library, the current `retrieval/templates.py` (Member 2's
10 intents). The 13-intent version in Member 4's draft zip would invalidate the QA test set, the error
analysis, the LLM contexts and the intent evaluation.

## Quick check after pulling

```
python -m tests.test_nlu_entities        # 23 of 23
python -m eval.eval_intents --only rules # rules: 100% labelled, 76.7% held-out
```

# Member 1: intent classification and entity extraction

Report sections for Member 1's part (Section 1.a and the extraction part of 1.b). All numbers come from
`python -m eval.eval_intents`. The confusion matrices are in `eval/results/` (CSV and PNG). The earlier runs
and their diagnoses are in `eval/results/*_v1*.txt` and `intent_comparison_v2_run.txt`.

## 1. Intent set

The labels are the team's 10 intents: Member 2's 8 question types from Section 2
(`driver_performance`, `constructor_performance`, `head_to_head`, `race_circuit_facts`,
`qualifying_grid`, `pit_stops`, `season_history`, `driver_records`), plus `podium_prediction`
and `out_of_scope`.

## 2. Data used to build and to evaluate

| Set | Size | Role |
|---|---|---|
| Example phrasings (`nlu/examples.py`) | 200 (20 per intent) | Build both classifiers. Each sub-question (wins, points, average finish, ...) is phrased 2-3 ways. |
| Labelled set (`eval/intent_labelled_set.json`) | 60 (6 per intent, 7 out of scope) | The set the brief asks for: at least 50 questions, at least 4 per intent, out-of-scope included. |
| Held-out set (`eval/intent_holdout_set.json`) | 30 (3 per intent) | Written after the rules were frozen and never used to tune either classifier: the fair comparison. |

Both evaluation sets are worded differently from the examples, as the brief requires.
`eval_intents.py` checks this automatically: the highest word overlap between an evaluation
question and any example is 0.50 (labelled) and 0.53 (held-out). The limit is 0.60.

## 3. The two approaches

**Rule-based** (`nlu/rules.py`):

- Every intent has weighted keyword and *paraphrase* patterns. For example, "vs", "who had the upper hand"
  and "finished in front of" all point to `head_to_head`. The intent with the highest score wins, and exact
  ties go to the more specific intent.
- The extracted entities count as evidence. A team and no driver makes a points question a constructor
  question; two drivers point to `head_to_head`; "who won" plus a race is a race fact.
- Out of scope has its own explicit rules: non-F1 topics, plus F1 data the graph does not hold (salaries,
  sprint races, lap and sector times, car specifications, future champions).

**Neural: embedding similarity** (`nlu/embedding.py`):

- Model: `all-MiniLM-L6-v2` (sentence-transformers). It is small (384 dimensions, about 80 MB), fast on a
  CPU, free and offline after one download, and trained for sentence similarity, which is exactly this task.
- The 200 examples are embedded once, at load time. Names and years are masked first
  ("How many points did [DRIVER] score in [YEAR]?") so that similarity reflects the question type.
- An intent's score is the mean cosine similarity of its 2 closest examples.
- **Minimum score 0.50 and margin 0.01:** below either, the classifier asks the user to rephrase.
  Both values were calibrated by leave-one-out on the examples plus 12 off-topic control messages, never
  on the evaluation sets. Genuine F1 questions score 0.56 or more (5th percentile); off-topic messages
  score at most 0.45, and 0.50 sits in that gap. With margin 0.01, leave-one-out gives 85% correct and
  4.5% wrong.
- **Out of scope is never decided by similarity alone.** It needs an explicit out-of-scope rule, or a low
  score together with no F1 vocabulary and no F1 entity. Otherwise the classifier asks the user to rephrase.

**Shared behaviour:**

- A message in follow-up *form* ("And in 2020?", "What about Norris?", "2021?") returns `follow_up`.
  The pipeline then keeps the cached intent.
- When the classifier is unsure it returns `rephrase`, and the pipeline asks the user.

## 4. Intent comparison (same labelled set; held-out set as the fair test)

| | Rule-based (deployed) | Embedding | Hybrid (tested, not deployed) |
|---|---|---|---|
| Labelled set accuracy | 60/60 = **100%** (improved on this set: v1 scored 60.0%) | 54/60 = **90.0%** (never tuned on this set) | 60/60 = 100% |
| Held-out accuracy | 23/30 = **76.7%** | 24/30 = **80.0%** | 27/30 = 90.0% |
| Held-out: wrong intent | **1** | **5** | 2 |
| Held-out: asked to rephrase | 6 | 1 | 1 |
| Time per question | 0.3 ms | 9 ms | 1.7 ms |

Full run: `eval/results/intent_comparison_final.txt`.

Confusion matrices: `eval/results/confusion_rules.png`, `confusion_embedding.png`,
`confusion_rules_holdout.png` and `confusion_embedding_holdout.png`.

**Deployed: the rule-based classifier.**

- **The two are tied on accuracy.** On the held-out set, the one set neither was tuned on, they differ by
  one question out of 30.
- **The rules guess wrong far less often: 1 wrong answer against 5.** When the rules are unsure, they ask.
  The brief's principle is to ask instead of guessing, and a wrong intent gives the user a confident answer
  to a different question.
- **Every rules decision can be explained** by the pattern that matched.
- **The rules need no heavy dependencies** (PyTorch, model download). If the embedding cannot load,
  `nlu/intent.py` falls back to the rules.

The embedding classifier stays in the repository for this comparison.

## 5. Entity extraction (`nlu/entities.py`, `nlu/lexicon.py`)

The name tables are built from the same CSVs that `kg/create_kg.py` loads, so every ID is the graph's ID.
Matching is done longest phrase first ("Red Bull Ring" is a circuit before "Red Bull" can be a team).

- **Drivers:** full name or surname, with accents and possessives handled (Pérez, Leclerc's). Multi-word
  surnames also match on their last word (Montoya).
- **Teams:** name, ref and compact aliases (redbull, mercedes amg, rbr, ...).
- **Circuits:** name, city, nickname, and the country when it has only one circuit.
- **Races:** Grand Prix name + year. That pair is unique in the data. A circuit + year with exactly one race
  becomes that race; in 2020, Silverstone, Bahrain and Austria each held two races, so the app asks.
- **Seasons:** single year, "between/from X to Y", "before/after/since", decades ("the 2010s").
- **Ambiguity is never guessed.** 45 surnames belong to several drivers (Schumacher, Hamilton, Verstappen,
  Hill, ...), and "Lotus" is three teams. The candidates are returned and the app asks. A full name is never
  ambiguous, and "Lewis" alone offers Lewis Hamilton as well as Jackie Lewis.
- **Words that are both a team and a surname** (McLaren, Prost): a constructor question means the team;
  otherwise the reading with at least 3 times the race entries wins (McLaren the team, 1,923 entries, vs
  Bruce McLaren, 103; Alain Prost, 202, vs Prost the team, 165).
- **Surnames that are ordinary words** (driver, speed, pace, may, moss, ...) only count when capitalised,
  so "which driver had the best speed" names nobody.
- **Missing entities** are left out, and the pipeline asks for the slot the template needs.
- **Prediction view:** the grid position is extracted ("from pole", "starting P5") to pre-fill the form.
- **Tests:**
  - `python -m tests.test_nlu_entities`: 23 of 23 entity cases.
  - `python -m tests.test_nlu_behaviour`: 102 single messages in 11 groups (every intent, ambiguous names,
    team/surname collisions, ordinary words, circuits and races, year formats, follow-ups, out of scope,
    predictions with grid values, odd input, missing information). 100 pass; 2 are documented limitations.
  - `python -m tests.test_nlu_conversations`: 19 checks on whole conversations through the real pipeline
    (follow-ups, clarifying questions and their answers, out of scope in the middle of a chat, the 2020
    double race at Silverstone). All pass.
  - The team's 14 integration tests pass with the real NLU.

## 6. Issues found and fixed (Improvements section)

1. **Rules v1, 60% on the labelled set.**
   - Problem: 13 of the 24 misses were unknown paraphrases ("upper hand", "dependable", "pit visits").
     7 were who-questions read as a driver's tally ("Which driver took victory at the 2021 Dutch GP").
   - Fix: paraphrase patterns, plus entity-evidence rules.
   - Result: v2 scores 100% on the labelled set (optimistic, since it was tuned there) and 76.7% on the
     held-out set written afterwards. Code: `eval/results/rules_v1.py`. Run: `rules_v1_first_run.txt`.
2. **Embedding v1: 48 of 100 correct by leave-one-out.**
   - Problem: each example covered a different sub-question, so no example had a sibling; names and years
     dominated the similarity.
   - Fix: 20 examples per intent (2-3 phrasings of each sub-question) and entity masking.
   - Result: 170/200 = 85% correct (`embedding_calibration_v1.txt`, `embedding_calibration_v2.txt`).
3. **Follow-up detection, embedding v2: 63.3% on the held-out set.**
   - Problem: "no rule keyword + an entity" was treated as a follow-up. Real paraphrased questions
     ("Webber or Vettel, who finished higher more often?") never reached the embedding, and in the app they
     would have been answered with the cached intent, which is a guess.
   - Fix: recognise a follow-up by its form, for both classifiers.
   - Result: the embedding held-out score went from 63.3% to 80.0% (`intent_comparison_v2_run.txt`). No
     examples or thresholds were changed.
4. **"Unsure" and "follow-up" were one status.**
   - Problem: the pipeline reused the cached intent whenever the classifier was unsure.
   - Fix: separate statuses, `follow_up` and `rephrase`, and a pipeline patch for Member 4.

5. **Future-tense prediction questions, found while testing the running app.**
   - Problem: "Is Hamilton going to make the podium…?" and "Do you think Russell will finish top three…?"
     were not recognised as predictions. "Going to" was not a future marker, and "will finish" with no word
     in between did not match.
   - Fix: both forms added to the prediction pattern.
   - Result: the labelled and held-out scores are unchanged (100% and 76.7%), and past-tense questions
     ("Did Norris get a podium…?") stay `driver_performance`.
   - In the same live testing, "What did Lotus achieve in 1978?" was asked to rephrase, because
     "achieve" was not a known performance word. "Achieve", "accomplish", "fare" and "how did … go" were
     added. It now asks "Which team do you mean?" (Lotus is three teams). Scores unchanged.

## 7. Remaining limitations

- **Rules:** they miss paraphrases nobody wrote a pattern for ("which nation does X represent", "how many
  racers took part"). They ask the user to rephrase rather than guess.
- **Embedding:** keyword look-alikes mislead it. "Podium finishes" was read as `podium_prediction`, "qualify
  fastest" as `driver_performance`, and "best ever result at <circuit>" as `driver_records`.
- **Tested improvement, not deployed:** `nlu/hybrid.py` asks the rules first and the embedding only when
  the rules are unsure.
  - **Result:** 27/30 = 90.0% on the held-out set, with 2 wrong answers. Of the rules' 6 rephrase cases,
    the embedding answered 4 correctly, 1 wrongly and left 1 as rephrase.
  - **Why it is not deployed:** the brief asks for one approach to be justified, and the combination would
    make the app depend on PyTorch at runtime.
  - **Caveat:** the idea came from looking at held-out errors, so its held-out score is optimistic.
- **Entities:** no spelling-mistake matching ("Leclerk" is not found) and no first-name-only matching
  ("Max"). In both cases the app asks the user to rephrase; it does not answer wrongly.
  Forenames alone are not names, except the "Lewis"-type case. Relative dates ("last season") are not
  understood.

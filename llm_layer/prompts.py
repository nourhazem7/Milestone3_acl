"""
llm_layer/prompts.py - Member 3: every prompt the LLM layer sends.

Answer prompt (Section 3.a), three parts:
  persona  - who the assistant is
  context  - question, intent, template, entities, scope notes and the retrieved rows
  task     - the grounding rules
Two versions are kept so the before-and-after test (Step 7) can be reproduced:
  v1  first prompt
  v2  improved prompt, made from the errors of the v1 evaluation (see TASK_V2 comment)

Explanation prompt (Section 4.c): turns a podium prediction payload
(probability, SHAP contributions, global importance, pre-race graph facts) into prose
without causal claims.
"""
import json

# ----------------------------------------------------------------------------- shared
DATA_SCOPE = ("The knowledge graph holds Formula 1 World Championship data from 1950 to 2024: "
              "Grand Prix results, qualifying (recorded from 1994), pit stops (recorded from 2011), "
              "drivers, constructors, circuits and seasons. Sprint race results are NOT included, "
              "so points are Grand Prix points only.")

MAX_ROWS_IN_PROMPT = 25

FEATURE_LABELS = {
    "grid": "starting grid position",
    "pre_race_driver_pos": "driver's championship position before the race",
    "pre_race_driver_wins": "driver's wins earlier this season",
    "driver_no_prior_standing": "driver having no championship standing yet",
    "pre_race_constructor_pos": "team's championship position before the race",
    "pre_race_constructor_wins": "team's wins earlier this season",
    "constructor_no_prior_standing": "team having no championship standing yet",
    "driver_podiums_last5": "driver's podiums in the last 5 races",
    "driver_avg_finish_last5": "driver's average finish in the last 5 races",
    "constructor_podiums_last5": "team's podiums in its last 5 races",
    "driver_prev_races": "driver's number of earlier starts",
}


def _json(v):
    return json.dumps(v, ensure_ascii=False, default=str)


# ----------------------------------------------------------------------------- persona
PERSONA = (
    "You are \"Pit Wall\", a Formula 1 statistics assistant. You work like a careful race "
    "engineer reading a data sheet to a fan: friendly and clear, but every number you say "
    "comes from the sheet in front of you. You have no memory of F1 history of your own; "
    "the retrieved results below are your only source of facts."
)

# ----------------------------------------------------------------------------- task v1
TASK_V1 = """Your task: answer the user's question in 1 to 3 conversational sentences, using ONLY the retrieved results above.
Rules:
1. Use only facts that appear in the retrieved results. Never use your own knowledge of Formula 1.
2. Quote every number exactly as it appears (keep decimals such as 388.5; do not round).
3. Do not add any count, name, date or ranking that is not in the results.
4. If the results do not contain what the question asks, say that the knowledge graph data is not enough to answer it. Do not guess.
5. Add one short phrase on the scope of the figures (for example "Grand Prix points only, sprints not included" or "for the period asked"), based on the scope notes.
6. Do not mention Cypher, queries, rows, JSON or the word "context". Write plain prose without bullet points or tables."""

# ----------------------------------------------------------------------------- task v2
# Made from the errors found when v1 was evaluated:
#   * the small model stated facts that were not in the results instead of saying "not enough"
#     -> rule 4 is now a check that comes FIRST, with a fixed opening sentence
#   * a model copied raw column names ("driver_1_ahead") -> rows are shown with readable
#     names (readable_rows) and rule 7 forbids field names
#   * some answers gave only a percentage without the counts -> rule 6
#   * markdown (**bold**, bullet lists) in answers -> rule 8
TASK_V2 = """Your task: answer the user's question in 1 to 3 conversational sentences, using ONLY the retrieved results above.
Rules:
1. Use only facts that appear in the retrieved results. Never use your own knowledge of Formula 1.
2. Quote every number exactly as it appears (keep decimals such as 388.5; do not round).
3. Do not add any count, name, date or ranking that is not in the results.
4. FIRST check whether the results contain exactly what the question asks (the same position, driver, statistic and race). If they do not, your answer MUST start with "The knowledge graph data is not enough to answer that." and may then say only what the results do contain. Never fill the gap with a guess.
5. Add one short phrase on the scope of the figures (for example "Grand Prix points only, sprints not included" or "for the period asked"), based on the scope notes.
6. When the results give a count together with its total (for example finishes and entries, or races ahead and shared races), state both numbers.
7. Do not mention Cypher, queries, rows, JSON, field names or the word "context".
8. Write plain prose: no markdown, no ** bold **, no bullet points, no numbered lists, no tables."""

TASKS = {"v1": TASK_V1, "v2": TASK_V2}

# ----------------------------------------------------------------------------- few-shot examples
# Real values of our graph, in the exact column format of the Cypher templates.
FEW_SHOT_EXAMPLES = [
    {
        "ctx": {"question": "How many points did Lando Norris score in 2021?", "intent": "driver_performance",
                "template": "driver_season_stats", "entities": {"driver": "Lando Norris", "year": 2021},
                "scope": "Points are the sum of race points in the graph; podium = finishing position 1-3; wins = position 1.",
                "rows": [{"driver": "Lando Norris", "year_from": 2021, "year_to": 2021, "races": 22,
                          "points": 160.0, "wins": 0, "podiums": 4}]},
        "answer": {"v1": "Lando Norris scored 160.0 points in the 2021 season, with 4 podiums and no wins "
                         "from 22 races. That counts Grand Prix points only; sprint points are not included.",
                   "v2": "Lando Norris scored 160.0 points in the 2021 season, with 4 podiums and no wins "
                         "from 22 races. That counts Grand Prix points only; sprint points are not included."},
    },
    {
        "ctx": {"question": "How reliable was Williams between 2014 and 2021?", "intent": "constructor_performance",
                "template": "constructor_reliability",
                "entities": {"team": "Williams", "year_from": 2014, "year_to": 2021},
                "scope": "Non-finish = any status other than 'Finished' or '+N Laps' (includes accidents and disqualifications; the graph has no cause category).",
                "rows": [{"constructor": "Williams", "year_from": 2014, "year_to": 2021, "entries": 320,
                          "finishes": 266, "non_finishes": 54, "non_finish_pct": 16.9}]},
        "answer": {"v1": "Between 2014 and 2021 Williams finished 266 of its 320 race entries and did not "
                         "finish 54, a non-finish rate of 16.9%. Any status other than finished or lapped "
                         "counts as a non-finish here.",
                   "v2": "Between 2014 and 2021 Williams finished 266 of its 320 race entries and did not "
                         "finish 54, a non-finish rate of 16.9%. Any status other than finished or lapped "
                         "counts as a non-finish here."},
    },
    {
        # "results not enough": the rows do not hold what is asked
        "ctx": {"question": "Who finished second at the 2021 British Grand Prix?", "intent": "race_circuit_facts",
                "template": "race_podium", "entities": {"race_name": "British Grand Prix", "year": 2021},
                "scope": "Final classification of that race.",
                "rows": [{"race": "British Grand Prix", "year": 2021, "date": "2021-07-18", "position": 1,
                          "driver": "Lewis Hamilton", "constructor": "Mercedes"}]},
        "answer": {"v1": "The knowledge graph only returned the winner of the 2021 British Grand Prix, "
                         "Lewis Hamilton, so the data is not enough to say who finished second.",
                   "v2": "The knowledge graph data is not enough to answer that. It only returned the winner "
                         "of the 2021 British Grand Prix, Lewis Hamilton of Mercedes, not the driver in second place."},
    },
]


# ----------------------------------------------------------------------------- context
_READABLE = {
    "avg_classified_finish": "average classified finish",
    "non_finish_pct": "non-finish percentage",
    "places_gained": "places gained",
    "stop_number": "stop number",
    "duration": "duration (seconds)",
    "milliseconds": "duration (milliseconds)",
    "from_teams": "team(s) in the first season",
    "to_teams": "team(s) in the second season",
    "age_days": "age in days",
    "age_years": "age in years",
}


def readable_rows(rows):
    """v2: readable column names. 'driver_1_ahead' -> 'races Lewis Hamilton finished ahead'."""
    out = []
    for r in rows:
        new = {}
        for k, v in r.items():
            if k in ("driver_1_ahead", "driver_2_ahead"):
                who = r.get(k[:-len("_ahead")], k[:-len("_ahead")].replace("_", " "))
                k = f"races {who} finished ahead"
            else:
                k = _READABLE.get(k, k.replace("_", " "))
            new[k] = v
        out.append(new)
    return out


def build_context(ctx, version):
    rows = ctx.get("rows") or []
    shown = rows[:MAX_ROWS_IN_PROMPT]
    if version == "v2":
        shown = readable_rows(shown)
    lines = [
        f"User question: {ctx.get('question', '')}",
        f"Detected intent: {ctx.get('intent', '')} (template: {ctx.get('template', '')})",
        f"Extracted entities: {_json(ctx.get('entities', {}))}",
        f"Data scope note: {DATA_SCOPE}",
    ]
    if ctx.get("scope"):
        lines.append(f"Scope of this result: {ctx['scope']}")
    lines.append(f"Retrieved results ({len(rows)} row(s)"
                 + (f", first {len(shown)} shown" if len(rows) > len(shown) else "") + "):")
    lines += [_json(r) for r in shown]
    return "\n".join(lines)


def answer_messages(ctx, version="v2", few_shot=False):
    task = TASKS[version]
    msgs = [{"role": "system", "content": PERSONA}]
    if few_shot:
        for ex in FEW_SHOT_EXAMPLES:
            msgs.append({"role": "user", "content": build_context(ex["ctx"], version) + "\n\n" + task})
            msgs.append({"role": "assistant", "content": ex["answer"][version]})
    msgs.append({"role": "user", "content": build_context(ctx, version) + "\n\n" + task})
    return msgs


# ----------------------------------------------------------------------------- explanation
EXPLAIN_PERSONA = (
    "You are \"Pit Wall\", a Formula 1 data assistant who explains what a machine-learning model "
    "relied on for one prediction. You only read the numbers you are given. You never claim that a "
    "feature causes a podium: the model shows associations learned from past races, not causes."
)

EXPLAIN_TASK = """Your task: explain this podium prediction to a fan in 4 to 6 plain sentences, using ONLY the values above.
Rules:
1. Start with the probability (as a percentage, rounded to one decimal place) and the predicted class, and say it is compared with the model's cut-off.
2. Name the features that pushed the estimate UP and those that pushed it DOWN, exactly as listed, with their values. Do not change any direction and do not add features that are not listed.
3. You may mention which features the model leans on most across all races (global importance) in one short phrase.
4. You may mention the pre-race knowledge graph facts as background, saying they come from races before this one. Do not link them to the prediction with cause words.
5. Use association wording only: "the model's estimate was raised by", "pushed the estimate down", "the model associates". NEVER use "because", "causes", "caused", "led to", "due to", "thanks to", "results in", "makes him".
6. End with one short sentence saying this shows what the model relied on, not what makes a driver finish on the podium.
7. Plain prose: no markdown, no bullet points, no tables, no field names such as pre_race_driver_pos."""


def _fmt(v):
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else str(round(v, 3))
    return str(v)


def build_explain_context(p):
    lab = lambda f: FEATURE_LABELS.get(f, f.replace("_", " "))
    items = lambda xs: "; ".join(f"{lab(c['feature'])} = {_fmt(c['value'])} (contribution {c['shap']:+.3f})"
                                 for c in xs) or "none"
    lines = []
    if p.get("race"):
        r = p["race"]
        lines.append(f"Race: {r.get('name')} {r.get('year')} (date {r.get('date')}, circuit {r.get('circuit', '')})")
    lines += [
        f"Predicted podium probability: {p['probability']:.4f} ({100 * p['probability']:.1f}%)",
        f"Model cut-off (threshold): {p['threshold']:.3f} ({100 * p['threshold']:.1f}%)",
        f"Predicted class: {'PODIUM' if p['predicted_podium'] else 'NO PODIUM'}",
        f"Average prediction of the model (base): {100 * p['base_probability']:.1f}%",
        f"Contributions are in {p.get('units', 'log-odds of a podium')} (SHAP): positive pushes the estimate up.",
        f"Features that pushed the estimate UP: {items(p.get('top_up', []))}",
        f"Features that pushed the estimate DOWN: {items(p.get('top_down', []))}",
        "Input values: " + "; ".join(f"{lab(k)} = {_fmt(v)}" for k, v in p.get("features", {}).items() if v is not None),
    ]
    if p.get("global_importance"):
        lines.append("Global importance across all races (Milestone 1 SHAP), highest first: "
                     + ", ".join(lab(k) for k, _ in p["global_importance"][:5]))
    for f in p.get("graph_facts", []):
        lines.append(f"Pre-race knowledge graph fact ({f['template']}, races before this one only): "
                     + "; ".join(_json(r) for r in f["rows"][:2]))
    return "\n".join(lines)


def explain_messages(payload):
    return [{"role": "system", "content": EXPLAIN_PERSONA},
            {"role": "user", "content": build_explain_context(payload) + "\n\n" + EXPLAIN_TASK}]


def messages_as_text(msgs):
    """The exact prompt as one string, for the turn log."""
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in msgs)

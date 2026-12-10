"""
integration/pipeline.py - connects the stages (Member 4).

  message -> classify intent -> extract entities -> merge into the session cache
          -> choose template -> (ask if something is missing/ambiguous)
          -> run Cypher -> subgraph evidence -> LLM answers (two models) / fallback wording
          -> log the turn
  podium_prediction intent -> prefill the prediction view instead of retrieving.
"""
import math
import re
import time
from dataclasses import asdict

from retrieval.templates import TEMPLATES, missing_params, run_template

from .contracts import AnswerResult, OUT_OF_SCOPE, PODIUM, TurnResult
from .evidence import fetch_subgraph
from .fallback import describe_rows, fallback_explanation
from .session_state import SessionState, resolve_choice, resolve_params
from .turn_logger import TurnLogger

REFUSE = ("I don't have the knowledge to answer that. I can answer Formula 1 questions about "
          "drivers, teams, circuits, races, qualifying, pit stops and seasons from my knowledge "
          "graph, and I can estimate a driver's podium chance.")
REPHRASE = ("I'm not sure what you're asking. Could you rephrase it? For example: "
            "'How many podiums did Leclerc get in 2022?'")
NO_DATA = "The knowledge graph has no data for that question."

ASK = {
    "driver_id": "Which driver are you asking about?",
    "driver_id_2": "Which second driver should I compare with?",
    "constructor_id": "Which team do you mean?",
    "circuit_id": "Which circuit do you mean?",
    "race_name": "Which Grand Prix do you mean (for example, 'Italian Grand Prix')?",
    "year": "Which season do you mean (for example, 2019)?",
    "year_a": "Which two seasons should I compare (for example, 'between 2020 and 2021')?",
    "year_b": "Which two seasons should I compare (for example, 'between 2020 and 2021')?",
}

# Tie-breakers between templates of the same intent (regex on the user's message).
_H = {
    "constructor_reliability": r"reliab|retire|\bdnf\b|did not finish|breakdown|non.?finish",
    "race_podium": r"\bwon\b|winner|podium|top (three|3)",
    "circuit_info": r"where|locat|country|city|\bheld\b|hosted|how many (races|grands? prix)",
    "pole_positions": r"\bpole",
    "grid_gain": r"gain|places|climb|overtook|moved up",
    "q3_appearances": r"\bq3\b|knockout",
    "fastest_pit_stop": r"fastest|quickest|shortest",
    "avg_pit_stops": r"average|\bavg\b|how many (pit )?stops|per driver",
    "season_points_leader": r"\blead|champion|most points|title",
    "drivers_in_season": r"how many drivers|which drivers|drivers (raced|competed)|entries",
    "team_changes": r"chang|switch|moved|\bleft\b|\bjoin",
    "driver_profile": r"nationality|\bborn\b|birth|\bage\b|\bcode\b|\bnumber\b|who is|country",
    "most_wins_at_circuit": r"most wins|most successful|\brecord\b|won the most",
    "youngest_winner": r"youngest",
    "driver_circuit_stats": r"average (finish|position)|avg finish",
}
HINTS = {k: re.compile(v, re.I) for k, v in _H.items()}

SCOPE = {
    "driver_season_stats": "Points are the sum of Grand Prix race points only (sprint races are not included, so totals from 2021 onward can be lower than official championship totals); podium = finishing position 1-3; wins = position 1.",
    "driver_circuit_stats": "Counts races at that circuit in the graph; average finish uses classified finishes only.",
    "constructor_season_points": "Sum of Grand Prix race points per season for both cars (sprint races are not included); no constructors' standings table in the graph.",
    "constructor_reliability": "Non-finish = any status other than 'Finished' or '+N Laps' (includes accidents and disqualifications; the graph has no cause category).",
    "teammate_head_to_head": "Only races where both drivers started for the same team; 'ahead' = better race result.",
    "race_podium": "Final classification of that race.",
    "circuit_info": "Races held at the circuit in the graph, with first and last year.",
    "pole_positions": "Pole = qualifying position 1; qualifying data only exists for some seasons.",
    "grid_gain": "Places gained = grid minus finish, classified finishers who did not start from the pit lane.",
    "q3_appearances": "Counted from qualifying rows that have a Q3 time (Q3 only exists in some seasons).",
    "fastest_pit_stop": "Pit-stop data only exists for some seasons.",
    "avg_pit_stops": "Average number of stops per driver per race; pit-stop data only exists for some seasons.",
    "season_points_leader": "Sum of Grand Prix race points only (sprint races are not included); official championship tables (with sprint points or dropped-score rules) can differ.",
    "drivers_in_season": "Drivers with at least one race result that season.",
    "team_changes": "Changed team = no constructor in common between the two seasons; renamed teams count as changes.",
    "driver_profile": "Driver node properties only.",
    "most_wins_at_circuit": "Wins counted from race results at that circuit.",
    "youngest_winner": "Age on race day from the date of birth in the graph.",
}


class Assistant:
    def __init__(self, db, components, logger=None):
        self.db = db
        self.c = components
        self.logger = logger or TurnLogger()
        self.state = SessionState()

    # ====================================================================== entry
    def handle(self, message):
        s = self.state
        s.history.append({"role": "user", "content": message, "turn": None})
        try:
            turn = self._handle(message)
        except Exception as exc:                       # DB down, bad module, ...
            turn = TurnResult("error", "I couldn't complete that ({}). Check that Neo4j is running "
                              "and config.txt is correct.".format(type(exc).__name__))
        turn.message = message
        turn.entities = s.display()
        turn.log_id = self.logger.new_id()
        s.history.append({"role": "assistant", "content": turn.text, "turn": turn})
        if turn.kind != "answer":          # answer turns are logged after the models reply
            self._log(turn)
        return turn

    # ================================================================== core logic
    def _handle(self, message):
        s = self.state
        pending = s.pending

        # (a) the user is answering "which driver?" with a name or a number
        if pending and pending["kind"] == "ambiguous":
            pick = resolve_choice(message, pending["candidates"])
            if pick is not None:
                s.merge({pending["slot"]: pick["id"]}, {pending["slot"]: pick["name"]})
                return self._route(pending["message"], pending["intent"], pending["source"],
                                   set(pending["named"]) | {pending["slot"]}, pending["features"])

        ir = self.c["classify"](message)

        # (b) out of domain: refuse, no retrieval, cache untouched
        if ir.status == "out_of_scope" or ir.label == OUT_OF_SCOPE:
            return TurnResult("refuse", REFUSE)

        # (c) "rephrase" = the classifier is unsure: ask, never reuse the cached intent for it (brief 1.a).
        #     "follow_up" = the message names no intent, only entities ("And in 2020?"): keep the cached intent.
        if ir.status == "rephrase" and not pending:
            return TurnResult("rephrase", REPHRASE)
        if ir.status != "ok" or not ir.label:
            base = (pending or {}).get("intent") or s.intent
            ext = self.c["extract"](message, base)
            if base is None or not (ext.slots or ext.ambiguous):
                if pending:                            # still waiting for the answer: ask again
                    return TurnResult("clarify", pending["question"], intent=pending["intent"])
                return TurnResult("rephrase", REPHRASE)
            intent, source = base, "cached"
            if pending:
                source = pending["source"]
        else:
            intent, source = ir.label, "new"
            ext = self.c["extract"](message, intent)

        named = set(ext.slots)
        s.merge(ext.slots, ext.labels)
        s.intent = intent

        if ext.ambiguous:                              # e.g. "Schumacher": ask, do not guess
            slot, cands = next(iter(ext.ambiguous.items()))
            what = {"constructor_id": "team", "circuit_id": "circuit"}.get(slot, "driver")
            question = "Which {} do you mean? ".format(what) + ", ".join(
                "{}) {}".format(i + 1, c["name"]) for i, c in enumerate(cands))
            s.pending = {"kind": "ambiguous", "slot": slot, "candidates": cands, "intent": intent,
                         "message": message, "source": source, "named": sorted(named),
                         "features": ext.features, "question": question}
            return TurnResult("clarify", question, intent=intent, intent_source=source)
        return self._route(message, intent, source, named, ext.features)

    def _route(self, message, intent, source, named, features):
        s = self.state
        s.pending = None
        s.intent = intent
        if intent == PODIUM:
            return self._predict(message, features or {}, source, named)

        template = self._select(intent, message, named, source)
        params = self._params(template, named, source)
        missing = missing_params(template, params)
        if missing:
            question = ASK[missing[0]]
            s.pending = {"kind": "missing", "slot": missing[0], "intent": intent, "message": message,
                         "source": source, "named": sorted(named), "features": features,
                         "question": question}
            return TurnResult("clarify", question, intent=intent, intent_source=source,
                              template=template)

        t0 = time.time()
        with self.db.session() as sess:
            out = run_template(sess, template, params)
            subgraph = fetch_subgraph(sess, template, out["params"]) if out["rows"] else None
        s.template = template
        turn = TurnResult("answer" if out["rows"] else "no_data", "" if out["rows"] else NO_DATA,
                          intent=intent, intent_source=source, template=template,
                          params=out["params"], cypher=out["cypher"], rows=out["rows"],
                          scope=SCOPE.get(template, ""), subgraph=subgraph,
                          retrieval_s=time.time() - t0)
        return turn

    # -------------------------------------------------------- template + params
    def _select(self, intent, message, named, source):
        s = self.state
        cands = [n for n, t in TEMPLATES.items() if t["intent"] == intent]
        hinted = [n for n in cands if n in HINTS and HINTS[n].search(message)]
        if source == "cached" and not hinted and s.template in cands:
            return s.template                          # "And in 2020?" repeats the same question type
        # fresh question: judge on what THIS message named; follow-up: on the whole cache
        basis = dict(s.entities) if source == "cached" else {k: s.entities[k] for k in named if k in s.entities}

        def rank(n):
            req = TEMPLATES[n]["required"]
            sat = sum(1 for r in req if r in resolve_params(basis, n))
            return (-sat, len(req) - sat, cands.index(n))

        return min(hinted or cands, key=rank)

    def _params(self, template, named, source):
        s = self.state
        spec = TEMPLATES[template]
        params = resolve_params(s.entities, template)
        if source == "new":                            # optional slots must be named in THIS message
            keys = set(named)
            if keys & {"year", "year_from", "year_to"}:
                keys |= {"year", "year_from", "year_to", "year_a", "year_b"}
            for k in spec["optional"]:
                if k in params and k not in keys:
                    params.pop(k)
        return params

    # ----------------------------------------------------------------- prediction
    def _predict(self, message, features, source, named):
        s = self.state
        e = s.entities
        if "driver_id" not in e:
            q = "Which driver should I predict a podium for?"
            s.pending = {"kind": "missing", "slot": "driver_id", "intent": PODIUM, "message": message,
                         "source": source, "named": sorted(named), "features": features, "question": q}
            return TurnResult("clarify", q, intent=PODIUM, intent_source=source)
        from prediction import predictor           # heavy imports only when needed
        race_id = race_label = None
        year = e.get("year")
        if e.get("race_name") and year:
            with self.db.session() as sess:
                rec = sess.run("MATCH (ra:Race {name: $n, year: $y}) RETURN ra.raceId AS id LIMIT 1",
                               {"n": e["race_name"], "y": year}).single()
            if rec:
                race_id, race_label = rec["id"], "{} {}".format(year, e["race_name"])
        driver_label = s.labels.get("driver_id", "the driver")
        pf = predictor.prefill(e["driver_id"], race_id, features)
        base = predictor.lookup(e["driver_id"], race_id) if race_id is not None else None
        pf.update({"driver_id": e["driver_id"], "driver_label": driver_label, "race_id": race_id,
                   "race_label": race_label, "constructor_id": base["constructor_id"] if base else None})
        if pf["row_found"]:
            text = ("Opening the prediction view for {} at the {}. Values read from the data are "
                    "filled in; defaults are shown in gray.".format(driver_label, race_label))
        elif race_label:
            text = ("I couldn't find {} in the {} data, so the prediction view opens with default "
                    "values (gray). Please enter the pre-race values.".format(driver_label, race_label))
        else:
            text = ("Opening the prediction view for {}. I don't know the race yet, so the values "
                    "I didn't get from your message are defaults (gray).".format(driver_label))
        return TurnResult("prediction", text, intent=PODIUM, intent_source=source, prefill=pf)

    # ------------------------------------------------------------- LLM answers
    def _entity_labels(self, turn):
        s, p = self.state, turn.params
        names = {"driver_id": "driver", "driver_id_2": "second driver", "constructor_id": "team",
                 "circuit_id": "circuit"}
        out = {names[k]: s.labels.get(k, p[k]) for k in names if k in p}
        for k in ("race_name", "year", "year_from", "year_to", "year_a", "year_b"):
            if k in p:
                out[k] = p[k]
        return out

    def answer_models(self, turn, model_ids):
        """Same question + same retrieved rows to every chosen model. A failed call (or a missing
        key) leaves error=True and the wording taken from the rows; the UI shows only
        'API connection error'."""
        ctx = {"question": turn.message, "intent": turn.intent, "template": turn.template,
               "entities": self._entity_labels(turn), "rows": turn.rows, "scope": turn.scope}
        turn.answers = []
        for mid in model_ids:
            t0 = time.time()
            try:
                res = self.c["generate_answer"](mid, ctx)
            except Exception:
                res = AnswerResult(model=mid, error=True, fallback=True)
            res.model = res.model or mid
            if res.error or not (res.text or "").strip():
                res.error, res.fallback = True, True
                res.text = describe_rows(turn.rows)
            res.latency_s = res.latency_s or time.time() - t0
            turn.answers.append(res)
        self._log(turn)
        return turn

    def explain_prediction(self, payload, model_id):
        try:
            res = self.c["generate_explanation"](model_id, payload)
        except Exception:
            res = AnswerResult(model=model_id, error=True, fallback=True)
        res.model = res.model or model_id
        if res.error or not (res.text or "").strip():
            res.error, res.fallback = True, True
            res.text = fallback_explanation(payload)
        return res

    # ----------------------------------------------------------------- logging
    def _log(self, turn):
        self.logger.log({
            "log_id": turn.log_id, "kind": turn.kind, "message": turn.message, "intent": turn.intent,
            "intent_source": turn.intent_source, "entities": turn.entities, "template": turn.template,
            "cypher": turn.cypher, "params": turn.params, "rows": turn.rows,
            "retrieval_s": round(turn.retrieval_s, 4), "reply": turn.text,
            "answers": [asdict(a) for a in turn.answers]})

    def log_prediction(self, record):
        self.logger.log({"log_id": self.logger.new_id(), "kind": "prediction_run", **record})


def prediction_payload(res, ex, graph_facts, race=None):
    """What the explanation prompt receives (Section 4.c): feature values, strongest local
    contributions, Milestone 1 global SHAP findings, and pre-race graph facts."""
    clean = lambda v: None if (isinstance(v, float) and math.isnan(v)) else v
    return {
        "probability": res["podium_probability"], "predicted_podium": res["predicted_podium"],
        "threshold": res["threshold"], "features": {k: clean(v) for k, v in res["features"].items()},
        "base_probability": ex["base_probability"], "units": ex["units"],
        "top_up": ex["top_up"], "top_down": ex["top_down"], "lime": ex["lime"],
        "global_importance": ex["global_importance"][:5],
        "graph_facts": [{"template": f["template"], "params": f["params"], "rows": f["rows"]}
                        for f in graph_facts],
        "race": race,
    }

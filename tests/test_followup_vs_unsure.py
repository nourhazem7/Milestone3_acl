"""Offline tests for the integration layer (no Neo4j needed). Run: python -m tests.test_integration"""
import os
import tempfile
from contextlib import contextmanager

from integration.contracts import AnswerResult
from integration.evidence import build_subgraph, to_dot
from integration.pipeline import Assistant
from integration.stubs import Catalog, StubNLU, MODEL_IDS, stub_generate_answer, stub_generate_explanation
from integration.turn_logger import TurnLogger


class FakeResult(list):
    def single(self):
        return self[0] if self else None


class FakeSession:
    def __init__(self, owner):
        self.o = owner

    def run(self, cypher, params=None):
        self.o.calls.append((cypher, params))
        if "RETURN ra.raceId AS id" in cypher:
            return FakeResult([{"id": self.o.race_id}])
        if self.o.empty:
            return FakeResult([])
        return FakeResult([{"value": 1, "label": "row"}])


class FakeDB:
    def __init__(self):
        self.calls, self.empty, self.race_id = [], False, 1
    @contextmanager
    def session(self):
        yield FakeSession(self)


def make():
    cat = Catalog(
        drivers=[(1, "Lewis", "Hamilton", 350), (2, "Duncan", "Hamilton", 4),
                 (30, "Michael", "Schumacher", 308), (31, "Ralf", "Schumacher", 182),
                 (854, "Mick", "Schumacher", 43), (846, "Lando", "Norris", 130),
                 (817, "Daniel", "Ricciardo", 230), (844, "Charles", "Leclerc", 120)],
        constructors=[(1, "McLaren", "mclaren"), (3, "Williams", "williams"), (6, "Ferrari", "ferrari")],
        circuits=[(9, "Silverstone Circuit", "Silverstone", "silverstone"), (14, "Autodromo Nazionale di Monza", "Monza", "monza")],
        races=["British Grand Prix", "Italian Grand Prix", "German Grand Prix"])
    from nlu.intent import classify
    from nlu.entities import extract
    comps = {"classify": classify, "extract": extract, "generate_answer": stub_generate_answer,
             "generate_explanation": stub_generate_explanation, "model_ids": MODEL_IDS, "status": {}}
    db = FakeDB()
    log = os.path.join(tempfile.mkdtemp(), "turns.jsonl")
    return Assistant(db, comps, TurnLogger(log)), db, log


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (("  " + str(extra)) if extra and not cond else ""))
    if not cond:
        raise SystemExit(1)


a, db, logpath = make()

# 1. full question
t = a.handle("How many wins did Lewis Hamilton have at Silverstone before 2020?")
check("1 routes to driver_circuit_stats", t.template == "driver_circuit_stats", t.template)
check("1 params are IDs, year_to = 2019", t.params["driver_id"] == 1 and t.params["circuit_id"] == 9
      and t.params["year_to"] == 2019, t.params)
check("1 cypher is parameterised (no names inside)", "Hamilton" not in t.cypher and "$driver_id" in t.cypher)

# 2. "And in 2020?" replaces only the season, keeps driver + circuit + question type
t = a.handle("And in 2020?")
check("2 follow-up keeps intent+template", t.intent_source == "cached" and t.template == "driver_circuit_stats")
check("2 season replaced, old year_to gone", t.params["year_from"] == 2020 and t.params["year_to"] == 2020, t.params)
check("2 driver and circuit kept", t.params["driver_id"] == 1 and t.params["circuit_id"] == 9)
check("2 cache shows it", a.state.display()["Season"] == 2020 and a.state.display()["Driver"] == "Lewis Hamilton")

# 3. "What about Norris?" replaces the driver, keeps the season
t = a.handle("What about Norris?")
check("3 driver replaced, season kept", t.params["driver_id"] == 846 and t.params["year_from"] == 2020, t.params)

# 4. pronoun + new intent text: driver from cache, new season
t = a.handle("How many points did he score in 2019?")
check("4 uses cached driver", t.template == "driver_season_stats" and t.params["driver_id"] == 846
      and t.params["year_from"] == 2019, (t.template, t.params))
check("4 circuit not leaked into a season question", "circuit_id" not in t.params)

# 5. bare year
t = a.handle("2021?")
check("5 bare '2021?' reuses driver", t.params["driver_id"] == 846 and t.params["year_from"] == 2021)

# 6. out of domain: refusal, no trace, cache untouched
before = dict(a.state.entities)
t = a.handle("What is the capital of France?")
check("6 refused", t.kind == "refuse" and not t.cypher and not t.rows)
check("6 cache not cleared", a.state.entities == before)
t = a.handle("And in 2020?")
check("6 follow-up still works after refusal", t.kind == "answer" and t.params["driver_id"] == 846)

# 7. ambiguous surname: ask, then resolve by name
a2, db2, _ = make()
t = a2.handle("How many wins did Schumacher have in 2002?")
check("7 asks which Schumacher", t.kind == "clarify" and "Ralf" in t.text and not db2.calls, t.text)
t = a2.handle("Ralf")
check("7 resolved and answered", t.kind == "answer" and t.params["driver_id"] == 23 and t.params["year_from"] == 2002, t.params)
a3, _, _ = make()
a3.handle("Wins for Schumacher in 2002")
t = a3.handle("2")
check("7b resolved by number", t.kind == "answer" and t.params["driver_id"] == 23)

# 8. missing entity: ask, then fill with the reply
a4, db4, _ = make()
t = a4.handle("Who won the German Grand Prix?")
check("8 asks for the season", t.kind == "clarify" and "season" in t.text.lower() and not db4.calls)
t = a4.handle("2019?")
check("8 answers from the pending question", t.kind == "answer" and t.template == "race_podium"
      and t.params == {"race_name": "German Grand Prix", "year": 2019}, t.params)

# 9. empty result -> no_data, no LLM, still has a trace
a5, db5, _ = make()
db5.empty = True
t = a5.handle("Who won the 2019 German Grand Prix?")
check("9 no_data message", t.kind == "no_data" and "no data" in t.text and t.cypher)

# 10. unclear message with no cache
a6, _, _ = make()
t = a6.handle("hmm")
check("10 asks to rephrase", t.kind == "rephrase")

# 10b. NEW: an unsure question naming an entity must be asked again, NOT answered with the cached intent
from integration.contracts import IntentResult
a9, db9, _ = make()
real = a9.c["classify"]
UNSURE_MSG = "Norris and the 2021 numbers, which ones matter most?"
a9.c["classify"] = lambda m: IntentResult(None, "rephrase", 0.31, "embedding") if m == UNSURE_MSG else real(m)  # embedding below MIN_SCORE
a9.handle("How many wins did Lewis Hamilton have in 2019?")
n_before = len(db9.calls)
t = a9.handle(UNSURE_MSG)
check("10b unsure + entity -> rephrase, not the cached intent", t.kind == "rephrase" and len(db9.calls) == n_before, (t.kind, t.template))
# 10c. ambiguous team -> the question says team, not driver
a10, _, _ = make()
t = a10.handle("How many points did Lotus score in 1978?")
check("10c ambiguous team asks 'Which team'", t.kind == "clarify" and t.text.startswith("Which team"), t.text)

# 11. head-to-head with two drivers and a team
a7, _, _ = make()
t = a7.handle("Who finished ahead more often, Norris or Ricciardo at McLaren?")
check("11 head to head params", t.template == "teammate_head_to_head" and t.params["driver_id"] == 846
      and t.params["driver_id_2"] == 817 and t.params["constructor_id"] == 1, t.params)

# 12. optional slot does not leak into a fresh question
a8, _, _ = make()
a8.handle("How many wins did Lewis Hamilton have in 2019?")
t = a8.handle("Who got the most pole positions in 2020?")
check("12 optional driver not reused on a fresh intent", t.template == "pole_positions" and t.params.get("driver_id") is None, t.params)

# 13. models: failed calls -> fallback wording, error flag, log written
t = a8.handle("Who won the 2019 German Grand Prix?")
a8.answer_models(t, ["model-A (stub)", "model-B (stub)"])
check("13 both columns have fallback text + error flag", len(t.answers) == 2 and all(r.error and r.text for r in t.answers))
check("13 turn logged with answers", open(a8.logger.path, encoding="utf-8").read().count('"model": "model-B (stub)"') == 1)

# 14. subgraph builder
class N:
    def __init__(s, i, labels, **p): s.element_id, s.labels, s._p = i, set(labels), p
    def keys(s): return s._p.keys()
    def __getitem__(s, k): return s._p[k]
    def __iter__(s): return iter(s._p)
class R:
    def __init__(s, a, t, b): s.start_node, s.type, s.end_node = a, t, b
class P:
    def __init__(s, rels): s.relationships = rels; s.nodes = [n for r in rels for n in (r.start_node, r.end_node)]
d, r, ra = N("d1", ["Driver"], forename="Lewis", surname="Hamilton"), N("r1", ["Result"], positionOrder=1), N("ra1", ["Race"], name="German Grand Prix", year=2019)
sg = build_subgraph([{"p": P([R(r, "BY_DRIVER", d)]), "q": P([R(r, "FOR_RACE", ra)])}])
check("14 subgraph nodes/edges/patterns", len(sg["nodes"]) == 3 and len(sg["edges"]) == 2
      and "(Result)-[:BY_DRIVER]->(Driver)" in sg["patterns"], sg["patterns"])
check("14 dot renders", "Lewis Hamilton" in to_dot(sg) and "BY_DRIVER" in to_dot(sg))
print("\nALL OFFLINE TESTS PASSED")

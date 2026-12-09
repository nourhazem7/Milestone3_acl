"""
tests/test_nlu_conversations.py - multi-turn conversations through the REAL pipeline with Member 1's NLU.

Uses Member 4's Assistant (integration/pipeline.py) with the real nlu/ classifier and extractor and a
stand-in database (no Neo4j needed), and checks what the user would see turn by turn: follow-ups,
clarifying questions and their answers, out-of-scope in the middle of a conversation, missing entities.

Run from the repository root:   python -m tests.test_nlu_conversations
"""
import os
import tempfile
from contextlib import contextmanager

from integration.pipeline import Assistant
from integration.stubs import MODEL_IDS, stub_generate_answer, stub_generate_explanation
from integration.turn_logger import TurnLogger
from nlu.entities import extract
from nlu.intent import classify


class _Result(list):
    def single(self):
        return self[0] if self else None


class _Session:
    def __init__(self, db):
        self.db = db

    def run(self, cypher, params=None):
        self.db.calls.append((cypher, params))
        return _Result([{"value": 1}])


class _DB:
    def __init__(self):
        self.calls = []

    @contextmanager
    def session(self):
        yield _Session(self)


def new_chat():
    comps = {"classify": classify, "extract": extract, "generate_answer": stub_generate_answer,
             "generate_explanation": stub_generate_explanation, "model_ids": MODEL_IDS, "status": {}}
    return Assistant(_DB(), comps, TurnLogger(os.path.join(tempfile.mkdtemp(), "turns.jsonl")))


RESULTS = []


def check(scenario, name, cond, detail=""):
    RESULTS.append((scenario, name, bool(cond), detail))


def conversation_follow_ups():
    s, a = "follow-ups", new_chat()
    t = a.handle("How many podiums did Leclerc get in 2022?")
    check(s, "question answered as driver_performance", t.kind == "answer" and t.intent == "driver_performance", (t.kind, t.intent))
    t = a.handle("And in 2021?")
    check(s, "'And in 2021?' keeps the intent (cached)", t.intent_source == "cached" and t.intent == "driver_performance", (t.intent_source, t.intent))
    check(s, "... keeps Leclerc, swaps the year", t.params.get("driver_id") == 844 and t.params.get("year_from") == 2021, t.params)
    t = a.handle("What about Norris?")
    check(s, "'What about Norris?' swaps only the driver", t.params.get("driver_id") == 846 and t.params.get("year_from") == 2021, t.params)
    t = a.handle("How many points did he score in 2019?")
    check(s, "'he' keeps Norris, new question words", t.params.get("driver_id") == 846 and t.params.get("year_from") == 2019, t.params)


def conversation_ambiguous_driver():
    s, a = "ambiguous driver", new_chat()
    t = a.handle("How many wins did Schumacher have?")
    check(s, "asks which Schumacher", t.kind == "clarify" and "Michael Schumacher" in t.text and "Ralf Schumacher" in t.text, t.text)
    t = a.handle("Ralf")
    check(s, "answer 'Ralf' -> Ralf Schumacher (23)", t.kind == "answer" and t.params.get("driver_id") == 23, (t.kind, t.params))
    b = new_chat()
    b.handle("How many wins did Schumacher have?")
    t = b.handle("1")
    check(s, "answer '1' picks the first candidate", t.kind == "answer" and t.params.get("driver_id") == 30, (t.kind, t.params))


def conversation_ambiguous_team():
    s, a = "ambiguous team", new_chat()
    t = a.handle("What did Lotus achieve in 1978?")
    check(s, "asks 'Which team'", t.kind == "clarify" and t.text.startswith("Which team"), t.text)
    t = a.handle("Team Lotus")
    check(s, "answer 'Team Lotus' -> constructor 32", t.kind == "answer" and t.params.get("constructor_id") == 32, (t.kind, t.params))


def conversation_head_to_head():
    s, a = "head-to-head", new_chat()
    t = a.handle("Hamilton vs Bottas, who was ahead more often?")
    check(s, "asks which Hamilton", t.kind == "clarify" and "Lewis Hamilton" in t.text, t.text)
    t = a.handle("Lewis")
    check(s, "after 'Lewis': both drivers set", t.kind == "answer" and t.params.get("driver_id") == 1
          and t.params.get("driver_id_2") == 822, (t.kind, t.params))


def conversation_out_of_scope_keeps_cache():
    s, a = "out of scope mid-chat", new_chat()
    a.handle("How many podiums did Leclerc get in 2022?")
    t = a.handle("What's the weather in Cairo?")
    check(s, "weather refused, no retrieval", t.kind == "refuse" and not t.cypher, t.kind)
    t = a.handle("And in 2021?")
    check(s, "cache survived: still Leclerc", t.params.get("driver_id") == 844 and t.params.get("year_from") == 2021, t.params)


def conversation_missing_and_double_race():
    s, a = "missing info", new_chat()
    t = a.handle("Who won at Silverstone in 2020?")
    check(s, "Silverstone 2020 (two races) -> asks which Grand Prix", t.kind == "clarify" and "Grand Prix" in t.text, (t.kind, t.text))
    t = a.handle("the British Grand Prix")
    check(s, "answer names the race -> answered", t.kind == "answer" and t.params.get("race_name") == "British Grand Prix"
          and t.params.get("year") == 2020, (t.kind, t.params))
    b = new_chat()
    t = b.handle("How many wins did he have?")
    check(s, "'he' with nothing cached -> asks which driver", t.kind == "clarify" and "driver" in t.text.lower(), (t.kind, t.text))


def conversation_unclear():
    s, a = "unclear", new_chat()
    a.handle("How many podiums did Leclerc get in 2022?")
    t = a.handle("hmm")
    check(s, "'hmm' -> asks to rephrase (not the cached intent)", t.kind == "rephrase", t.kind)
    t = a.handle("Webber or Vettel, who finished higher more often at Red Bull?")
    check(s, "unknown paraphrase naming drivers -> asks to rephrase, does not reuse the cached intent",
          t.kind == "rephrase", (t.kind, t.intent))


def main():
    for fn in (conversation_follow_ups, conversation_ambiguous_driver, conversation_ambiguous_team,
               conversation_head_to_head, conversation_out_of_scope_keeps_cache,
               conversation_missing_and_double_race, conversation_unclear):
        try:
            fn()
        except Exception as err:                 # a crash is a failure of that scenario
            RESULTS.append((fn.__name__, "crashed", False, repr(err)))
    for scenario, name, ok, detail in RESULTS:
        print(("PASS " if ok else "FAIL ") + f"[{scenario}] {name}" + ("" if ok else f"   -> {detail}"))
    failed = sum(1 for r in RESULTS if not r[2])
    print(f"\n{len(RESULTS) - failed} of {len(RESULTS)} conversation checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

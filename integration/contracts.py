"""
integration/contracts.py - the interfaces between the four members' parts.

Member 4 (integration) owns the data classes below. Members 1-3 plug in by providing:

  Member 1 (nlu/):        classify(message: str) -> IntentResult
                          extract(message: str, intent: str | None) -> Extraction
  Member 3 (llm_layer/):  MODEL_IDS: list[str]
                          generate_answer(model_id: str, ctx: dict) -> AnswerResult
                          generate_explanation(model_id: str, payload: dict) -> AnswerResult
  Member 2 (retrieval/, prediction/): already in place (templates.py, predictor.py)

Only integration/registry.py knows where those functions live. Until a member's module
exists, registry.py falls back to the working stubs in integration/stubs.py.
"""
from dataclasses import dataclass, field
from typing import Optional

PODIUM = "podium_prediction"
OUT_OF_SCOPE = "out_of_scope"


@dataclass
class IntentResult:
    label: Optional[str]            # an intent name, or None when unsure
    status: str = "ok"              # "ok" | "follow_up" (names no intent: keep the cached one)
                                    # | "rephrase" (unsure/too close: ask the user) | "out_of_scope"
    score: float = 0.0
    method: str = ""                # "rules" | "embedding" | "llm"


@dataclass
class Extraction:
    """What THIS message names. Slots use the Cypher template parameter names:
    driver_id, driver_id_2, constructor_id, circuit_id, race_name (e.g. 'Italian Grand Prix'),
    year, year_from, year_to. Do not put cache values here: the session cache merges them."""
    slots: dict = field(default_factory=dict)
    labels: dict = field(default_factory=dict)      # display text per id slot ("Lewis Hamilton")
    ambiguous: dict = field(default_factory=dict)   # slot -> [{"id": 30, "name": "Michael Schumacher"}, ...]
    features: dict = field(default_factory=dict)    # pre-race values the message supplied (grid=1, ...)


@dataclass
class AnswerResult:
    model: str
    text: str = ""
    error: bool = False             # the call failed or no key: the UI shows only "API connection error"
    fallback: bool = False          # text is the direct reading of the retrieved rows
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    prompt: str = ""                # the exact prompt sent (goes into the turn log)


@dataclass
class TurnResult:
    kind: str                       # answer | no_data | clarify | rephrase | refuse | prediction
    text: str = ""                  # assistant wording for every kind except "answer"
    message: str = ""
    intent: Optional[str] = None
    intent_source: str = ""         # "new" | "cached" (follow-up kept the cached intent)
    template: Optional[str] = None
    entities: dict = field(default_factory=dict)    # cache snapshot after this turn
    params: dict = field(default_factory=dict)
    cypher: str = ""
    rows: list = field(default_factory=list)
    scope: str = ""
    subgraph: Optional[dict] = None
    answers: list = field(default_factory=list)     # [AnswerResult, ...] one per chosen model
    prefill: Optional[dict] = None
    retrieval_s: float = 0.0
    log_id: str = ""

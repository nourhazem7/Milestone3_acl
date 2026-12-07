"""
integration/session_state.py - the entity cache and follow-up handling (Section 1.b).

Rules implemented here:
  * The cache stores the last identified entities for the whole session.
  * A message that names a slot REPLACES only that slot group, everything else is kept:
        "And in 2020?"      -> season replaced, driver/team/circuit kept
        "What about Norris?" -> driver replaced, season kept
  * Season is one group: naming a single year clears an old range and vice versa.
  * Out-of-domain messages never reach merge(), so they never clear the cache.
"""
import re

from retrieval.templates import TEMPLATES

# slot group -> the template parameters it owns
SLOT_GROUPS = {
    "driver": ["driver_id"],
    "driver 2": ["driver_id_2"],
    "team": ["constructor_id"],
    "circuit": ["circuit_id"],
    "race": ["race_name"],
    "season": ["year", "year_from", "year_to"],
}
ID_SLOTS = {"driver_id", "driver_id_2", "constructor_id", "circuit_id"}


class SessionState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.entities = {}      # slot -> value (what the Cypher templates need)
        self.labels = {}        # id slot -> readable name, for the interface
        self.intent = None      # cached intent (kept by follow-ups)
        self.template = None    # cached template, so "And in 2020?" re-runs the same question type
        self.pending = None     # open clarification question, if any
        self.history = []       # [{"role": "user"|"assistant", "content": str, "turn": TurnResult|None}]

    # ------------------------------------------------------------------ merge
    def merge(self, slots, labels=None):
        """Replace the slot groups named in `slots`; keep every other cached slot.
        Returns the set of group names that were replaced."""
        labels = labels or {}
        named = {g for g, keys in SLOT_GROUPS.items() if any(k in slots for k in keys)}
        for g in named:
            for k in SLOT_GROUPS[g]:
                self.entities.pop(k, None)
                self.labels.pop(k, None)
        for k, v in slots.items():
            if v is not None:
                self.entities[k] = v
                if k in labels:
                    self.labels[k] = labels[k]
        return named

    # ---------------------------------------------------------------- display
    def display(self):
        """Readable snapshot for the sidebar and the log (None = empty slot)."""
        e, l = self.entities, self.labels
        if "year_from" in e or "year_to" in e:
            season = "{}-{}".format(e.get("year_from", "start"), e.get("year_to", "end"))
        else:
            season = e.get("year")
        return {
            "Driver": l.get("driver_id"),
            "Driver 2": l.get("driver_id_2"),
            "Team": l.get("constructor_id"),
            "Circuit": l.get("circuit_id"),
            "Race": e.get("race_name"),
            "Season": season,
            "Intent": self.intent,
        }


def resolve_params(entities, template_name):
    """Turn cached/named slots into the exact parameters of one template.
    Season is normalised here: 'year' -> year_from=year_to, a range -> year_a/year_b."""
    spec = TEMPLATES[template_name]
    allowed = spec["required"] + spec["optional"]
    e = dict(entities)
    if "year" in e and "year_from" not in e and "year_to" not in e:
        e["year_from"] = e["year_to"] = e["year"]
    if "year_a" in allowed and "year_a" not in e and "year_from" in e and "year_to" in e \
            and e["year_from"] != e["year_to"]:
        e["year_a"], e["year_b"] = sorted((e["year_from"], e["year_to"]))
    if "year" in allowed and "year" not in e and e.get("year_from") is not None \
            and e.get("year_from") == e.get("year_to"):
        e["year"] = e["year_from"]
    return {k: e[k] for k in allowed if e.get(k) is not None}


_STOP = {"the", "a", "i", "mean", "meant", "its", "it", "is", "was", "driver", "please", "ok",
         "okay", "yes", "no", "not", "he", "oh", "one", "sorry"}


def resolve_choice(message, candidates):
    """Match the user's answer to a clarification question ("Ralf", "2", "Michael Schumacher")."""
    m = message.strip().lower()
    if m.isdigit() and 1 <= int(m) <= len(candidates):
        return candidates[int(m) - 1]
    words = [w for w in re.findall(r"[a-z]+", m) if w not in _STOP and len(w) >= 2]
    if not words:
        return None
    hits = [c for c in candidates if all(w in c["name"].lower() for w in words)]
    return hits[0] if len(hits) == 1 else None

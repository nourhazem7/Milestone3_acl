"""
integration/stubs.py - placeholders so the app runs end to end TODAY.

Replace with the real parts (see contracts.py):
  * StubNLU          -> Member 1: nlu.intent.classify, nlu.entities.extract
  * stub_generate_*  -> Member 3: llm_layer (they report "API connection error" and the
                        UI then shows the wording taken from the retrieved rows)
The stub extractor builds name tables from the graph, so it also shows what Member 1's
resolver needs to do. One deliberate shortcut: when a surname matches several drivers but one
has at least 3x the starts of the next, it picks that one (Hamilton), otherwise it asks (Schumacher).
"""
import re
import unicodedata

from .contracts import AnswerResult, Extraction, IntentResult, OUT_OF_SCOPE, PODIUM

MODEL_IDS = ["model-A (stub)", "model-B (stub)", "model-C (stub)"]


def stub_generate_answer(model_id, ctx):
    return AnswerResult(model=model_id, error=True, fallback=True)


def stub_generate_explanation(model_id, payload):
    return AnswerResult(model=model_id, error=True, fallback=True)


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


_ALIASES = {"redbull": "red bull", "red bull racing": "red bull", "mercedes amg": "mercedes",
            "merc": "mercedes", "scuderia ferrari": "ferrari", "alpha tauri": "alphatauri"}

# (intent, regex) - first match wins, specific before general
_RULES = [
    (PODIUM, r"\bpredict|\bpodium (chance|probab)|chance of (a )?podium|will .* (finish|get) .*podium|probabilit"),
    ("head_to_head", r"\bahead\b|head to head|teammate|\bbeat\b|\bvs\b|versus|outqualif"),
    ("qualifying_grid", r"\bpole|\bgrid\b|qualif|\bq3\b|gained|places"),
    ("pit_stops", r"\bpit\b|pit stop"),
    ("constructor_performance", r"reliab|retire|\bdnf\b|constructor|team'?s? points|finish rate"),
    ("season_history", r"champion|points leader|\bleader\b|changed teams|team changes|switched teams|"
                       r"how many drivers|which drivers"),
    ("driver_records", r"nationality|\bborn\b|date of birth|youngest|most wins at|\brecord\b|who is\b"),
    ("race_circuit_facts", r"who won the|winner of|podium (of|at|in) the|where is|located|"
                           r"how many races|races (held|hosted)|grand prix"),
    ("driver_performance", r"\bwins?\b|podiums?|points|finish|average"),
]
_YEAR = r"(19[5-9]\d|20[0-3]\d)"


class Catalog:
    """Name tables. drivers: (id, forename, surname, starts); constructors: (id, name, ref);
    circuits: (id, name, location, ref); races: iterable of Grand Prix names."""

    def __init__(self, drivers, constructors, circuits, races):
        self.full, self.sur = {}, {}
        for did, fn, sn, n in drivers:
            self.full.setdefault(norm(fn + " " + sn), []).append((did, n, fn + " " + sn))
            self.sur.setdefault(norm(sn), []).append((did, n, fn + " " + sn))
        for table in (self.sur,):
            for k in table:
                table[k].sort(key=lambda t: -t[1])
        self.teams = {}
        for cid, name, ref in constructors:
            for key in {norm(name), norm(ref)}:
                self.teams.setdefault(key, (cid, name))
        self.circuits = {}
        for cid, name, loc, ref in circuits:
            for key in {norm(ref), norm(loc), norm(name)}:
                if key:
                    self.circuits.setdefault(key, (cid, name))
        self.races = {norm(r): r for r in races}

    @classmethod
    def load(cls, session):
        d = [(r["id"], r["fn"], r["sn"], r["n"]) for r in session.run(
            "MATCH (d:Driver) OPTIONAL MATCH (d)<-[:BY_DRIVER]-(r:Result) "
            "RETURN d.driverId AS id, d.forename AS fn, d.surname AS sn, count(r) AS n")]
        c = [(r["id"], r["n"], r["ref"]) for r in session.run(
            "MATCH (c:Constructor) RETURN c.constructorId AS id, c.constructor_name AS n, "
            "c.constructorRef AS ref")]
        k = [(r["id"], r["n"], r["loc"], r["ref"]) for r in session.run(
            "MATCH (c:Circuit) RETURN c.circuitId AS id, c.circuit_name AS n, "
            "coalesce(c.circuit_loc,'') AS loc, c.circuitRef AS ref")]
        g = [r["n"] for r in session.run("MATCH (r:Race) RETURN DISTINCT r.name AS n")]
        return cls(d, c, k, g)


def _find(text, keys):
    """[(position, key)] of whole-word occurrences, longest keys first."""
    t, out = " " + text + " ", []
    for key in sorted(keys, key=len, reverse=True):
        if len(key) < 3:
            continue
        for m in re.finditer(r"(?<= )" + re.escape(key) + r"(?= )", t):
            out.append((m.start(), m.end(), key))
    return out


def _overlaps(span, used):
    return any(span[0] < u[1] and u[0] < span[1] for u in used)


class StubNLU:
    def __init__(self, catalog):
        self.cat = catalog

    # ------------------------------------------------------------- intent
    def classify(self, message):
        low = message.lower()
        for intent, rx in _RULES:
            if re.search(rx, low):
                return IntentResult(intent, "ok", 1.0, "rules")
        ext = self.extract(message, None)
        if ext.slots or ext.ambiguous:
            return IntentResult(None, "follow_up", 0.0, "rules")     # names only entities: a follow-up
        if len(low.split()) <= 4:
            return IntentResult(None, "rephrase", 0.0, "rules")      # unclear: ask
        return IntentResult(OUT_OF_SCOPE, "out_of_scope", 1.0, "rules")

    # ----------------------------------------------------------- entities
    def extract(self, message, intent):
        text = norm(re.sub(r"\bgp\b", "grand prix", message.lower()))
        for a, b in _ALIASES.items():
            text = text.replace(norm(a), b)
        slots, labels, amb = {}, {}, {}
        used, drivers, found_driver_spans = [], [], []

        # Grand Prix names first, so "Monaco Grand Prix" is not also read as a circuit
        for s, e, key in _find(text, self.cat.races):
            if not _overlaps((s, e), used):
                used.append((s, e))
                slots["race_name"] = self.cat.races[key]
                break
        # driver full names, then team names, then circuits, then driver surnames
        for s, e, key in _find(text, self.cat.full):
            if not _overlaps((s, e), used):
                used.append((s, e))
                did, _, name = self.cat.full[key][0]
                drivers.append((s, did, name))
        for s, e, key in _find(text, self.cat.teams):
            if not _overlaps((s, e), used):
                used.append((s, e))
                slots["constructor_id"], labels["constructor_id"] = self.cat.teams[key]
                break
        for s, e, key in _find(text, self.cat.circuits):
            if not _overlaps((s, e), used):
                used.append((s, e))
                slots["circuit_id"], labels["circuit_id"] = self.cat.circuits[key]
                break
        for s, e, key in _find(text, self.cat.sur):
            if _overlaps((s, e), used):
                continue
            used.append((s, e))
            cands = self.cat.sur[key]
            if len(cands) > 1 and cands[0][1] < 3 * cands[1][1]:
                amb["driver_id" if not drivers else "driver_id_2"] = [
                    {"id": i, "name": n} for i, _, n in cands[:6]]
            else:
                drivers.append((s, cands[0][0], cands[0][2]))
        drivers.sort()
        for slot, (_, did, name) in zip(("driver_id", "driver_id_2"), drivers):
            slots[slot], labels[slot] = did, name

        # seasons
        raw = message.lower()
        m = re.search(r"(?:between|from)\s+" + _YEAR + r"\s+(?:and|to|until)\s+" + _YEAR, raw) \
            or re.search(_YEAR + r"\s*(?:-|to)\s*" + _YEAR, raw)
        if m:
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            slots["year_from"], slots["year_to"] = a, b
        else:
            years = [int(y) for y in re.findall(_YEAR, raw)]
            before = re.search(r"before\s+" + _YEAR, raw)
            after = re.search(r"(?:after|since)\s+" + _YEAR, raw)
            if before:
                slots["year_to"] = int(before.group(1)) - 1
            elif after:
                slots["year_from"] = int(after.group(1)) + (1 if "after" in after.group(0) else 0)
            elif len(years) == 1:
                slots["year"] = years[0]
            elif len(years) >= 2:
                slots["year_from"], slots["year_to"] = min(years), max(years)

        # pre-race values for the predictor
        feats = {}
        if re.search(r"\bpole\b", raw):
            feats["grid"] = 1
        g = re.search(r"(?:from|grid|start(?:ing|ed)?(?:\s+(?:from|on|in))?)\s*p?(\d{1,2})(?:st|nd|rd|th)?\b", raw) \
            or re.search(r"\bp(\d{1,2})\b", raw)
        if g:
            feats["grid"] = int(g.group(1))
        return Extraction(slots, labels, amb, feats)

"""
nlu/entities.py - entity extraction (Member 1, Section 1.b).

    extract(message, intent) -> Extraction(slots, labels, ambiguous, features)

Returns ONLY what this message names (the session cache, Member 4, merges it with earlier turns).
Slot names are the Cypher template parameter names:
    driver_id, driver_id_2, constructor_id, circuit_id, race_name, year, year_from, year_to
plus `features` (pre-race values such as grid) for the podium-prediction view.

Rules (from the brief):
  * A driver by full name or surname; a team by name or compact alias ("redbull", "mercedes amg");
    a circuit by name or city; a race by Grand Prix name + year; a season or a year range.
  * A surname shared by several drivers ("Schumacher", "Hamilton") is NEVER guessed: the
    candidates go into `ambiguous` and the app asks the user. A full name is never ambiguous.
  * A missing entity is simply absent from `slots`; the pipeline then asks for it.
"""
import re

from integration.contracts import Extraction

from . import lexicon as L

DRIVER_INTENTS = {"driver_performance", "head_to_head", "driver_records", "podium_prediction"}
TEAM_INTENTS = {"constructor_performance"}
TEAM_OVER_DRIVER_RATIO = 3          # "mclaren": team 1923 entries vs Bruce McLaren 103 -> team
FAMOUS_FORENAME_STARTS = 100        # "Lewis" alone may mean Lewis Hamilton -> offered as a candidate

_YEAR = r"(19[5-9]\d|20[0-4]\d)"
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)

# forename -> drivers with that forename and many starts ("lewis" -> Lewis Hamilton)
_FORENAMES = {}
for _did, _full in L.DRIVERS.items():
    if L.DRIVER_STARTS.get(_did, 0) >= FAMOUS_FORENAME_STARTS:
        _FORENAMES.setdefault(L.norm(_full.split(" ")[0]), []).append(_did)


# ---------------------------------------------------------------------------- tokenising
def _tokens(message):
    """Normalised tokens aligned with the raw words (for capital-letter checks).
    'Leclerc's' -> ['leclerc'], 'GP' -> ['grand', 'prix']."""
    out = []
    for m in _TOKEN.finditer(message or ""):
        raw = m.group(0)
        low = L.norm(raw)
        if not low:
            continue
        if low == "s" and out and m.start() > 0 and message[m.start() - 1] in "'’":
            continue                                    # possessive: Leclerc's
        if low == "gp":
            out += [("grand", raw, m.start()), ("prix", raw, m.start())]
            continue
        for part in low.split():
            out.append((part, raw, m.start()))
    return out


def _is_capitalised(raw, start):
    return raw[:1].isupper() and start > 0


# ---------------------------------------------------------------------------- matching
def _find_mentions(toks):
    """Longest phrase first, no overlaps. Returns [(token_index, phrase, entries, raw, start)]."""
    words = [t[0] for t in toks]
    used = [False] * len(words)
    found = []
    for n in range(min(L.MAX_WORDS, len(words)), 0, -1):
        for i in range(len(words) - n + 1):
            if any(used[i:i + n]):
                continue
            phrase = " ".join(words[i:i + n])
            entries = L.LEXICON.get(phrase)
            if not entries:
                continue
            if n == 1 and phrase in L.COMMON_WORDS and not _is_capitalised(toks[i][1], toks[i][2]):
                continue                                # "which driver" is not Paddy Driver
            if n == 1 and len(phrase) <= 2 and phrase != "rb":
                continue                                # too short to be a name
            found.append((i, phrase, entries, toks[i][1], toks[i][2]))
            for k in range(i, i + n):
                used[k] = True
    return sorted(found, key=lambda f: f[0])


def _driver_candidates(phrase, entries):
    ids = [e["id"] for e in entries if e["kind"] == "surname"]
    for did in _FORENAMES.get(phrase, []):              # "Lewis" -> also Lewis Hamilton
        if did not in ids:
            ids.append(did)
    ids.sort(key=lambda d: -L.DRIVER_STARTS.get(d, 0))
    return [{"id": d, "name": L.DRIVERS[d]} for d in ids]


def _team_or_driver(entries, phrase, intent):
    """For a word that is both a team and a surname: 'team' or 'driver'."""
    if intent in TEAM_INTENTS:
        return "team"
    team_n = max(L.TEAM_ENTRIES.get(e["id"], 0) for e in entries if e["kind"] == "constructor")
    driver_n = sum(L.DRIVER_STARTS.get(e["id"], 0) for e in entries if e["kind"] == "surname")
    return "team" if team_n >= TEAM_OVER_DRIVER_RATIO * max(driver_n, 1) else "driver"


# ---------------------------------------------------------------------------- years
def _years(raw):
    text = raw.lower().replace("–", "-").replace("—", "-")
    slots = {}
    m = (re.search(r"(?:between|from)\s+" + _YEAR + r"\s+(?:and|to|until|till|through)\s+" + _YEAR, text)
         or re.search(_YEAR + r"\s*(?:-|to|until|through)\s*" + _YEAR, text))
    if m:
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        slots["year_from"], slots["year_to"] = a, b
        return slots
    decade = re.search(r"\b(19[5-9]0|20[0-4]0)'?s\b", text)
    if decade:
        start = int(decade.group(1))
        slots["year_from"], slots["year_to"] = start, start + 9
        return slots
    before = re.search(r"\b(?:before|prior to|until)\s+" + _YEAR, text)
    after = re.search(r"\b(after|since|from)\s+" + _YEAR, text)
    if before:
        slots["year_to"] = int(before.group(1)) - (0 if "until" in before.group(0) else 1)
        return slots
    if after:
        year = int(after.group(2))
        slots["year_from"] = year + 1 if after.group(1) == "after" else year
        return slots
    years = sorted({int(y) for y in re.findall(r"\b" + _YEAR + r"\b", text)})
    if len(years) == 1:
        slots["year"] = years[0]
    elif len(years) >= 2:
        slots["year_from"], slots["year_to"] = years[0], years[-1]
    return slots


# ---------------------------------------------------------------------------- prediction features
def _features(raw):
    text = raw.lower()
    feats = {}
    if re.search(r"\b(from|on|starting (?:from|on)|starts? (?:from|on))\s+(the\s+)?pole\b", text) \
            or re.search(r"\bpole[- ]sitter\b", text):
        feats["grid"] = 1
    g = (re.search(r"\b(?:from|starting|starts?|started)\s+(?:from\s+|on\s+|in\s+)?(?:grid\s+)?"
                   r"(?:p|position\s+|slot\s+)?(\d{1,2})(?:st|nd|rd|th)?\b(?!\s*(?:races?|wins?|points?))", text)
         or re.search(r"\bgrid\s+(?:position\s+|slot\s+)?(\d{1,2})\b", text)
         or re.search(r"\bp(\d{1,2})\s+(?:on the grid|start)\b", text))
    if g and 1 <= int(g.group(1)) <= 30:
        feats["grid"] = int(g.group(1))
    return feats


# ---------------------------------------------------------------------------- main entry
def extract(message, intent=None):
    slots, labels, ambiguous = {}, {}, {}
    drivers = []                                   # (position, id or None, label, candidates)

    for pos, phrase, entries, raw, start in _find_mentions(_tokens(message)):
        kinds = {e["kind"] for e in entries}

        if "race" in kinds:
            slots.setdefault("race_name", entries[0]["id"])
            continue
        if "driver" in kinds:                       # a full name is never ambiguous
            e = next(x for x in entries if x["kind"] == "driver")
            drivers.append((pos, e["id"], e["label"], None))
            continue
        if "circuit" in kinds and "circuit_id" not in slots:
            circ = [e for e in entries if e["kind"] == "circuit"]
            if len(circ) == 1:
                slots["circuit_id"], labels["circuit_id"] = circ[0]["id"], circ[0]["label"]
            else:
                ambiguous["circuit_id"] = [{"id": e["id"], "name": e["label"]} for e in circ]
            continue
        team_hit = "constructor" in kinds
        driver_hit = "surname" in kinds
        if team_hit and driver_hit:
            if _team_or_driver(entries, phrase, intent) == "team":
                driver_hit = False
            else:
                team_hit = False
        if team_hit and "constructor_id" not in slots:
            teams = [e for e in entries if e["kind"] == "constructor"]
            if len({e["id"] for e in teams}) == 1:
                slots["constructor_id"], labels["constructor_id"] = teams[0]["id"], teams[0]["label"]
            else:
                ambiguous["constructor_id"] = [{"id": e["id"], "name": e["label"]} for e in teams]
            continue
        if driver_hit:
            cands = _driver_candidates(phrase, entries)
            if len(cands) == 1:
                drivers.append((pos, cands[0]["id"], cands[0]["name"], None))
            else:
                drivers.append((pos, None, None, cands))

    # first driver -> driver_id, second distinct driver -> driver_id_2 (head-to-head)
    seen, slot_names = set(), iter(("driver_id", "driver_id_2"))
    for _, did, label, cands in drivers:
        if did is not None and did in seen:
            continue
        slot = next(slot_names, None)
        if slot is None:
            break
        if did is None:
            ambiguous[slot] = cands
        else:
            seen.add(did)
            slots[slot], labels[slot] = did, label

    slots.update(_years(message))

    # "Monza 2021" names a circuit and one season: if exactly one Grand Prix was held there
    # that year, that is the race (2020 Silverstone held two, so then the app asks).
    if "race_name" not in slots and "circuit_id" in slots and "year" in slots:
        names = L.RACES_AT.get((slots["circuit_id"], slots["year"]), [])
        if len(names) == 1:
            slots["race_name"] = names[0]

    return Extraction(slots=slots, labels=labels, ambiguous=ambiguous, features=_features(message))


# ---------------------------------------------------------------------------- masking (for the embedding classifier)
_PLACEHOLDER = {"race": "[RACE]", "driver": "[DRIVER]", "surname": "[DRIVER]", "circuit": "[CIRCUIT]",
                "constructor": "[TEAM]"}


def mask(message):
    """Replace names and years with placeholders, using the same matching as extract():
    'How many points did Norris score in 2021?' -> 'How many points did [DRIVER] score in [YEAR]?'
    The embedding classifier compares question TYPES, so names and years are noise for it."""
    text = message or ""
    toks = _tokens(text)
    spans = []
    for pos, phrase, entries, raw, start in _find_mentions(toks):
        kinds = {e["kind"] for e in entries}
        n = len(phrase.split())
        last = toks[min(pos + n - 1, len(toks) - 1)]
        end = last[2] + len(last[1])
        if "race" in kinds:
            kind = "race"
        elif "driver" in kinds:
            kind = "driver"
        elif "circuit" in kinds:
            kind = "circuit"
        elif "constructor" in kinds and "surname" in kinds:
            kind = "constructor" if _team_or_driver(entries, phrase, None) == "team" else "driver"
        else:
            kind = "constructor" if "constructor" in kinds else "driver"
        spans.append((start, end, _PLACEHOLDER[kind]))
    for start, end, ph in sorted(spans, reverse=True):
        text = text[:start] + ph + text[end:]
    text = re.sub(r"\b(19[5-9]\d|20[0-4]\d)s?\b", "[YEAR]", text)
    return re.sub(r"\[RACE\]\s+(Grand Prix|GP)\b", "[RACE]", text, flags=re.I)


# ---------------------------------------------------------------------------- follow-up form
_FOLLOW_CUE = re.compile(r"^\s*(and|but|also|then|now|ok(ay)?|so|what about|how about|same for|same but|"
                         r"what if|for|in|at|with)\b", re.I)
_STOP = {"a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "for", "to", "from", "with", "by", "about",
         "what", "which", "who", "how", "when", "where", "did", "does", "do", "is", "was", "were", "are", "be",
         "his", "her", "he", "she", "him", "it", "its", "that", "this", "then", "there", "same", "also", "ok",
         "okay", "please", "me", "now", "so", "one", "s", "season", "year", "instead"}


def looks_like_follow_up(message):
    """A follow-up adds or swaps an entity in the previous question: it starts with a cue
    ("And in 2020?", "What about Norris?") or has almost no words besides names and years ("2021?").
    A full question that merely names someone ("Webber or Vettel, who finished higher?") is NOT one."""
    if _FOLLOW_CUE.search(message or ""):
        return True
    placeholders = {"driver", "team", "circuit", "race", "year"}      # [DRIVER], [YEAR], ... after masking
    content = [w for w in re.findall(r"[a-z]+", mask(message).lower()) if w not in _STOP and w not in placeholders]
    return len(content) <= 1

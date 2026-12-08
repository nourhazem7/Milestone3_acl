"""
nlu/lexicon.py - name tables that turn words into knowledge-graph IDs (Member 1).

Built once, at import time, from the same CSV files that create_kg.py loads into the
graph (kg/*.csv), so every ID here is exactly the ID in Neo4j. No database is needed,
so entity extraction can be tested offline.

One table, `LEXICON`, maps a normalised phrase to every entity it can mean:
    "monaco grand prix" -> [race]
    "monza"             -> [circuit 14]
    "red bull"          -> [constructor 9]
    "lewis hamilton"    -> [driver 1]
    "hamilton"          -> [driver 1, driver 708]       (several drivers -> ask the user)
    "mclaren"           -> [constructor 1, driver 102]   (team or surname -> resolved in entities.py)
"""
import csv
import os
import re
import unicodedata
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KG_DIR = os.path.join(ROOT, "kg")


def norm(text):
    """Lowercase, strip accents, keep letters/digits only: 'Pérez' -> 'perez'."""
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _rows(name):
    with open(os.path.join(KG_DIR, name + ".csv"), newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------- raw tables
DRIVERS = {int(r["driverId"]): (r["forename"] + " " + r["surname"]).strip() for r in _rows("drivers")}
CONSTRUCTORS = {int(r["constructorId"]): r["name"].replace("&amp;", "&") for r in _rows("constructors")}
CIRCUITS = {int(r["circuitId"]): r["name"] for r in _rows("circuits")}
RACES = [(r["name"], int(r["year"]), int(r["circuitId"])) for r in _rows("races")]

# race entries per driver / constructor: used to order candidates and to settle team-vs-surname words
DRIVER_STARTS, TEAM_ENTRIES = defaultdict(int), defaultdict(int)
for r in _rows("results"):
    DRIVER_STARTS[int(r["driverId"])] += 1
    TEAM_ENTRIES[int(r["constructorId"])] += 1

# ----------------------------------------------------------------------------- curated aliases
# Short names and nicknames people actually type. Every target ID was checked in constructors.csv.
TEAM_ALIASES = {
    "redbull": 9, "red bull racing": 9, "rbr": 9,
    "mercedes amg": 131, "mercedes amg petronas": 131, "merc": 131,
    "scuderia ferrari": 6,
    "alpha tauri": 213, "racing bulls": 215, "visa cash app rb": 215, "vcarb": 215, "rb": 215,
    "alpine": 214, "haas": 210, "kick sauber": 15, "stake": 15,
    "aston martin": 117, "racing point": 211, "force india": 10, "toro rosso": 5,
}
# Circuit nicknames and cities. "barcelona" means the modern Spanish GP venue (Catalunya);
# the 1950s Barcelona tracks (Montjuic, Pedralbes) stay reachable by their own names.
CIRCUIT_ALIASES = {
    "barcelona": 4, "catalunya": 4, "catalonia": 4, "montmelo": 4,
    "cota": 69, "austin": 69, "circuit of the americas": 69,
    "interlagos": 18, "sao paulo": 18,
    "red bull ring": 70, "spielberg": 70,
    "yas marina": 24, "abu dhabi": 24,
    "lusail": 78, "losail": 78,
    "singapore": 15, "marina bay": 15,
    "melbourne": 1, "albert park": 1,
    "bahrain": 3, "sakhir": 3,
    "montreal": 7, "gilles villeneuve": 7,
    "mexico city": 32, "hermanos rodriguez": 32,
    "paul ricard": 34, "le castellet": 34,
    "spa francorchamps": 13, "francorchamps": 13,
    "portimao": 75, "algarve": 75,
    "budapest": 11, "hockenheim": 10, "nurburgring": 20,
    "las vegas": 80, "vegas": 80,
}
# Circuit refs that are also driver surnames: never use them as circuit keys.
CIRCUIT_KEY_BLOCKLIST = {"galvez", "george", "rodriguez", "villeneuve", "california"}

# Words that are real surnames or team names but are ALSO ordinary English words in F1 questions.
# They only count when written with a capital letter (and not as the first word), or as part of
# a full name: "which driver had the best speed" never becomes Paddy Driver or Scott Speed.
COMMON_WORDS = {
    "driver", "speed", "pace", "force", "may", "march", "moss", "hunt", "mass", "love", "lovely",
    "rose", "ruby", "brown", "green", "greene", "hall", "hill", "fry", "bell", "ball", "banks",
    "cross", "craft", "crook", "drake", "duke", "fisher", "hart", "james", "lewis", "marsh",
    "miles", "owen", "palm", "piper", "said", "sharp", "simon", "south", "stuck", "walker",
    "ward", "webb", "wilds", "gamble", "grim", "tingle", "cannon", "gaze", "george", "martin",
    "turner", "taylor", "scott", "brooks", "long", "young", "power", "field", "wall", "parsons",
    "era", "life", "token", "eagle", "shadow", "arrows", "pacific", "ensign", "alta", "virgin",
    "manor", "kurtis", "simca", "lambo", "team", "time", "points", "best", "most", "start",
}

# Countries with exactly one circuit in the data are safe circuit aliases ("Hungary" -> Hungaroring).
_COUNTRY_SINGLE = {}


# ----------------------------------------------------------------------------- build LEXICON
LEXICON = defaultdict(list)          # phrase -> [{"kind", "id", "label"}]
_seen = set()


def _add(phrase, kind, ident, label):
    key = norm(phrase)
    if not key or (key, kind, ident) in _seen:
        return
    _seen.add((key, kind, ident))
    LEXICON[key].append({"kind": kind, "id": ident, "label": label})


# drivers: full name and surname
for r in _rows("drivers"):
    did = int(r["driverId"])
    _add(r["forename"] + " " + r["surname"], "driver", did, DRIVERS[did])
    _add(r["surname"], "surname", did, DRIVERS[did])
    words = norm(r["surname"]).split()
    if len(words) > 1 and len(words[-1]) >= 4:     # "Pablo Montoya" -> also "Montoya", "de Cesaris" -> "Cesaris"
        _add(words[-1], "surname", did, DRIVERS[did])

# constructors: official name, ref, aliases
for r in _rows("constructors"):
    cid = int(r["constructorId"])
    _add(CONSTRUCTORS[cid], "constructor", cid, CONSTRUCTORS[cid])
    _add(r["constructorRef"], "constructor", cid, CONSTRUCTORS[cid])
for alias, cid in TEAM_ALIASES.items():
    _add(alias, "constructor", cid, CONSTRUCTORS[cid])
# "Lotus" alone is three different teams (Team Lotus 1958-94, Lotus Racing 2010-11, Lotus F1 2012-15):
# ambiguous on purpose, so the app asks instead of guessing.
for cid in (32, 205, 208):
    _add("lotus", "constructor", cid, CONSTRUCTORS[cid])

# circuits: name, city, ref (unless it collides with a surname), unique country, aliases
_by_country = defaultdict(list)
for r in _rows("circuits"):
    cid = int(r["circuitId"])
    _add(r["name"], "circuit", cid, CIRCUITS[cid])
    if norm(r["location"]) not in CIRCUIT_KEY_BLOCKLIST:
        _add(r["location"], "circuit", cid, CIRCUITS[cid])
    if norm(r["circuitRef"]) not in CIRCUIT_KEY_BLOCKLIST:
        _add(r["circuitRef"], "circuit", cid, CIRCUITS[cid])
    _by_country[norm(r["country"])].append(cid)
for country, ids in _by_country.items():
    if len(ids) == 1 and country not in {"united states", "usa", "uk"}:
        _COUNTRY_SINGLE[country] = ids[0]
        _add(country, "circuit", ids[0], CIRCUITS[ids[0]])
for alias, cid in CIRCUIT_ALIASES.items():
    LEXICON[norm(alias)] = [e for e in LEXICON[norm(alias)] if e["kind"] != "circuit"]  # alias wins
    _seen.discard((norm(alias), "circuit", cid))
    _add(alias, "circuit", cid, CIRCUITS[cid])
# the two 1950s Barcelona tracks share the city key with Catalunya: the alias above keeps only Catalunya

# races: every Grand Prix name (the year is a separate slot)
RACE_NAMES = sorted({name for name, _, _ in RACES})
for name in RACE_NAMES:
    _add(name, "race", name, name)

MAX_WORDS = max(len(k.split()) for k in LEXICON)

# race lookup for "circuit + year" -> the single Grand Prix held there that year (if exactly one)
RACES_AT = defaultdict(list)          # (circuit_id, year) -> [race name]
for name, year, cid in RACES:
    RACES_AT[(cid, year)].append(name)

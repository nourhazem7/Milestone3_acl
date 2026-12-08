"""
nlu/rules.py - rule-based intent classifier (Member 1, Section 1.a, approach 1).

    classify_rules(message) -> IntentResult(label, status, score, method="rules")

How it decides:
  1. Out of scope has its OWN rules: non-F1 topics, and F1 questions the knowledge graph cannot
     answer (salaries, sprint races, lap-by-lap times, car specifications, future championships).
  2. Every intent has weighted keyword and PARAPHRASE patterns ("X vs Y", "who beat whom",
     "finished ahead more often" all mean head_to_head). Each matching pattern adds its weight.
  3. The extracted entities are evidence too: a team and no driver turns a points/wins question
     into constructor_performance; two drivers point to head_to_head.
  4. No intent words but entities present ("And in 2020?", "What about Norris?") is a FOLLOW-UP:
     status "rephrase" with no label, so the pipeline keeps the cached intent.
  5. Ties are broken by a fixed order (most specific intent first), so results are deterministic.
"""
import re

from integration.contracts import IntentResult, OUT_OF_SCOPE, PODIUM

from .entities import extract

INTENTS = ["driver_performance", "constructor_performance", "head_to_head", "race_circuit_facts",
           "qualifying_grid", "pit_stops", "season_history", "driver_records", PODIUM, OUT_OF_SCOPE]

# Most specific first: used only to break exact ties.
PRIORITY = [PODIUM, "pit_stops", "qualifying_grid", "head_to_head", "season_history",
            "driver_records", "race_circuit_facts", "constructor_performance", "driver_performance"]

# ------------------------------------------------------------------ out of scope (checked first)
OUT_OF_SCOPE_PATTERNS = [
    # not Formula 1 at all
    r"\bweather\b|\bforecast for (today|tomorrow)\b|\brecipe\b|\bmovie\b|\bfilm\b|\bsong\b|\blyrics\b",
    r"\bstock\b|\bbitcoin\b|\bcrypto\b|\bfootball\b|\bsoccer\b|\bnba\b|\btennis\b|\bcricket\b|\bgolf\b",
    r"\bcapital of\b|\btranslate\b|\btell me a joke\b|\bjoke\b|\bhomework\b|\bwrite (me )?(a|an|some) (poem|essay|code|story)\b",
    # Formula 1, but not in the knowledge graph
    r"\bsalar(y|ies)\b|\bearn(s|ed|ing)?\b|\bpaid\b|\bnet worth\b|\bcontract\b|\bsponsor",
    r"\bgirlfriend\b|\bwife\b|\bmarried\b|\binstagram\b|\btwitter\b",
    r"\bhorse ?power\b|\bengine (power|spec|specification)|\bdownforce\b|\baerodynamic|\bcar (weight|spec|design)",
    r"\btyre compound|\btire compound|\bwhich tyres?\b|\bwhich tires?\b|\bfuel (load|consumption)",
    r"\bsprint\b|\blap \d+\b|\blap[- ]by[- ]lap\b|\blap times?\b|\bfastest lap\b|\bsector times?\b",
    r"\btickets?\b|\bstream(ing)?\b|\bwatch (it )?live\b|\bmerch",
    r"\bwill .{0,40}\b(win|take) the (20(2[5-9]|[3-9]\d)\s+)?(championship|title|world championship)\b",
    r"\b20(2[5-9]|[3-9]\d) (season|championship|calendar)\b",
]

# ------------------------------------------------------------------ intent patterns: (regex, weight)
PATTERNS = {
    PODIUM: [
        (r"\bpredict(ion|ed)?\b|\bforecast\b", 3),
        (r"\b(podium|top[- ]?(3|three)) (chances?|probability|odds)\b|\bchances? (of|for) (a |the )?(podium|top[- ]?(3|three))\b", 3),
        (r"\bprobability\b|\blikel(y|ihood)\b|\bodds\b|\bestimate\b", 2),
        (r"\b(will|would|could|can) .{1,40}\b(finish|end up|get|make|reach|be) .{0,15}\b(on the )?(podium|top[- ]?(3|three))\b", 3),
    ],
    "pit_stops": [
        (r"\bpit[- ]?stops?\b|\bpitstops?\b|\bpit lane\b|\bin the pits\b|\bpitted\b|\bboxed\b", 3),
        (r"\b(tyre|tire) (change|stop)s?\b|\bstops? (did|per|on average)\b|\bhow many stops\b|\bstationary\b", 2),
    ],
    "qualifying_grid": [
        (r"\bpoles?\b|\bpole positions?\b|\bpole[- ]sitters?\b", 3),
        (r"\bqualif(y|ying|ied|ier)\b|\bq3\b|\bq2\b|\bknockout\b|\bshoot ?out\b", 3),
        (r"\b(places?|positions?|spots?) (gained|made up)\b|\bgained (the )?most\b|\bgain(ed)? .{0,15}\bplaces\b|\bclimb(ed|er|ers)?\b|\bmoved up\b|\bmade up .{0,15}\b(places|positions)\b|\bcharge through\b", 3),
        (r"\b(starting|grid) (position|slot)s?\b|\bstarted (from|on)\b|\bgrid\b", 1.5),
    ],
    "head_to_head": [
        (r"\bvs\.?\b|\bversus\b|\bhead[- ]to[- ]head\b|\bh2h\b", 3),
        (r"\bteam[- ]?mates?\b|\bteammate battle\b|\bintra[- ]team\b", 3),
        (r"\bbeat\b|\bout[- ]?(scored|performed|qualified|raced)\b|\bahead of\b|\bfinished ahead\b|\b(was|is) (better|faster|ahead)\b|\bwho (was|is) (better|faster|ahead)\b|\bbetter than\b|\bcompare(d)?\b|\bcomparison\b|\bagainst\b", 2),
    ],
    "season_history": [
        (r"\bchampion(s|ship)?\b|\btitle\b|\bpoints leader\b|\b(led|lead|leading) the (season|championship|standings)\b|\bstandings\b", 3),
        (r"\bmost points (in|during|of)\b|\btop (points )?scorers?\b|\bscored the most points\b|\bmost points\b", 2.5),
        (r"\bhow many drivers\b|\bwhich drivers (raced|competed|took part|were)\b|\bdrivers (raced|competed|took part)\b|\bentry list\b|\bline-?ups?\b|\bgrid size\b", 3),
        (r"\b(changed|switched|swapped|moved|left|joined) (teams?|constructors?)\b|\bteam (changes|switches|moves)\b|\bnew teams?\b|\bmoved to (a )?(new|another|different) team\b", 3),
    ],
    "driver_records": [
        (r"\bnationality\b|\bwhere (is|was) .{1,30} from\b|\bborn\b|\bbirth(day|date)?\b|\bdate of birth\b|\bhow old\b|\bage\b", 3),
        (r"\b(car|race|racing|driver) number\b|\bdriver code\b|\bthree[- ]letter\b|\bwho is\b|\bwho was\b|\btell me about\b|\bprofile\b", 2.5),
        (r"\byoungest\b|\boldest\b", 3),
        (r"\bmost (wins|victories|successful)\b|\bwon the most\b|\b(record|most) .{0,10}\bat\b|\bmost .{0,10}\bwinners?\b|\bking of\b", 2),
    ],
    "race_circuit_facts": [
        (r"\bwho won the\b|\bwinner of\b|\bwon the .{0,30}grand prix\b|\bwho won\b|\bwin(ner)? at\b", 2.5),
        (r"\bpodium (of|at|in|for) the\b|\b(full |final )?(results?|classification) (of|for|at)\b|\btop (3|three) (at|in|of)\b|\bwho (finished|came) (second|third|2nd|3rd)\b|\bfinishing order\b", 3),
        (r"\bwhere is\b|\blocated\b|\blocation\b|\bwhich (country|city)\b|\bwhat country\b", 3),
        (r"\b(races?|grands? prix) (were |was |have been |has been )?(held|hosted|run|staged)\b|\bhosted\b|\bhow many (races|grands? prix) (at|in|has|have|did|were)\b|\bfirst (race|grand prix|year)\b|\blast (race|grand prix|year)\b", 2.5),
        (r"\bcircuit\b|\btrack\b|\bvenue\b", 1),
    ],
    "constructor_performance": [
        (r"\breliab(le|ility)\b|\bretire(d|ments?)?\b|\bdnfs?\b|\bdid not finish\b|\bnon[- ]?finish(es)?\b|\bfinish(ing)? (rate|record)\b|\bbreak ?downs?\b|\bmechanical\b|\bclassified finish", 3),
        (r"\bconstructors?\b|\bteams?'?s? (points|wins|results|season|performance)\b|\bmanufacturer\b|\bthe team\b", 2),
    ],
    "driver_performance": [
        (r"\bpoints?\b|\bscored?\b|\bwins?\b|\bwon\b|\bvictor(y|ies)\b|\bpodiums?\b|\btop[- ]?(3|three) finish", 1.5),
        (r"\bstarts?\b|\braces? (did|has|have)\b|\bhow many races\b|\baverage (finish|position)\b|\bbest (finish|result)\b|\bcareer\b", 1.5),
        (r"\bhow (well|good) did\b|\bperform(ed|ance)?\b|\bstats\b|\bstatistics\b|\brecord at\b|\bresults? at\b|\bdo at\b|\bdid .{1,20} do\b", 1.5),
    ],
}
_COMPILED = {k: [(re.compile(rx, re.I), w) for rx, w in v] for k, v in PATTERNS.items()}
_OOS = [re.compile(rx, re.I) for rx in OUT_OF_SCOPE_PATTERNS]
_F1_WORDS = re.compile(r"\b(f1|formula ?1|formula one|grand prix|gp|race|races|driver|drivers|team|teams|"
                       r"constructor|circuit|track|season|lap|pit|pole|podium|champion|points|wins?|won)\b", re.I)


def _scores(message, ext):
    scores = {k: sum(w for rx, w in pats if rx.search(message)) for k, pats in _COMPILED.items()}
    has_driver = "driver_id" in ext.slots or "driver_id" in ext.ambiguous
    two_drivers = has_driver and ("driver_id_2" in ext.slots or "driver_id_2" in ext.ambiguous)
    has_team = "constructor_id" in ext.slots or "constructor_id" in ext.ambiguous
    has_circuit = "circuit_id" in ext.slots
    if not any(scores.values()):
        return scores                                   # follow-up / unclear: entities alone never pick an intent

    # a team and no driver: points/wins/podiums are the constructor's
    if has_team and not has_driver and scores["driver_performance"]:
        scores["constructor_performance"] += scores["driver_performance"]
        scores["driver_performance"] = 0
    # two drivers: a comparison
    if two_drivers:
        scores["head_to_head"] += 2
    # "most wins at Monza" with no driver named is a record question, with a driver it is performance
    if has_circuit and not has_driver and re.search(r"\bmost (wins|victories)\b|\bwon the most\b", message, re.I):
        scores["driver_records"] += 2
        scores["driver_performance"] = 0
    # "who won the 2019 German GP" is a race fact, not a driver's tally
    if ("race_name" in ext.slots or (has_circuit and "year" in ext.slots)) and re.search(r"\bwho won\b|\bwinner\b", message, re.I):
        scores["race_circuit_facts"] += 2
    # "how many podiums did Leclerc get" names a driver: favour the driver's tally over race facts
    if has_driver and not two_drivers and scores["driver_performance"] and not re.search(r"\bwho won\b|\bwinner\b", message, re.I):
        scores["driver_performance"] += 1
    return scores


def classify_rules(message):
    text = message or ""
    ext = extract(text, None)

    # 1) out of scope by explicit rules (an explicit prediction request about a driver still wins)
    oos_hit = any(rx.search(text) for rx in _OOS)
    scores = _scores(text, ext)
    if oos_hit and not (scores[PODIUM] >= 3 and "driver_id" in ext.slots | ext.ambiguous.keys()
                        and not re.search(r"championship|title|sprint", text, re.I)):
        return IntentResult(OUT_OF_SCOPE, "out_of_scope", 1.0, "rules")

    best = max(scores.values())
    if best <= 0:
        # 2) no intent words: a follow-up if it names entities or is very short, otherwise out of scope
        named = ext.slots or ext.ambiguous or ext.features
        if named or len(text.split()) <= 4:
            return IntentResult(None, "rephrase", 0.0, "rules")
        if not _F1_WORDS.search(text):
            return IntentResult(OUT_OF_SCOPE, "out_of_scope", 1.0, "rules")
        return IntentResult(None, "rephrase", 0.0, "rules")

    # 3) the highest score wins; exact ties go to the more specific intent
    top = [k for k, v in scores.items() if v == best]
    label = min(top, key=PRIORITY.index)
    total = sum(v for v in scores.values() if v > 0)
    return IntentResult(label, "ok", round(best / total, 3), "rules")

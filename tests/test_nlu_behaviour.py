"""
tests/test_nlu_behaviour.py - behaviour test suite for Member 1's NLU (classifier + entity extraction).

Not an accuracy benchmark (those are eval/intent_labelled_set.json and intent_holdout_set.json):
a wide safety net of realistic messages, each with the behaviour we expect, grouped by situation.
Cases marked KNOWN are documented limitations: reported, not counted as failures.

Run from the repository root:   python -m tests.test_nlu_behaviour
"""
from nlu import lexicon as L
from nlu.entities import extract
from nlu.intent import classify

_FULL = {v: k for k, v in L.DRIVERS.items()}
_TEAM = {v: k for k, v in L.CONSTRUCTORS.items()}
_CIRC = {v: k for k, v in L.CIRCUITS.items()}


def D(name):                      # driver id by full name, as in drivers.csv
    return _FULL[name]


def T(name):                      # constructor id by name
    return _TEAM[name]


def C(name):                      # circuit id by name
    return _CIRC[name]


DP, CP, H2H, RF = "driver_performance", "constructor_performance", "head_to_head", "race_circuit_facts"
QG, PIT, SH, DR = "qualifying_grid", "pit_stops", "season_history", "driver_records"
POD, OOS, FU, RE = "podium_prediction", "out_of_scope", "follow_up", "rephrase"

# (group, message, expected label/status, expected slots (subset), expected ambiguous slots, known_limitation)
CASES = [
    # ---------------------------------------------------------------- 1. every intent, several phrasings
    ("intent", "How many podiums did Leclerc get in 2022?", DP, {"driver_id": D("Charles Leclerc"), "year": 2022}, set(), False),
    ("intent", "What was Max Verstappen's points total in 2023?", DP, {"driver_id": D("Max Verstappen"), "year": 2023}, set(), False),
    ("intent", "How many races has Fernando Alonso started in his career?", DP, {"driver_id": D("Fernando Alonso")}, set(), False),
    ("intent", "What is Alonso's average finish at Monaco?", DP, {"driver_id": D("Fernando Alonso"), "circuit_id": C("Circuit de Monaco")}, set(), False),
    ("intent", "How did Lando Norris perform in 2024?", DP, {"driver_id": D("Lando Norris"), "year": 2024}, set(), False),
    ("intent", "How many points did Ferrari score in 2019?", CP, {"constructor_id": T("Ferrari"), "year": 2019}, set(), False),
    ("intent", "How reliable was Williams between 2014 and 2021?", CP, {"constructor_id": T("Williams"), "year_from": 2014, "year_to": 2021}, set(), False),
    ("intent", "How many DNFs did Haas have in 2018?", CP, {"constructor_id": T("Haas F1 Team"), "year": 2018}, set(), False),
    ("intent", "How did Ferrari fare in 2019?", CP, {"constructor_id": T("Ferrari")}, set(), False),
    ("intent", "Who finished ahead more often, Norris or Ricciardo?", H2H, {"driver_id": D("Lando Norris"), "driver_id_2": D("Daniel Ricciardo")}, set(), False),
    ("intent", "Charles Leclerc vs Carlos Sainz at Ferrari", H2H, {"driver_id": D("Charles Leclerc"), "driver_id_2": D("Carlos Sainz"), "constructor_id": T("Ferrari")}, set(), False),
    ("intent", "Did Vettel beat Webber as teammates?", H2H, {"driver_id": D("Sebastian Vettel"), "driver_id_2": D("Mark Webber")}, set(), False),
    ("intent", "Who won the 2019 German Grand Prix?", RF, {"race_name": "German Grand Prix", "year": 2019}, set(), False),
    ("intent", "Who finished on the podium at the 2021 Abu Dhabi GP?", RF, {"race_name": "Abu Dhabi Grand Prix", "year": 2021}, set(), False),
    ("intent", "Where is Suzuka?", RF, {"circuit_id": C("Suzuka Circuit")}, set(), False),
    ("intent", "How many races has Monza hosted?", RF, {"circuit_id": C("Autodromo Nazionale di Monza")}, set(), False),
    ("intent", "How many poles did Verstappen get in 2023?", QG, {"year": 2023}, {"driver_id"}, False),
    ("intent", "How many pole positions did Max Verstappen take in 2023?", QG, {"driver_id": D("Max Verstappen"), "year": 2023}, set(), False),
    ("intent", "How many Q3 appearances did Alonso have in 2015?", QG, {"driver_id": D("Fernando Alonso"), "year": 2015}, set(), False),
    ("intent", "Who gained the most places at Monza in 2021?", QG, {"circuit_id": C("Autodromo Nazionale di Monza"), "year": 2021}, set(), False),
    ("intent", "What was the fastest pit stop at the 2023 Qatar Grand Prix?", PIT, {"race_name": "Qatar Grand Prix", "year": 2023}, set(), False),
    ("intent", "How many pit stops did drivers make on average in 2019?", PIT, {"year": 2019}, set(), False),
    ("intent", "Who won the 2008 championship?", SH, {"year": 2008}, set(), False),
    ("intent", "Who scored the most points in 2016?", SH, {"year": 2016}, set(), False),
    ("intent", "How many drivers raced in 2010?", SH, {"year": 2010}, set(), False),
    ("intent", "Which drivers changed teams between 2020 and 2021?", SH, {"year_from": 2020, "year_to": 2021}, set(), False),
    ("intent", "What is Charles Leclerc's nationality?", DR, {"driver_id": D("Charles Leclerc")}, set(), False),
    ("intent", "When was Fernando Alonso born?", DR, {"driver_id": D("Fernando Alonso")}, set(), False),
    ("intent", "Who has the most wins at Silverstone?", DR, {"circuit_id": C("Silverstone Circuit")}, set(), False),
    ("intent", "Who is the youngest race winner?", DR, {}, set(), False),

    # ---------------------------------------------------------------- 2. ambiguous names: ask, never guess
    ("ambiguous", "How many wins did Schumacher have?", DP, {}, {"driver_id"}, False),
    ("ambiguous", "How many wins did Hamilton have?", DP, {}, {"driver_id"}, False),
    ("ambiguous", "How many points did Verstappen score in 2021?", DP, {"year": 2021}, {"driver_id"}, False),
    ("ambiguous", "How many races did Hill win?", DP, {}, {"driver_id"}, False),
    ("ambiguous", "How many wins did Rosberg get?", DP, {}, {"driver_id"}, False),
    ("ambiguous", "What did Lotus achieve in 1978?", CP, {"year": 1978}, {"constructor_id"}, False),
    ("ambiguous", "How many races did Lewis win?", DP, {}, {"driver_id"}, False),
    ("ambiguous", "Michael Schumacher wins", DP, {"driver_id": D("Michael Schumacher")}, set(), False),
    ("ambiguous", "Ralf Schumacher vs Michael Schumacher", H2H, {"driver_id": D("Ralf Schumacher"), "driver_id_2": D("Michael Schumacher")}, set(), False),

    # ---------------------------------------------------------------- 3. words that are a team AND a surname
    ("collision", "How many wins did McLaren get in 2024?", CP, {"constructor_id": T("McLaren"), "year": 2024}, set(), False),
    ("collision", "How many races did Bruce McLaren win?", DP, {"driver_id": D("Bruce McLaren")}, set(), False),
    ("collision", "How many wins did Prost get?", DP, {"driver_id": D("Alain Prost")}, set(), False),
    ("collision", "How reliable was Williams in 2020?", CP, {"constructor_id": T("Williams")}, set(), False),
    ("collision", "How many points did Brabham score in 1983?", CP, {"constructor_id": T("Brabham"), "year": 1983}, set(), False),

    # ---------------------------------------------------------------- 4. ordinary words that are surnames/teams
    ("common-word", "Which driver had the best speed at Spa?", RE, {"circuit_id": C("Circuit de Spa-Francorchamps")}, set(), False),  # no template answers top speed: ask
    ("common-word", "How did the hybrid era go for Williams?", CP, {"constructor_id": T("Williams")}, set(), False),
    ("common-word", "Who set the pace in qualifying at Monza in 2019?", QG, {"circuit_id": C("Autodromo Nazionale di Monza"), "year": 2019}, set(), False),
    ("common-word", "How many points did Stirling Moss score?", DP, {"driver_id": D("Stirling Moss")}, set(), False),

    # ---------------------------------------------------------------- 5. circuits and races
    ("places", "Where is the Red Bull Ring?", RF, {"circuit_id": C("Red Bull Ring")}, set(), False),
    ("places", "How many points did Red Bull score at the Red Bull Ring in 2022?", CP, {"constructor_id": T("Red Bull"), "circuit_id": C("Red Bull Ring"), "year": 2022}, set(), False),
    ("places", "Who won the Monaco GP in 2021?", RF, {"race_name": "Monaco Grand Prix", "year": 2021}, set(), False),
    ("places", "Who won at Monza in 2021?", RF, {"circuit_id": C("Autodromo Nazionale di Monza"), "race_name": "Italian Grand Prix", "year": 2021}, set(), False),
    ("places", "Who won at Silverstone in 2020?", RF, {"circuit_id": C("Silverstone Circuit"), "year": 2020}, set(), False),
    ("places", "Who won in Barcelona in 2019?", RF, {"circuit_id": C("Circuit de Barcelona-Catalunya"), "race_name": "Spanish Grand Prix"}, set(), False),
    ("places", "Who won the 2020 70th Anniversary Grand Prix?", RF, {"race_name": "70th Anniversary Grand Prix", "year": 2020}, set(), False),
    ("places", "Who won the Sao Paulo Grand Prix in 2023?", RF, {"race_name": "São Paulo Grand Prix", "year": 2023}, set(), False),
    ("places", "Which country is Interlagos in?", RF, {"circuit_id": C("Autódromo José Carlos Pace")}, set(), False),
    ("places", "How many Grands Prix were held in Hungary?", RF, {"circuit_id": C("Hungaroring")}, set(), False),

    # ---------------------------------------------------------------- 6. year formats
    ("years", "How many points did Ferrari score from 2010 to 2015?", CP, {"year_from": 2010, "year_to": 2015}, set(), False),
    ("years", "Ferrari points 2010-2015", CP, {"year_from": 2010, "year_to": 2015}, set(), False),
    ("years", "Ferrari points 2010–2015", CP, {"year_from": 2010, "year_to": 2015}, set(), False),
    ("years", "How many wins did Lewis Hamilton have before 2014?", DP, {"year_to": 2013}, set(), False),
    ("years", "How many wins did Lewis Hamilton have since 2014?", DP, {"year_from": 2014}, set(), False),
    ("years", "How many wins did Lewis Hamilton have after 2014?", DP, {"year_from": 2015}, set(), False),
    ("years", "How many wins did Alain Prost have in the 1980s?", DP, {"year_from": 1980, "year_to": 1989}, set(), False),
    ("years", "How many wins did Lewis Hamilton have in 2014 and 2015?", DP, {"year_from": 2014, "year_to": 2015}, set(), False),

    # ---------------------------------------------------------------- 7. follow-ups (keep the cached intent)
    ("follow-up", "And in 2020?", FU, {"year": 2020}, set(), False),
    ("follow-up", "What about Norris?", FU, {"driver_id": D("Lando Norris")}, set(), False),
    ("follow-up", "2021?", FU, {"year": 2021}, set(), False),
    ("follow-up", "How about at Monza?", FU, {"circuit_id": C("Autodromo Nazionale di Monza")}, set(), False),
    ("follow-up", "And Ferrari?", FU, {"constructor_id": T("Ferrari")}, set(), False),
    ("follow-up", "Same for 2019", FU, {"year": 2019}, set(), False),
    ("follow-up", "What about Schumacher?", FU, {}, {"driver_id"}, False),
    ("follow-up", "How many points did he score in 2019?", DP, {"year": 2019}, set(), False),
    ("follow-up", "And his podiums?", DP, {}, set(), False),

    # ---------------------------------------------------------------- 8. out of scope
    ("out-of-scope", "What's the weather in Cairo tomorrow?", OOS, {}, set(), False),
    ("out-of-scope", "Recommend a good movie", OOS, {}, set(), False),
    ("out-of-scope", "What is the capital of France?", OOS, {}, set(), False),
    ("out-of-scope", "How much does Lewis Hamilton earn?", OOS, {}, set(), False),
    ("out-of-scope", "Who won the 2023 Sao Paulo sprint?", OOS, {}, set(), False),
    ("out-of-scope", "What was Verstappen's lap time on lap 20 at Zandvoort?", OOS, {}, set(), False),
    ("out-of-scope", "Which tyre compound did Norris use at Monza?", OOS, {}, set(), False),
    ("out-of-scope", "Who will win the 2026 championship?", OOS, {}, set(), False),
    ("out-of-scope", "How much horsepower does the Ferrari engine have?", OOS, {}, set(), False),
    ("out-of-scope", "Tell me a joke", OOS, {}, set(), False),

    # ---------------------------------------------------------------- 9. podium prediction (+ grid feature)
    ("prediction", "Predict Norris at the 2024 Miami Grand Prix", POD, {"driver_id": D("Lando Norris"), "race_name": "Miami Grand Prix", "year": 2024}, set(), False),
    ("prediction", "Will Leclerc get a podium at Monaco 2024 from pole?", POD, {"driver_id": D("Charles Leclerc")}, set(), False),
    ("prediction", "Can Oscar Piastri finish in the top 3 at Monza 2024 starting P5?", POD, {"driver_id": D("Oscar Piastri")}, set(), False),
    ("prediction", "What are the odds of George Russell reaching the podium in Las Vegas 2024?", POD, {"driver_id": D("George Russell")}, set(), False),
    ("prediction", "Is Lewis Hamilton going to make the podium at Silverstone 2024?", POD, {"driver_id": D("Lewis Hamilton")}, set(), False),
    ("prediction", "Did Lando Norris get a podium at the 2024 Miami Grand Prix?", DP, {"driver_id": D("Lando Norris")}, set(), False),

    # ---------------------------------------------------------------- 10. odd input
    ("odd-input", "how many podiums did leclerc get in 2022", DP, {"driver_id": D("Charles Leclerc"), "year": 2022}, set(), False),
    ("odd-input", "HOW MANY PODIUMS DID LECLERC GET IN 2022?", DP, {"driver_id": D("Charles Leclerc"), "year": 2022}, set(), False),
    ("odd-input", "   How many podiums did Leclerc get in 2022???   ", DP, {"driver_id": D("Charles Leclerc"), "year": 2022}, set(), False),
    ("odd-input", "How many podiums did Leclerc get in 2022? 🏎️", DP, {"driver_id": D("Charles Leclerc"), "year": 2022}, set(), False),
    ("odd-input", "", RE, {}, set(), False),
    ("odd-input", "hmm", RE, {}, set(), False),
    ("odd-input", "How many podiums did Leclerk get in 2022?", DP, {"year": 2022}, set(), True),   # typo: driver not found
    ("odd-input", "How many wins did Max get in 2023?", DP, {"year": 2023}, set(), True),           # forename only

    # ---------------------------------------------------------------- 11. missing information (pipeline asks)
    ("missing", "How many wins did he have?", DP, {}, set(), False),
    ("missing", "Who won the Grand Prix?", RF, {}, set(), False),
    ("missing", "How reliable was the team?", CP, {}, set(), False),
]


def run_cases():
    fails, known = [], []
    for group, msg, want, slots, amb, is_known in CASES:
        r = classify(msg)
        got = r.label if r.status == "ok" else (r.status if r.status != "out_of_scope" else OOS)
        e = extract(msg, r.label)
        problems = []
        if got != want:
            problems.append(f"intent/status {got!r} (expected {want!r})")
        if want == OOS:                    # refused before extraction is used: only the label matters
            if problems:
                (known if is_known else fails).append((group, msg, problems))
            continue
        for k, v in slots.items():
            if e.slots.get(k) != v:
                problems.append(f"{k}={e.slots.get(k)!r} (expected {v!r})")
        if amb and not amb <= set(e.ambiguous):
            problems.append(f"ambiguous {sorted(e.ambiguous)} (expected {sorted(amb)})")
        if not amb and e.ambiguous and not is_known:
            problems.append(f"unexpected ambiguity {sorted(e.ambiguous)}")
        if problems:
            (known if is_known else fails).append((group, msg, problems))
    return fails, known


def run_features():
    expected = [("Will Leclerc get a podium at Monaco 2024 from pole?", 1),
                ("Can Oscar Piastri finish in the top 3 at Monza 2024 starting P5?", 5),
                ("Predict Verstappen from grid 10 at the 2023 Belgian Grand Prix", 10),
                ("Predict Norris at the 2024 Miami Grand Prix", None),
                ("How many races did Norris start in 2024?", None)]
    bad = []
    for msg, grid in expected:
        g = extract(msg, "podium_prediction").features.get("grid")
        if g != grid:
            bad.append((msg, g, grid))
    return bad


def main():
    fails, known = run_cases()
    bad_feats = run_features()
    groups = {}
    for g, *_ in CASES:
        groups[g] = groups.get(g, 0) + 1
    print(f"{len(CASES)} message cases in {len(groups)} groups: " + ", ".join(f"{g} {n}" for g, n in groups.items()))
    for g, msg, p in fails:
        print(f"FAIL [{g}] {msg!r}: " + "; ".join(p))
    for g, msg, p in known:
        print(f"KNOWN LIMITATION [{g}] {msg!r}: " + "; ".join(p))
    for msg, got, want in bad_feats:
        print(f"FAIL [grid feature] {msg!r}: grid={got!r} (expected {want!r})")
    n_ok = len(CASES) - len(fails) - len(known)
    print(f"\n{n_ok} passed, {len(fails)} failed, {len(known)} known limitations; "
          f"grid features {5 - len(bad_feats)}/5")
    return 1 if (fails or bad_feats) else 0


if __name__ == "__main__":
    raise SystemExit(main())

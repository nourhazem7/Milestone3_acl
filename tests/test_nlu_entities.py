"""
tests/test_nlu_entities.py - checks for entity extraction (Member 1).

Run from the repository root:   python -m tests.test_nlu_entities
Every expected ID was looked up in kg/*.csv. No database needed.
"""
from nlu.entities import extract

# (message, intent, expected slots (subset), expected ambiguous slots, expected features)
CASES = [
    # drivers: full name, surname, accents, possessive
    ("How many podiums did Leclerc get in 2022?", "driver_performance", {"driver_id": 844, "year": 2022}, set(), {}),
    ("What were Pérez's points in 2021?", "driver_performance", {"driver_id": 815, "year": 2021}, set(), {}),
    ("How many wins did Michael Schumacher have at Monza before 2020?", "driver_performance",
     {"driver_id": 30, "circuit_id": 14, "year_to": 2019}, set(), {}),
    # ambiguous names are never guessed
    ("How many wins did Schumacher have?", "driver_performance", {}, {"driver_id"}, {}),
    ("Hamilton vs Bottas, who was ahead more often?", "head_to_head", {"driver_id_2": 822}, {"driver_id"}, {}),
    ("How many races did Lewis win?", "driver_performance", {}, {"driver_id"}, {}),
    ("What did Lotus achieve in 1978?", "constructor_performance", {"year": 1978}, {"constructor_id"}, {}),
    # two drivers, ranges
    ("Lewis Hamilton or Nico Rosberg between 2014 and 2016", "head_to_head",
     {"driver_id": 1, "driver_id_2": 3, "year_from": 2014, "year_to": 2016}, set(), {}),
    # teams: aliases, decade
    ("How reliable was redbull from 2014 to 2021?", "constructor_performance",
     {"constructor_id": 9, "year_from": 2014, "year_to": 2021}, set(), {}),
    ("Mercedes AMG points in the 2010s", "constructor_performance",
     {"constructor_id": 131, "year_from": 2010, "year_to": 2019}, set(), {}),
    # team-or-surname words
    ("How many wins did McLaren get in 2024?", "driver_performance", {"constructor_id": 1, "year": 2024}, set(), {}),
    ("How many wins did Prost get?", "driver_performance", {"driver_id": 117}, set(), {}),
    # ordinary words that are also surnames/teams are not names
    ("Which driver had the best speed at Spa?", "driver_records", {"circuit_id": 13}, set(), {}),
    ("How did the hybrid era go for Williams?", "constructor_performance", {"constructor_id": 3}, set(), {}),
    # circuits and races
    ("Where is the Red Bull Ring?", "race_circuit_facts", {"circuit_id": 70}, set(), {}),
    ("Who won the 2019 German GP?", "race_circuit_facts", {"race_name": "German Grand Prix", "year": 2019}, set(), {}),
    ("Who won at Monza in 2021?", "race_circuit_facts",
     {"circuit_id": 14, "year": 2021, "race_name": "Italian Grand Prix"}, set(), {}),
    ("Who won in Barcelona in 2019?", "race_circuit_facts", {"circuit_id": 4, "race_name": "Spanish Grand Prix"}, set(), {}),
    ("fastest pit stop at the Bahrain GP 2023", "pit_stops", {"race_name": "Bahrain Grand Prix", "year": 2023}, set(), {}),
    # follow-ups: only what the message names
    ("And in 2020?", None, {"year": 2020}, set(), {}),
    ("What about Norris?", None, {"driver_id": 846}, set(), {}),
    # prediction features
    ("Predict Norris at the 2024 Miami Grand Prix starting from P5", "podium_prediction",
     {"driver_id": 846, "race_name": "Miami Grand Prix", "year": 2024}, set(), {"grid": 5}),
    ("Will Leclerc get a podium at Monaco 2024 from pole?", "podium_prediction",
     {"driver_id": 844, "race_name": "Monaco Grand Prix", "year": 2024}, set(), {"grid": 1}),
]


def main():
    failures = 0
    for message, intent, slots, amb, feats in CASES:
        ext = extract(message, intent)
        problems = []
        for k, v in slots.items():
            if ext.slots.get(k) != v:
                problems.append(f"{k}: expected {v!r}, got {ext.slots.get(k)!r}")
        if set(ext.ambiguous) != amb:
            problems.append(f"ambiguous: expected {sorted(amb)}, got {sorted(ext.ambiguous)}")
        if ext.features != feats:
            problems.append(f"features: expected {feats}, got {ext.features}")
        if problems:
            failures += 1
            print("FAIL", message, "->", "; ".join(problems))
    print(f"{len(CASES) - failures} of {len(CASES)} entity tests passed")
    return failures


if __name__ == "__main__":
    raise SystemExit(main())

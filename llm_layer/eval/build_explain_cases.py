"""
llm_layer/eval/build_explain_cases.py - prediction payloads for the explanation test.

Each case is exactly what the app sends to generate_explanation(): the output of
prediction.predictor.predict + explain (live SHAP on the saved Milestone 1 model) packed by
integration.pipeline.prediction_payload, with the two pre-race graph facts the app adds
(driver_circuit_stats and constructor_reliability, both limited to races BEFORE the scored
race). The graph facts are computed with the same pandas versions of the templates as
build_test_cases.py, so no database is needed.

Run from the repository root:   python -m llm_layer.eval.build_explain_cases
"""
import json
import os
import warnings

warnings.filterwarnings("ignore")

from integration.pipeline import prediction_payload            # noqa: E402
from llm_layer.eval import build_test_cases as T               # noqa: E402  (pandas templates)
from prediction import predictor                                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# (driver, race name, year): a mix of predicted podium / no podium, right and wrong
CASES = [
    ("Lando Norris", "Miami Grand Prix", 2024),
    ("Max Verstappen", "Monaco Grand Prix", 2024),
    ("Lewis Hamilton", "British Grand Prix", 2024),
    ("Oscar Piastri", "Azerbaijan Grand Prix", 2024),
    ("Fernando Alonso", "Saudi Arabian Grand Prix", 2023),
    ("Alexander Albon", "Italian Grand Prix", 2023),
]

out = []
for driver, race, year in CASES:
    d = T.did(driver)
    rr = T.races[(T.races.name == race) & (T.races.year == year)].iloc[0]
    pf = predictor.prefill(d, int(rr.raceId))
    res = predictor.predict(pf["values"])
    ex = predictor.explain(res["features"], make_plots=False)
    team = int(T.R[(T.R.raceId == rr.raceId) & (T.R.driverId == d)].constructorId.iloc[0])
    before = rr.date.date().isoformat()
    # same two facts as predictor.graph_facts, bounded by before_date (strictly earlier races)
    prior = T.R[T.R.date < rr.date]
    T_R = T.R
    T.R = prior
    facts = [{"template": "driver_circuit_stats",
              "params": {"driver_id": d, "circuit_id": int(rr.circuitId), "before_date": before},
              "rows": T.driver_circuit_stats(d, int(rr.circuitId))},
             {"template": "constructor_reliability",
              "params": {"constructor_id": team, "year_from": year - 2, "year_to": year, "before_date": before},
              "rows": T.constructor_reliability(team, year - 2, year)}]
    T.R = T_R
    facts = [f for f in facts if f["rows"]]
    race_info = {"name": race, "year": year, "date": before, "circuit": T.cname(int(rr.circuitId))}
    payload = prediction_payload(res, ex, facts, race_info)
    actual = T.R[(T.R.raceId == rr.raceId) & (T.R.driverId == d)].positionOrder.iloc[0]
    out.append({"id": f"E{len(out) + 1}", "driver": driver, "race": race, "year": year,
                "actual_finish": int(actual), "payload": payload})
    print(f"{driver:18s} {race} {year}: p={payload['probability']:.3f} predicted="
          f"{'podium' if payload['predicted_podium'] else 'no podium'} actual={actual} | "
          f"up={[c['feature'] for c in payload['top_up']]} down={[c['feature'] for c in payload['top_down']]}")

with open(os.path.join(HERE, "explain_cases.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, ensure_ascii=False, default=T.py)
print(f"Saved {len(out)} explanation cases")

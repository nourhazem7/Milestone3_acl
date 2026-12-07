"""
prediction/predictor.py - Milestone 3, Section 4: podium prediction + live local explanation.

* Loads the SAVED Milestone 1 bundle (model, preprocessor, threshold, LIME background,
  global SHAP). Nothing is ever fitted here.
* Needs scikit-learn==1.6.1 (the version the bundle was saved with; see requirements.txt).
* The 11 pre-race features come from data/modelling_table.csv, which the Milestone 1
  notebook computed with shift(1) / pre-race standings (no post-race information).
  Races that are not in that table can only be scored through manual input.
"""

import math
import os
from functools import lru_cache

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.environ.get("PODIUM_MODEL", os.path.join(ROOT, "models", "podium_model.joblib"))
TABLE_PATH = os.environ.get("MODELLING_TABLE", os.path.join(ROOT, "data", "modelling_table.csv"))


class ClipToTrainRange(BaseEstimator, TransformerMixin):
    """Same class as notebook cell 6.2. The saved preprocessor was pickled as
    __main__.ClipToTrainRange, so it must exist (and be registered) before joblib.load."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(
            getattr(X, "columns", [f"x{i}" for i in range(np.shape(X)[1])]), dtype=object)
        X = np.asarray(X, dtype=float)
        self.min_, self.max_ = np.nanmin(X, axis=0), np.nanmax(X, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.min_, self.max_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None
                          else self.feature_names_in_, dtype=object)


class ValidationError(ValueError):
    def __init__(self, errors):
        super().__init__("; ".join(errors))
        self.errors = errors


# ------------------------------------------------------------------ loading
@lru_cache(maxsize=1)
def bundle():
    import __main__
    setattr(__main__, "ClipToTrainRange", ClipToTrainRange)   # needed to unpickle
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def table():
    return pd.read_csv(TABLE_PATH, parse_dates=["date"])


# ------------------------------------------------------------------ input design
# Valid ranges are the observed min/max over the modelling table (1990-2024), so a
# value the model has never seen anything like is refused instead of silently clipped.
FORM_FIELDS = {   # order = order on the form
    "grid": dict(label="Starting grid position", kind="int", unit="place",
                 help="Where the car lines up after penalties. 1 = pole. A pit-lane start counts as one place behind the last grid slot."),
    "pre_race_driver_pos": dict(label="Driver's championship position before the race", kind="int", unit="place",
                                help="Rank in the drivers' standings after the previous round."),
    "pre_race_driver_wins": dict(label="Driver's wins so far this season", kind="int", unit="wins",
                                 help="Grand Prix wins in earlier rounds of this season only."),
    "pre_race_constructor_pos": dict(label="Team's championship position before the race", kind="int", unit="place",
                                     help="Rank in the constructors' standings after the previous round."),
    "pre_race_constructor_wins": dict(label="Team's wins so far this season", kind="int", unit="wins",
                                      help="Wins by either car in earlier rounds of this season."),
    "driver_podiums_last5": dict(label="Driver's podiums in the last 5 races", kind="int", unit="podiums",
                                 help="Out of the driver's previous 5 races (fewer if the driver has raced fewer)."),
    "driver_avg_finish_last5": dict(label="Driver's average finishing position, last 5 races", kind="float", unit="place",
                                    help="Average of the driver's previous 5 finishing positions. May be left empty only for a debut (0 earlier races)."),
    "constructor_podiums_last5": dict(label="Team's podiums in its last 5 races", kind="int", unit="podiums",
                                      help="Podiums by both cars over the team's previous 5 races (max 10)."),
    "driver_prev_races": dict(label="Driver's earlier Grand Prix starts", kind="int", unit="races",
                              help="Career races before this one (0 for a debut)."),
}
FLAG_FIELDS = {
    "driver_no_prior_standing": dict(label="Driver has no championship standing yet",
                                     help="Tick for the driver's first race of the season. Position and wins are then filled automatically."),
    "constructor_no_prior_standing": dict(label="Team has no championship standing yet",
                                          help="Tick for the team's first race of the season. Position and wins are then filled automatically."),
}


def feature_specs():
    """FORM_FIELDS with min/max taken from the data, for building the form."""
    t = table()
    out = {}
    for f, spec in FORM_FIELDS.items():
        out[f] = {**spec, "min": float(t[f].min()), "max": float(t[f].max()),
                  "default": float(bundle()["train_medians"][f])}
    return out


def _blank(v):
    return v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, float) and math.isnan(v))


def validate(values):
    """Returns (clean_values, errors). Missing or out-of-range -> errors, no prediction."""
    b = bundle()
    specs = feature_specs()
    errors, clean = [], {}

    for flag in FLAG_FIELDS:
        raw = values.get(flag, 0)
        clean[flag] = 1.0 if (not _blank(raw) and float(raw) == 1) else 0.0
    fills = b["no_standing_fill"]
    auto = {}                                   # standings fields set by a "no standing" flag
    for flag, cols in b["flag_for"].items():
        if clean[flag] == 1:
            for c in cols:
                auto[c] = float(fills[flag][c])

    for f, spec in specs.items():
        label = spec["label"]
        if f in auto:
            clean[f] = auto[f]
            continue
        v = values.get(f)
        if _blank(v):
            if f == "driver_avg_finish_last5" and not _blank(values.get("driver_prev_races")) \
                    and float(values["driver_prev_races"]) == 0:
                clean[f] = float("nan")         # debut: imputed with the training median, as in training
                continue
            errors.append(f"{label}: a value is required.")
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            errors.append(f"{label}: '{v}' is not a number.")
            continue
        if spec["kind"] == "int" and not x.is_integer():
            errors.append(f"{label}: must be a whole number (got {v}).")
            continue
        if not (spec["min"] <= x <= spec["max"]):
            errors.append(f"{label}: {v} is outside the valid range {spec['min']:g} to {spec['max']:g}.")
            continue
        clean[f] = x

    pr, pod = clean.get("driver_prev_races"), clean.get("driver_podiums_last5")
    if pr is not None and pod is not None and pod > min(5, pr):
        errors.append(f"Driver's podiums in the last 5 races ({pod:g}) cannot exceed "
                      f"min(5, earlier starts) = {min(5, pr):g}.")
    return clean, errors


# ------------------------------------------------------------------ prediction
def _row(clean):
    b = bundle()
    return pd.DataFrame([{f: clean.get(f, np.nan) for f in b["features"]}], dtype=float)


def _processed(row):
    b = bundle()
    return b["preprocessor"].transform(row)[b["best_cols"]]


def predict(values):
    """Validates, then scores ONE row. Raises ValidationError (no probability) if invalid."""
    clean, errors = validate(values)
    if errors:
        raise ValidationError(errors)
    b = bundle()
    prob = float(b["model"].predict_proba(_processed(_row(clean)))[:, 1][0])
    return {"features": clean, "podium_probability": prob,
            "predicted_podium": bool(prob >= b["threshold"]),
            "threshold": float(b["threshold"])}


# ------------------------------------------------------------------ explanation
@lru_cache(maxsize=1)
def _shap_explainer():
    import shap
    return shap.TreeExplainer(bundle()["model"])          # same setup as notebook 9.2


@lru_cache(maxsize=1)
def _lime_explainer():
    import lime.lime_tabular
    b = bundle()
    return lime.lime_tabular.LimeTabularExplainer(        # same setup as notebook 9.4
        training_data=b["lime_background"], feature_names=b["features"],
        class_names=["no podium", "podium"], mode="classification",
        discretize_continuous=True, random_state=42)


def explain(clean, make_plots=True, lime_features=6):
    """Live local explanation for the row `clean` (output of validate/predict['features'])."""
    import shap
    b = bundle()
    row = _row(clean)
    X = _processed(row)

    sv = _shap_explainer()(X)
    if sv.values.ndim == 3:
        sv = sv[..., 1]
    raw_filled = row[b["best_cols"]].fillna(b["train_medians"])
    sv.data = raw_filled.to_numpy(dtype=float)             # show grid = 3, not the scaled value
    sv.feature_names = list(b["best_cols"])
    contrib = [{"feature": f, "value": float(v), "shap": float(s),
                "direction": "up" if s > 0 else "down"}
               for f, v, s in zip(b["best_cols"], sv.data[0], sv.values[0])]
    contrib.sort(key=lambda c: -abs(c["shap"]))
    base = float(np.ravel(sv.base_values)[0])
    sigmoid = lambda z: 1 / (1 + math.exp(-z))

    def predict_raw(arr):
        return b["model"].predict_proba(
            b["preprocessor"].transform(pd.DataFrame(arr, columns=b["features"]))[b["best_cols"]])

    raw_row = row.iloc[0].fillna(b["train_medians"]).to_numpy(dtype=float)
    exp = _lime_explainer().explain_instance(raw_row, predict_raw,
                                             num_features=lime_features, labels=(1,))
    lime_items = [{"rule": r, "weight": float(w)} for r, w in exp.as_list(label=1)]

    out = {
        "units": "log-odds of a podium",
        "base_probability": sigmoid(base),                 # the model's average prediction
        "shap": contrib,
        "top_up": [c for c in contrib if c["shap"] > 0][:3],
        "top_down": [c for c in contrib if c["shap"] < 0][:3],
        "lime": lime_items,
        "global_importance": [(k, float(v)) for k, v in b["global_shap"].items()],
        "shap_figure": None, "lime_figure": None,
    }
    if make_plots:
        plt.close("all")
        shap.plots.waterfall(sv[0], max_display=len(b["best_cols"]), show=False)
        out["shap_figure"] = plt.gcf()
        fig = exp.as_pyplot_figure(label=1)
        fig.set_size_inches(8, 3.6)
        out["lime_figure"] = fig
    return out


# ------------------------------------------------------------------ chat pre-fill
def lookup(driver_id, race_id):
    """The 11 features (and the actual podium flag) for a (race, driver) in the table, or None."""
    t = table()
    hit = t[(t["driverId"] == driver_id) & (t["raceId"] == race_id)]
    if hit.empty:
        return None
    r = hit.iloc[0]
    feats = {f: (None if pd.isna(r[f]) else float(r[f])) for f in bundle()["features"]}
    return {"features": feats, "actual_podium": bool(r["podium"]), "date": r["date"].date().isoformat(),
            "year": int(r["year"]), "constructor_id": int(r["constructorId"])}


def prefill(driver_id=None, race_id=None, supplied=None):
    """Values for the prediction form + where each came from:
    'user' (said in chat), 'lookup' (table row of that race), 'default' (training median -> gray)."""
    b = bundle()
    supplied = {k: v for k, v in (supplied or {}).items() if k in b["features"] and v is not None}
    base = lookup(driver_id, race_id) if (driver_id is not None and race_id is not None) else None
    values, source = {}, {}
    for f in b["features"]:
        if f in supplied:
            values[f], source[f] = supplied[f], "user"
        elif base and base["features"][f] is not None:
            values[f], source[f] = base["features"][f], "lookup"
        else:
            values[f], source[f] = float(b["train_medians"][f]), "default"
    return {"values": values, "source": source, "row_found": base is not None,
            "actual_podium": base["actual_podium"] if base else None,
            "race_date": base["date"] if base else None}


# ------------------------------------------------------------------ graph side (needs Neo4j)
ACTUAL_FINISH = """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {raceId: $race_id})
RETURN ra.name AS race, ra.year AS year, r.positionOrder AS finish, r.grid AS grid
LIMIT 1"""

RACE_CONTEXT = """
MATCH (ra:Race {raceId: $race_id})-[:AT_CIRCUIT]->(c:Circuit)
RETURN ra.name AS race, ra.year AS year, ra.date AS date, c.circuitId AS circuit_id,
       c.circuit_name AS circuit
LIMIT 1"""


def actual_finish(session, driver_id, race_id):
    rec = session.run(ACTUAL_FINISH, {"driver_id": driver_id, "race_id": race_id}).single()
    return dict(rec) if rec else None


def graph_facts(session, driver_id, constructor_id, race_id):
    """Pre-race facts for the explanation prompt. EVERY query is bounded by
    before_date = the scored race's date, so nothing from that race or later is used."""
    from retrieval.templates import run_template
    ctx = session.run(RACE_CONTEXT, {"race_id": race_id}).single()
    if ctx is None:
        return {"race": None, "facts": []}
    before = ctx["date"].iso_format()
    facts = [
        run_template(session, "driver_circuit_stats",
                     {"driver_id": driver_id, "circuit_id": ctx["circuit_id"], "before_date": before}),
        run_template(session, "constructor_reliability",
                     {"constructor_id": constructor_id, "year_from": ctx["year"] - 2,
                      "year_to": ctx["year"], "before_date": before}),
    ]
    return {"race": {"name": ctx["race"], "year": ctx["year"], "date": before,
                     "circuit": ctx["circuit"]},
            "facts": [f for f in facts if f["rows"]]}


# ------------------------------------------------------------------ self-test
if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    b = bundle()
    print("model:", b["model_name"], "| threshold:", round(b["threshold"], 3),
          "| saved with sklearn", b["versions"]["sklearn"])

    # 1. Reproduce the notebook demo: Bottas 2020 Sakhir GP, pole, 92.8 %
    t = table()
    test = t[t["split"] == "test"]
    probs = [predict(prefill(r.driverId, r.raceId)["values"])["podium_probability"]
             for r in test[test.year == 2020].itertuples()]
    best = test[test.year == 2020].iloc[int(np.argmax(probs))]
    print("highest 2020 prediction: driver", int(best.driverId), "race", int(best.raceId),
          "->", round(max(probs), 3), "(notebook 10.2 reports 0.928)")

    # 2. Validation refuses bad input and returns no probability
    bad = prefill(None, None)["values"]
    bad["grid"] = 40
    bad["driver_prev_races"] = None
    try:
        predict(bad)
    except ValidationError as e:
        print("refused:", e.errors)

    # 3. Live explanation on the best row
    pf = prefill(int(best.driverId), int(best.raceId))
    res = predict(pf["values"])
    ex = explain(res["features"], make_plots=True)
    print("prediction:", round(res["podium_probability"], 3), "podium" if res["predicted_podium"] else "no podium",
          "| actual podium:", pf["actual_podium"], "| base:", round(ex["base_probability"], 3))
    print("top up  :", [(c["feature"], round(c["shap"], 2)) for c in ex["top_up"]])
    print("top down:", [(c["feature"], round(c["shap"], 2)) for c in ex["top_down"]])
    print("lime    :", ex["lime"][:3])
    print("figures :", type(ex["shap_figure"]).__name__, type(ex["lime_figure"]).__name__)

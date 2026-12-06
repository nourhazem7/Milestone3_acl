"""
check_bundle.py - checks that the saved Milestone 1 model loads and works.

Run from the repository root:   python src/prediction/check_bundle.py
Loads models/podium_model.joblib and data/modelling_table.csv.
"""
import os
import sys
import warnings

import __main__
import joblib
import pandas as pd
import sklearn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.prediction.m1_components import ClipToTrainRange  # noqa: E402

# The preprocessor was saved from the notebook, where this class lived in __main__.
__main__.ClipToTrainRange = ClipToTrainRange

print("Python", sys.version.split()[0], "| scikit-learn", sklearn.__version__)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    bundle = joblib.load(os.path.join(ROOT, "models", "podium_model.joblib"))
for w in caught:
    print("WARNING while loading:", str(w.message)[:150])

print("\nKeys in the file:", list(bundle))
expected = ["model", "model_name", "preprocessor", "threshold", "features", "best_cols",
            "flag_for", "no_standing_fill", "train_medians", "train_ranges",
            "lime_background", "global_shap", "permutation_importance",
            "model_years", "versions"]
missing = [k for k in expected if k not in bundle]
print("Missing keys:", missing if missing else "none (this is the NEW file)")

print("\nModel     :", bundle.get("model_name", type(bundle["model"]).__name__))
print("Threshold :", round(float(bundle["threshold"]), 3), "(expected 0.398)")
print("Versions  :", bundle.get("versions", "not saved (old file)"))
if "global_shap" in bundle:
    print("\nGlobal SHAP (mean |SHAP|, validation 2015-2019):")
    print(bundle["global_shap"].round(4).to_string())

# Re-score a known row: Valtteri Bottas, 2020 Sakhir GP (raceId 1046). The notebook reports 92.8%.
table = pd.read_csv(os.path.join(ROOT, "data", "modelling_table.csv"))
row = table[(table.raceId == 1046) & (table.driverId == 822)]
X = bundle["preprocessor"].transform(row[bundle["features"]])[bundle["best_cols"]]
prob = float(bundle["model"].predict_proba(X)[:, 1][0])
print("\nBottas, 2020 Sakhir GP: podium probability {:.1%} (notebook says 92.8%) -> {}".format(
    prob, "OK" if abs(prob - 0.928) < 0.001 else "DIFFERENT, tell Claude"))

try:
    import shap
    explainer = shap.TreeExplainer(bundle["model"])
    values = explainer(X)
    contrib = pd.Series(values.values[0], index=bundle["best_cols"]).sort_values()
    print("\nSHAP works (shap", shap.__version__ + "). Local contributions for that row (log-odds):")
    print(contrib.round(3).to_string())
except ImportError:
    print("\nshap is not installed: run  pip install shap  and run this again.")

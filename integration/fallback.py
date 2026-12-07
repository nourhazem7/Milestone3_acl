"""
integration/fallback.py - wording taken straight from the retrieved rows / model output.
Used when the key is missing or a call fails, so the user still sees the facts.
No causal language is produced here.
"""

FEATURE_LABELS = {
    "grid": "starting grid position",
    "pre_race_driver_pos": "driver's championship position",
    "pre_race_driver_wins": "driver's wins this season",
    "driver_no_prior_standing": "driver having no standing yet",
    "pre_race_constructor_pos": "team's championship position",
    "pre_race_constructor_wins": "team's wins this season",
    "constructor_no_prior_standing": "team having no standing yet",
    "driver_podiums_last5": "driver's podiums in the last 5 races",
    "driver_avg_finish_last5": "driver's average finish in the last 5 races",
    "constructor_podiums_last5": "team's podiums in its last 5 races",
    "driver_prev_races": "driver's number of earlier starts",
}


def _fmt(v):
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else str(round(v, 3))
    return str(v)


def describe_rows(rows, limit=5):
    if not rows:
        return "The knowledge graph has no data for that question."
    lines = ["; ".join("{}: {}".format(k.replace("_", " "), _fmt(v))
                        for k, v in row.items() if v is not None) for row in rows[:limit]]
    extra = " (+{} more rows)".format(len(rows) - limit) if len(rows) > limit else ""
    return "From the knowledge graph - " + " | ".join(lines) + extra


def _strength(s):
    a = abs(s)
    return "strongly" if a >= 1 else "moderately" if a >= 0.3 else "slightly"


def _items(items):
    return "; ".join("{} (value {}) {}, {:+.2f}".format(
        FEATURE_LABELS.get(c["feature"], c["feature"]), _fmt(c["value"]),
        _strength(c["shap"]), c["shap"]) for c in items)


def fallback_explanation(p):
    """Plain-language reading of a prediction payload (see pipeline.prediction_payload)."""
    out = ["The model puts this driver's chance of a podium at {:.0%}, so it predicts {} "
           "(its cut-off is {:.0%}; an average entry scores about {:.0%}).".format(
               p["probability"], "a podium" if p["predicted_podium"] else "no podium",
               p["threshold"], p["base_probability"])]
    out.append("Features that pushed the estimate up: " +
               (_items(p["top_up"]) if p["top_up"] else "none of note") + ".")
    out.append("Features that pushed it down: " +
               (_items(p["top_down"]) if p["top_down"] else "none of note") + ".")
    out.append("(Numbers are the model's log-odds contributions; larger means a bigger push.)")
    if p.get("global_importance"):
        out.append("Across all races the model leans most on: " + ", ".join(
            FEATURE_LABELS.get(k, k) for k, _ in p["global_importance"][:3]) + ".")
    for fact in p.get("graph_facts", []):
        out.append("Before this race, the knowledge graph shows - " + describe_rows(fact["rows"], 1)
                   .replace("From the knowledge graph - ", ""))
    out.append("These contributions show what the model relies on for this row; they do not "
               "show what makes a driver finish on the podium.")
    return "\n\n".join(out)

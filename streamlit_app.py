"""
streamlit_app.py - Milestone 3 interface (Section 5).   Run:  streamlit run streamlit_app.py

Chat view      history incl. clarifying questions - two models side by side - retrieval trace
               (intent, entities, subgraph or value, Cypher + parameters, raw rows) - entity cache
               in the sidebar - out-of-domain refusal with no trace.
Prediction view fields pre-filled from the chat (defaults in gray) or typed by hand - strict
               validation (no probability for a missing/out-of-range value) - probability, class,
               actual finish when known - SHAP/LIME plot beside the language-model explanation.
"""
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from integration.db import Database                                   # noqa: E402
from integration.evidence import to_dot                               # noqa: E402
from integration.pipeline import Assistant, prediction_payload        # noqa: E402
from integration.registry import load_components                      # noqa: E402

st.set_page_config(page_title="F1 Graph-RAG assistant", page_icon="🏎️", layout="wide")


# ------------------------------------------------------------------ resources
@st.cache_resource(show_spinner="Connecting to Neo4j ...")
def get_db():
    try:
        return Database(os.environ.get("M3_CONFIG", "config.txt")), None
    except Exception as exc:                                           # surfaced as a banner
        return None, "{}: {}".format(type(exc).__name__, exc)


@st.cache_resource(show_spinner="Loading language and entity components ...")
def get_components(_db):
    return load_components(_db)


db, db_error = get_db()
components = get_components(db)
if "assistant" not in st.session_state:
    st.session_state.assistant = Assistant(db, components)
assistant = st.session_state.assistant

# switching view from the chat (set before the radio is created)
if "goto" in st.session_state:
    st.session_state["view"] = st.session_state.pop("goto")


def fmt(v, kind="float"):
    if v is None or (isinstance(v, float) and v != v):
        return ""
    return str(int(round(v))) if kind == "int" else "{:.2f}".format(v)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🏎️ F1 Graph-RAG")
    view = st.radio("View", ["Chat", "Prediction"], key="view", horizontal=True)
    ids = components["model_ids"]
    st.markdown("**Compare two models**")
    model_a = st.selectbox("Model A", ids, index=0, key="model_a")
    model_b = st.selectbox("Model B", ids, index=min(1, len(ids) - 1), key="model_b")

    st.markdown("**Entity cache**")
    for k, v in assistant.state.display().items():
        st.markdown("{}: {}".format(k, "**{}**".format(v) if v else ":gray[none]"))
    st.caption("A follow-up reuses these and replaces only the slot it names.")
    if st.button("Reset conversation"):
        assistant.state.reset()
        for key in ("pred_prefill", "pred_result"):
            st.session_state.pop(key, None)
        st.rerun()

    for part, state in components["status"].items():
        if state == "stub":
            st.caption(":orange[{}: placeholder in use (teammate module not found)]".format(part))
    if db_error:
        st.error("Neo4j not connected: " + db_error)
    st.caption("Turn log: logs/turns.jsonl")


# ------------------------------------------------------------------ chat view
def render_trace(turn):
    with st.expander("Retrieval trace"):
        st.markdown("**Intent:** `{}` ({})  ·  **Template:** `{}`".format(
            turn.intent, "kept from the previous turn" if turn.intent_source == "cached" else "new",
            turn.template))
        used = {k: v for k, v in turn.params.items() if v is not None}
        st.markdown("**Entities / parameters used:** " + ", ".join(
            "`{}` = {}".format(k, v) for k, v in used.items()))
        if turn.scope:
            st.caption("Scope of these figures: " + turn.scope)
        sg = turn.subgraph
        if sg:
            st.markdown("**Subgraph behind the answer**")
            st.graphviz_chart(to_dot(sg))
            t1, t2, t3 = st.tabs(["Nodes", "Edges", "Relationship statements"])
            with t1:
                st.dataframe(pd.DataFrame([{"id": n["id"], "label": n["label"], "caption": n["caption"]}
                                           for n in sg["nodes"]]), hide_index=True)
            with t2:
                st.dataframe(pd.DataFrame(sg["edges"]), hide_index=True)
            with t3:
                st.markdown("Patterns: " + ", ".join("`{}`".format(p) for p in sg["patterns"]))
                st.code("\n".join(sg["statements"]), language="text")
        else:
            st.markdown("**Result** (a computed value, not a graph)")
            st.dataframe(pd.DataFrame(turn.rows), hide_index=True)
        st.markdown("**Cypher**")
        st.code(turn.cypher, language="cypher")
        st.markdown("**Parameters**")
        st.json(turn.params)
        st.markdown("**Raw results**")
        st.json(turn.rows)


def render_turn(turn):
    if turn.kind == "answer" and turn.answers:
        cols = st.columns(len(turn.answers))
        for col, res in zip(cols, turn.answers):
            with col:
                st.markdown("**{}**".format(res.model))
                if res.error:
                    st.warning("API connection error")
                st.write(res.text)
                if not res.error:
                    st.caption("{:.1f}s · {} in / {} out tokens".format(
                        res.latency_s, res.tokens_in, res.tokens_out))
        render_trace(turn)
    elif turn.kind == "no_data":
        st.write(turn.text)
        render_trace(turn)
    else:
        st.write(turn.text)                     # clarify / rephrase / refuse / prediction / error: no trace


def chat_view():
    st.header("Ask about Formula 1")
    st.caption("Answers come from the Neo4j knowledge graph; the language model only phrases what was retrieved.")
    for item in assistant.state.history:
        with st.chat_message(item["role"]):
            if item["role"] == "user":
                st.write(item["content"])
            else:
                render_turn(item["turn"])
    message = st.chat_input("e.g. How many podiums did Leclerc get in 2022?", disabled=db is None)
    if not message:
        return
    turn = assistant.handle(message)
    if turn.kind == "answer":
        with st.spinner("Asking both models ..."):
            assistant.answer_models(turn, [model_a, model_b])
    elif turn.kind == "prediction":
        set_prefill(turn.prefill)
        st.session_state["goto"] = "Prediction"
    st.rerun()


# ------------------------------------------------------------ prediction view
def set_prefill(pf):
    """Write the values into the form widgets' state (only ever called before they exist)."""
    from prediction import predictor
    st.session_state["pred_prefill"] = pf
    st.session_state.pop("pred_result", None)
    for f, spec in predictor.FORM_FIELDS.items():
        st.session_state["pf_" + f] = fmt(pf["values"].get(f), spec["kind"])
    for flag in predictor.FLAG_FIELDS:
        st.session_state["pf_" + flag] = bool(pf["values"].get(flag, 0))


def load_cb(race_id, driver_id, race_label, driver_label):
    from prediction import predictor
    pf = predictor.prefill(driver_id, race_id, {})
    base = predictor.lookup(driver_id, race_id)
    pf.update({"driver_id": driver_id, "driver_label": driver_label, "race_id": race_id,
               "race_label": race_label, "constructor_id": base["constructor_id"] if base else None})
    set_prefill(pf)


@st.cache_data(show_spinner=False)
def races_of(_db, year):
    with _db.session() as s:
        return [(r["id"], "R{} {}".format(r["rnd"], r["n"])) for r in s.run(
            "MATCH (ra:Race {year: $y}) RETURN ra.raceId AS id, ra.round AS rnd, ra.name AS n "
            "ORDER BY ra.round", {"y": year})]


@st.cache_data(show_spinner=False)
def drivers_of(_db, ids):
    with _db.session() as s:
        return {r["id"]: "{} {}".format(r["f"], r["s"]) for r in s.run(
            "MATCH (d:Driver) WHERE d.driverId IN $ids RETURN d.driverId AS id, "
            "d.forename AS f, d.surname AS s", {"ids": list(ids)})}


def loader(predictor):
    with st.expander("Load a real driver and race (optional, also gives the actual finish)"):
        if db is None:
            st.info("Needs the Neo4j connection to list races.")
            return
        t = predictor.table()
        year = st.selectbox("Season", sorted(t["year"].unique(), reverse=True), key="ld_year")
        races = races_of(db, int(year))
        if not races:
            st.info("No races found for that season.")
            return
        race = st.selectbox("Race", races, format_func=lambda r: r[1], key="ld_race")
        ids = tuple(int(i) for i in t[t["raceId"] == race[0]]["driverId"])
        names = drivers_of(db, ids)
        driver = st.selectbox("Driver", sorted(ids, key=lambda i: names.get(i, "")),
                              format_func=lambda i: names.get(i, str(i)), key="ld_driver")
        st.button("Load features", on_click=load_cb,
                  args=(race[0], driver, "{} {}".format(int(year), race[1][race[1].index(" ") + 1:]),
                        names.get(driver)))


def run_prediction(predictor, values, pf):
    clean, errors = predictor.validate(values)
    if errors:                                           # refused: no probability is computed
        st.session_state["pred_result"] = {"errors": errors}
        assistant.log_prediction({"refused": errors, "inputs": values})
        return
    res = predictor.predict(values)
    ex = predictor.explain(res["features"], make_plots=True)
    actual, facts = None, {"race": None, "facts": []}
    if pf and pf.get("driver_id") and pf.get("race_id") is not None and db is not None:
        with db.session() as sess:
            actual = predictor.actual_finish(sess, pf["driver_id"], pf["race_id"])
            if pf.get("constructor_id") is not None:
                facts = predictor.graph_facts(sess, pf["driver_id"], pf["constructor_id"], pf["race_id"])
    payload = prediction_payload(res, ex, facts["facts"], facts["race"])
    with st.spinner("Writing the explanation ..."):
        expl = assistant.explain_prediction(payload, model_a)
    st.session_state["pred_result"] = {"res": res, "ex": ex, "actual": actual, "payload": payload, "expl": expl}
    assistant.log_prediction({
        "inputs": res["features"], "probability": res["podium_probability"],
        "predicted_podium": res["predicted_podium"], "actual": actual, "prompt_payload": payload,
        "answer": expl.text, "model": expl.model, "error": expl.error, "latency_s": expl.latency_s,
        "tokens_in": expl.tokens_in, "tokens_out": expl.tokens_out})


def show_result(pf):
    r = st.session_state.get("pred_result")
    if not r:
        return
    st.divider()
    if "errors" in r:
        st.error("The prediction was refused, so no probability is shown. Please fix:")
        for e in r["errors"]:
            st.markdown("- " + e)
        return
    res, ex, actual = r["res"], r["ex"], r["actual"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Podium probability", "{:.1%}".format(res["podium_probability"]))
    c2.metric("Predicted class", "Podium" if res["predicted_podium"] else "Not podium")
    c3.metric("Decision threshold", "{:.1%}".format(res["threshold"]))
    if actual:
        c4.metric("Actual finish", "P{}".format(actual["finish"]),
                  "podium" if actual["finish"] <= 3 else "not podium", delta_color="off")
    elif pf and pf.get("actual_podium") is not None:
        c4.metric("Actual result", "Podium" if pf["actual_podium"] else "Not podium")
    else:
        c4.metric("Actual finish", "not known")
    left, right = st.columns(2)
    with left:
        st.markdown("**Local explanation (this row only)**")
        t1, t2 = st.tabs(["SHAP", "LIME"])
        with t1:
            st.pyplot(ex["shap_figure"])
            st.caption("SHAP values are in log-odds of a podium; they show what the model relies on, not causes.")
        with t2:
            st.pyplot(ex["lime_figure"])
    with right:
        st.markdown("**In plain language** ({})".format(r["expl"].model))
        if r["expl"].error:
            st.warning("API connection error")
        st.write(r["expl"].text)
        with st.expander("What the explanation model received"):
            st.json(r["payload"])


def prediction_view():
    st.header("Podium prediction")
    try:
        from prediction import predictor
        specs = predictor.feature_specs()
        flag_for = predictor.bundle()["flag_for"]
    except FileNotFoundError as exc:
        st.error("Missing file: {}. Put the saved model in models/podium_model.joblib and the table in "
                 "data/modelling_table.csv.".format(exc.filename))
        return
    pf = st.session_state.get("pred_prefill")
    if pf and pf.get("driver_label"):
        st.info("{}{}".format(pf["driver_label"], " - " + pf["race_label"] if pf.get("race_label") else ""))
    st.caption("Enter the pre-race values the saved Milestone 1 model expects. Missing or out-of-range "
               "values are refused with a message; nothing is clipped silently.")
    loader(predictor)

    cd, cc = st.columns(2)
    fd = cd.checkbox(predictor.FLAG_FIELDS["driver_no_prior_standing"]["label"], key="pf_driver_no_prior_standing",
                     help=predictor.FLAG_FIELDS["driver_no_prior_standing"]["help"])
    fc = cc.checkbox(predictor.FLAG_FIELDS["constructor_no_prior_standing"]["label"], key="pf_constructor_no_prior_standing",
                     help=predictor.FLAG_FIELDS["constructor_no_prior_standing"]["help"])
    locked = set()
    if fd:
        locked |= set(flag_for["driver_no_prior_standing"])
    if fc:
        locked |= set(flag_for["constructor_no_prior_standing"])

    left, right = st.columns(2)
    for i, (f, spec) in enumerate(specs.items()):
        col = left if i % 2 == 0 else right
        key = "pf_" + f
        col.text_input("{} ({})".format(spec["label"], spec["unit"]), key=key, disabled=f in locked,
                       placeholder="{:g} to {:g}".format(spec["min"], spec["max"]),
                       help="{} Valid range: {:g} to {:g}{}.".format(
                           spec["help"], spec["min"], spec["max"],
                           "" if spec["kind"] == "float" else ", whole numbers"))
        if f in locked:
            col.caption(":gray[set automatically: no standing yet]")
        elif pf and pf["source"].get(f) == "default" and st.session_state.get(key) == fmt(pf["values"][f], spec["kind"]):
            col.caption(":gray[default value (training median): edit it if you know the real one]")

    if st.button("Predict", type="primary"):
        values = {f: st.session_state.get("pf_" + f) for f in specs}
        values["driver_no_prior_standing"] = 1 if fd else 0
        values["constructor_no_prior_standing"] = 1 if fc else 0
        run_prediction(predictor, values, pf)
    show_result(pf)


# ------------------------------------------------------------------ router
if view == "Chat":
    chat_view()
else:
    prediction_view()

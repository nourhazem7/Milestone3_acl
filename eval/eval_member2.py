"""
eval/eval_member2.py - Member 2 evaluation runner & context exporter for Member 3.

Run from repo root:
  python -m eval.eval_member2                  # live gold facts + 6 prediction cases + Member 3 exports
  python -m eval.eval_member2 --run-pipeline   # end-to-end error analysis via integration.pipeline.Assistant
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from integration.db import Database
from integration.pipeline import Assistant, SCOPE, prediction_payload
from integration.registry import load_components
from integration.turn_logger import TurnLogger
from prediction import predictor
from retrieval.templates import TEMPLATES, run_template

EVAL_DIR = os.path.join(ROOT, "eval")
QA_TEST_PATH = os.path.join(EVAL_DIR, "qa_test_set.json")
PRED_CASES_PATH = os.path.join(EVAL_DIR, "prediction_test_cases.json")
M3_QA_OUT = os.path.join(EVAL_DIR, "member3_qa_context.json")
M3_PRED_OUT = os.path.join(EVAL_DIR, "member3_prediction_context.json")
ERR_OUT = os.path.join(EVAL_DIR, "error_analysis_results.json")


def export_qa_gold_facts(db):
    """Compute live gold facts from Neo4j for all Q&A test items and export for Member 3."""
    with open(QA_TEST_PATH, encoding="utf-8") as fh:
        items = json.load(fh)

    results = []
    empty_ok = 0
    empty_total = 0

    with db.session() as sess:
        for item in items:
            tpl = item["template"]
            if tpl is None:
                results.append({
                    **item,
                    "gold_status": "out_of_scope",
                    "cypher": None,
                    "scope": "",
                    "gold_rows": [],
                })
                continue

            out = run_template(sess, tpl, item["params"])
            rows = out["rows"]
            status = "empty" if not rows else "ok"
            if item["category"] == "empty_result":
                empty_total += 1
                if status == "empty":
                    empty_ok += 1

            results.append({
                **item,
                "gold_status": status,
                "cypher": out["cypher"],
                "resolved_params": out["params"],
                "scope": SCOPE.get(tpl, ""),
                "gold_rows": rows,
            })

    with open(M3_QA_OUT, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    non_empty_expected = [r for r in results if r["category"] not in ("empty_result", "out_of_scope")]
    non_empty_ok = sum(1 for r in non_empty_expected if r["gold_status"] == "ok")
    print(f"Q&A Gold Facts exported -> {M3_QA_OUT}")
    print(f"  Standard/follow-up/ambiguous with live rows : {non_empty_ok}/{len(non_empty_expected)}")
    print(f"  Empty-result items returning 0 rows         : {empty_ok}/{empty_total}")
    print(f"  Out-of-scope items                          : {sum(1 for r in results if r['category'] == 'out_of_scope')}")
    return results


def export_prediction_cases(db):
    """Build 6 driver-and-race cases (3 predicted podiums, 3 predicted non-podiums),
    compute live SHAP/LIME + strictly pre-race KG facts, and export for Member 3."""
    t = predictor.table()
    test_df = t[t["split"] == "test"].copy()

    # Score candidate rows from test split (2020-2024) to pick clean podium & non-podium cases
    scored = []
    for row in test_df.itertuples():
        pf = predictor.prefill(int(row.driverId), int(row.raceId))
        res = predictor.predict(pf["values"])
        scored.append({
            "driver_id": int(row.driverId),
            "race_id": int(row.raceId),
            "constructor_id": int(row.constructorId),
            "year": int(row.year),
            "prob": res["podium_probability"],
            "predicted_podium": res["predicted_podium"],
            "actual_podium": bool(row.podium),
        })

    # Always include Bottas 2020 Sakhir GP (driver 822, race 1046) as anchor podium case
    podiums = [c for c in scored if c["predicted_podium"]]
    non_podiums = [c for c in scored if not c["predicted_podium"]]

    podiums.sort(key=lambda x: (0 if (x["driver_id"] == 822 and x["race_id"] == 1046) else 1, -x["prob"]))
    non_podiums.sort(key=lambda x: x["prob"])

    # Pick 3 distinct drivers for podium (high, medium-high, borderline) and 3 for non-podium (low, mid, upset)
    chosen = []
    seen_drivers = set()
    for pool in (
        [podiums[0], podiums[len(podiums) // 2], podiums[-1]],
        [non_podiums[0], non_podiums[len(non_podiums) // 2],
         next((x for x in reversed(non_podiums) if x["actual_podium"]), non_podiums[-1])],
    ):
        for cand in pool:
            if cand["driver_id"] not in seen_drivers:
                seen_drivers.add(cand["driver_id"])
                chosen.append(cand)

    case_specs = []
    m3_payloads = []

    with db.session() as sess:
        for idx, c in enumerate(chosen, 1):
            pf = predictor.prefill(c["driver_id"], c["race_id"])
            res = predictor.predict(pf["values"])
            ex = predictor.explain(res["features"], make_plots=False)
            gf = predictor.graph_facts(sess, c["driver_id"], c["constructor_id"], c["race_id"])
            actual = predictor.actual_finish(sess, c["driver_id"], c["race_id"])
            drv_rec = sess.run(
                "MATCH (d:Driver {driverId: $id}) RETURN d.forename + ' ' + d.surname AS name",
                {"id": c["driver_id"]},
            ).single()
            driver_name = drv_rec["name"] if drv_rec else str(c["driver_id"])

            payload = prediction_payload(res, ex, gf["facts"], race=gf["race"])
            case_specs.append({
                "id": f"pred_0{idx}",
                "driver_id": c["driver_id"],
                "driver_name": driver_name,
                "constructor_id": c["constructor_id"],
                "race_id": c["race_id"],
                "race": gf["race"],
                "predicted_podium": res["predicted_podium"],
                "probability": round(res["podium_probability"], 4),
                "actual_podium": c["actual_podium"],
                "actual_finish": actual["finish"] if actual else None,
            })
            m3_payloads.append({
                "id": f"pred_0{idx}",
                "driver_name": driver_name,
                "actual_podium": c["actual_podium"],
                "actual_finish": actual["finish"] if actual else None,
                "payload": payload,
            })

    with open(PRED_CASES_PATH, "w", encoding="utf-8") as fh:
        json.dump(case_specs, fh, indent=2, ensure_ascii=False)
    with open(M3_PRED_OUT, "w", encoding="utf-8") as fh:
        json.dump(m3_payloads, fh, indent=2, ensure_ascii=False)

    print(f"\nPrediction cases exported -> {PRED_CASES_PATH} & {M3_PRED_OUT}")
    for cs in case_specs:
        rname = f"{cs['race']['year']} {cs['race']['name']}" if cs["race"] else cs["race_id"]
        print(f"  {cs['id']}: {cs['driver_name']} @ {rname} | prob={cs['probability']:.1%} "
              f"pred={'podium' if cs['predicted_podium'] else 'no podium'} | actual P{cs['actual_finish']}")


def print_report_table(qa_results):
    """Print the Section 6 Question Types & Examples Markdown table for the final report."""
    print("\n=== Report Table: Question Types & Examples ===")
    print("| Intent | Template | Required Entities | Example Question | Sample Result |")
    print("|---|---|---|---|---|")
    seen = set()
    for r in qa_results:
        tpl = r["template"]
        if tpl is None or tpl in seen or r["gold_status"] != "ok":
            continue
        seen.add(tpl)
        req = ", ".join(TEMPLATES[tpl]["required"]) or "(none)"
        sample = str(r["gold_rows"][0])[:90] + ("..." if len(str(r["gold_rows"][0])) > 90 else "")
        print(f"| `{r['intent']}` | `{tpl}` | {req} | {r['question']} | `{sample}` |")


def run_end_to_end_error_analysis(db, qa_results):
    """Run all 36 Q&A items through integration.pipeline.Assistant and group failures by stage."""
    comps = load_components(db)
    print(f"\nRunning end-to-end error analysis (NLU={comps['status']['nlu']}, LLM={comps['status']['llm']})...")
    stages = {"pass": 0, "intent_error": 0, "entity_error": 0, "query_error": 0, "other_error": 0}
    records = []

    for item in qa_results:
        assistant = Assistant(db, comps, TurnLogger(os.path.join(ROOT, "logs", "eval_turns.jsonl")))
        for prior in item.get("prior_turns", []):
            assistant.handle(prior)

        turn = assistant.handle(item["question"])
        if item["category"] == "ambiguous" and turn.kind == "clarify" and item.get("clarification_reply"):
            turn = assistant.handle(item["clarification_reply"])

        stage = "pass"
        note = ""
        if item["category"] == "out_of_scope":
            if turn.kind != "refuse":
                stage, note = "intent_error", f"expected refuse, got {turn.kind} ({turn.intent})"
        elif item["category"] == "empty_result":
            if turn.intent != item["intent"]:
                stage, note = "intent_error", f"expected {item['intent']}, got {turn.intent}"
            elif turn.kind != "no_data":
                stage, note = "query_error", f"expected no_data, got {turn.kind} with {len(turn.rows)} rows"
        else:
            if turn.intent != item["intent"]:
                stage, note = "intent_error", f"expected {item['intent']}, got {turn.intent}"
            elif turn.kind == "clarify":
                stage, note = "entity_error", f"unresolved clarification: {turn.text}"
            elif turn.template != item["template"]:
                stage, note = "query_error", f"expected template {item['template']}, got {turn.template}"
            elif turn.rows != item["gold_rows"]:
                stage, note = "entity_error", f"params/rows mismatch: got params={turn.params}"

        stages[stage] += 1
        records.append({
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "stage": stage,
            "note": note,
            "expected_intent": item["intent"],
            "got_intent": turn.intent,
            "expected_template": item["template"],
            "got_template": turn.template,
            "got_kind": turn.kind,
        })

    with open(ERR_OUT, "w", encoding="utf-8") as fh:
        json.dump({"summary": stages, "items": records}, fh, indent=2, ensure_ascii=False)
    print("Error analysis summary:", stages)
    print(f"Saved detailed breakdown -> {ERR_OUT}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-pipeline", action="store_true",
                        help="Also run all 36 items through integration.pipeline.Assistant for error analysis.")
    args = parser.parse_args()

    db = Database(os.path.join(ROOT, "config.txt"))
    qa_results = export_qa_gold_facts(db)
    export_prediction_cases(db)
    print_report_table(qa_results)
    if args.run_pipeline:
        run_end_to_end_error_analysis(db, qa_results)


if __name__ == "__main__":
    main()
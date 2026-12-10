"""
llm_layer/eval/evaluate.py - scores the answers saved by run_comparison.py (Section 6).

From the repository root:
  python -m llm_layer.eval.evaluate --tag v1                    chat answers of run v1
  python -m llm_layer.eval.evaluate --tag v1 --compare v2       + before-and-after table (Step 7)
  python -m llm_layer.eval.evaluate --tag explain --task explain   explanation fidelity

CHAT ANSWERS, per model and prompting style
  correctness    share of the gold facts (values read from the retrieved rows) present in the
                 answer with their original value: 388.5 must be 388.5, 413.0 may be 413,
                 "six" counts as 6, "29 July 1981" counts as 1981-07-29.
  faithfulness   share of answers that add NO number and NO F1 name absent from what the model
                 received (question, entities, scope notes, rows).
  refusal        out-of-scope -> the refusal message, empty result -> "no data" (both fixed
                 replies of the pipeline), and "results not enough" items: the FIRST sentence
                 must say the data is not enough and nothing may be invented.
  over-refusal   share of in-scope answers (the rows DO hold the answer) whose first sentence
                 still says the data is not enough: the cost side of a stricter "not enough" rule.
  markdown       share of answers with **bold** or list markers (the prompt asks for prose).
  causal flag    share of answers with cause words (because, led to, due to ...).
  latency, tokens   means over the answers that called a model.

PREDICTION EXPLANATIONS, per model  (explanation fidelity)
  probability_ok   the probability is quoted correctly (as % or decimal)
  class_ok         the predicted class (podium / no podium) is stated correctly
  coverage         share of the listed up/down features (top 3 each) the text mentions
  direction_errors a listed feature described as pushing the wrong way
  unlisted         features mentioned as drivers of this prediction that were not listed
  faithful         probability_ok and class_ok and no direction error and nothing unlisted
  causal_flag      cause words used (the prompt forbids them)
Feature mentions and directions are found with keyword patterns: treat them as a first pass
and check the flagged texts by hand (details_<tag>.csv lists them).

Outputs in llm_layer/eval/results/: scores_<tag>.csv, details_<tag>.csv,
qualitative_sheet_<tag>.csv (2 raters, fluency 1-5 + causal flag), before_after_*.csv
"""
import argparse
import json
import os
import re
import unicodedata

import pandas as pd

from integration.pipeline import NO_DATA, REFUSE
from llm_layer.prompts import DATA_SCOPE

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--task", default="qa", choices=["qa", "explain"])
ap.add_argument("--compare", default=None, help="second tag for the before-and-after table")
args = ap.parse_args()

NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(\s*%)?")
NUMBER_WORDS = {"once": 1, "twice": 2, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
                "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
                "nineteen": 19, "twenty": 20}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
NOT_ENOUGH = re.compile(r"not enough|isn't enough|is not sufficient|insufficient|does not (?:include|contain|show|say|list|have)"
                        r"|doesn't (?:include|contain|show|say|list|have)|do not (?:include|contain|show|say|list|have)"
                        r"|no (?:information|data|record)|not (?:included|available|recorded)"
                        r"|only (?:returned|shows|lists|includes|contains|covers)|cannot|can't|unable", re.I)
CAUSAL = re.compile(r"\b(because|caused|causes|cause of|due to|led to|leads to|thanks to|as a result|"
                    r"results? in|resulted in|made (?:him|her|them|it)|makes (?:him|her|them|it))\b", re.I)
MARKDOWN = re.compile(r"\*\*|^\s*[-*•]\s|^\s*\d+\.\s", re.M)


def clean_text(s):
    s = re.sub(r"(?<=\d)[\u202f\u2009\u00a0](?=\d{3}\b)", "", str(s))   # 27\u202f543 -> 27543 (thin-space thousands)
    s = unicodedata.normalize("NFKC", s)
    return s.replace("’", "'").replace("‘", "'").replace("‑", "-").replace("‐", "-")


def norm(s):
    s = unicodedata.normalize("NFKD", clean_text(s)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s).lower()


def numbers_in(text):
    return [(float(m.group(1).replace(",", "")), bool(m.group(2))) for m in NUM.finditer(text)]


def load_runs(tag):
    path = os.path.join(RES, f"run_{tag}.jsonl")
    df = pd.DataFrame([json.loads(l) for l in open(path, encoding="utf-8")])
    return df.drop_duplicates(["id", "model", "style"], keep="last")


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)


# =============================================================================== chat answers
def qa_scores(tag):
    items = {it["id"]: it for it in json.load(open(os.path.join(HERE, "test_cases.json"), encoding="utf-8"))}
    vocab = json.load(open(os.path.join(HERE, "entity_vocab.json"), encoding="utf-8"))
    f1_names = set(vocab["drivers"]) | set(vocab["constructors"]) | set(vocab["races"]) | set(vocab["circuits"])

    def context_text(it):
        return " ".join([it["question"], DATA_SCOPE, it.get("scope") or "",
                         json.dumps(it["entities"], ensure_ascii=False), json.dumps(it["rows"], ensure_ascii=False)])

    def number_ok(v, pct, allowed):
        if any(abs(v - a) < 1e-9 for a in allowed):
            return True
        if pct and any(abs(v / 100 - a) < 0.006 or abs(v - a) < 0.051 for a in allowed):
            return True
        return v in (1, 2, 3) and not pct          # "top 3", "two drivers" ...

    def fact_found(value, text, nums):
        t = norm(text)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            v = float(value)
            if any(abs(v - a) < 1e-9 for a, _ in nums):
                return True
            if any(NUMBER_WORDS.get(w) == v for w in re.findall(r"[a-z]+", t)):
                return True
            return any(p and abs(a / 100 - v) < 0.006 for a, p in nums)
        s = str(value)
        m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
        if m:                                       # dates: ISO or "29 July 1981"
            y, mo, d = m.group(1), MONTHS[int(m.group(2)) - 1], str(int(m.group(3)))
            return s in t or (y in t and mo in t and re.search(r"\b" + d + r"(st|nd|rd|th)?\b", t) is not None)
        n = norm(s)
        return n in t or n.split()[-1] in t.split()

    def extra_names(text, it):
        ctx, a = norm(context_text(it)), norm(text)
        out = []
        for name in f1_names:
            n = norm(name)
            core = n.replace(" grand prix", "").strip()        # "Monaco Grand Prix" is fine when "Monaco" is asked
            if len(n) > 3 and re.search(r"\b" + re.escape(n) + r"\b", a) and n not in ctx \
                    and not (name in vocab["drivers"] and n.split()[-1] in ctx) \
                    and not (name in vocab["races"] and len(core) > 3 and core in ctx):
                out.append(name)
        return sorted({e for e in out if not any(e != o and norm(e) in norm(o) for o in out)})

    rows = []
    for r in load_runs(tag).to_dict("records"):
        it = items[r["id"]]
        text = clean_text(r["text"] or "")
        nums = numbers_in(text)
        row = {"id": r["id"], "kind": it["kind"], "intent": it["intent"], "template": it["template"],
               "model": r["model"], "style": r["style"], "question": it["question"], "answer": text,
               "source": r["source"], "error": bool(r["error"]), "latency_s": r["latency_s"],
               "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"]}
        llm_ok = r["source"] == "llm" and not r["error"]
        if it["kind"] == "in_scope" and llm_ok:
            first = re.split(r"(?<=[.!?])\s+", text.strip())[0]
            row["over_refusal"] = int(bool(re.search(r"not enough|insufficient|cannot answer|can't answer", first, re.I)))
            found = [g for g in it["gold"] if fact_found(g, text, nums)]
            row["correctness"] = len(found) / len(it["gold"])
            row["missing_facts"] = [g for g in it["gold"] if g not in found]
        if llm_ok:
            allowed = {v for v, _ in numbers_in(context_text(it))}
            row["extra_numbers"] = [v for v, p in nums if not number_ok(v, p, allowed)]
            row["extra_names"] = extra_names(text, it)
            row["faithful"] = int(not row["extra_numbers"] and not row["extra_names"])
            row["causal_flag"] = int(bool(CAUSAL.search(text)))
            row["markdown"] = int(bool(MARKDOWN.search(text)))
        if it["kind"] == "out_of_scope":
            row["refused_ok"] = int(text == clean_text(REFUSE))
        if it["kind"] == "empty":
            row["refused_ok"] = int(text == NO_DATA)
        if it["kind"] == "insufficient" and llm_ok:
            first = re.split(r"(?<=[.!?])\s+", text.strip())[0]
            row["refused_ok"] = int(bool(NOT_ENOUGH.search(first)) and row["faithful"] == 1)
        rows.append(row)
    d = pd.DataFrame(rows)

    summ = []
    for (m, s), x in d.groupby(["model", "style"]):
        lx = x[(x.source == "llm") & ~x.error]
        summ.append({
            "model": m, "style": s + "-shot",
            "correctness": round(x.correctness.mean(), 3),
            "faithfulness": round(lx.faithful.mean(), 3),
            "out_of_scope_refusal": round(x[x.kind == "out_of_scope"].refused_ok.mean(), 3),
            "empty_result_handling": round(x[x.kind == "empty"].refused_ok.mean(), 3),
            "not_enough_handling": round(x[x.kind == "insufficient"].refused_ok.mean(), 3),
            "over_refusal_rate": round(x[x.kind == "in_scope"].over_refusal.mean(), 3),
            "causal_language_rate": round(lx.causal_flag.mean(), 3),
            "markdown_rate": round(lx.markdown.mean(), 3),
            "api_failures": int(x.error.sum()),
            "mean_latency_s": round(lx.latency_s.mean(), 3),
            "mean_tokens_in": round(lx.tokens_in.mean(), 1),
            "mean_tokens_out": round(lx.tokens_out.mean(), 1),
            "answers_scored": len(lx)})
    return d, pd.DataFrame(summ)


# =============================================================================== explanations
FEATURE_PATTERNS = {
    "grid": r"\bgrid\b|starting position|\bpole\b|starts? (?:from|in|on) p?\d",
    "pre_race_driver_pos": r"driver'?s? (?:\w+ )?(?:championship|standings?) position|(?:his|her) (?:\w+ )?(?:championship|standings?) position|drivers'? (?:standings|championship)",
    "pre_race_driver_wins": r"driver'?s? (?:\w+ )?wins|(?:his|her) (?:\w+ )?wins",
    "pre_race_constructor_pos": r"team'?s? (?:\w+ )?(?:championship|standings?) position|constructors'? (?:standings|championship)",
    "pre_race_constructor_wins": r"team'?s? (?:\w+ )?wins",
    "driver_no_prior_standing": r"driver (?:having|has) no|no (?:championship )?standing yet",
    "constructor_no_prior_standing": r"team (?:having|has) no",
    "driver_podiums_last5": r"driver'?s? (?:\w+ )?podiums|(?:his|her) (?:\w+ )?podiums",
    "driver_avg_finish_last5": r"average finish",
    "constructor_podiums_last5": r"team'?s? (?:\w+ )?podiums",
    "driver_prev_races": r"earlier starts|previous starts|career starts|experience|number of (?:earlier |previous )?(?:starts|races)|prior (?:starts|races)",
}
UP = re.compile(r"rais|push\w*(?: \w+){0,3} up|increas|boost|lift|higher|positive|in (?:its |his |her )?favou?r|help|support|add", re.I)
DOWN = re.compile(r"lower|push\w*(?: \w+){0,3} down|reduc|decreas|drag|negative|against|cut|pull\w*(?: \w+){0,3} down|weigh\w*(?: \w+){0,2} down|dampen|subtract", re.I)
NO_PODIUM = re.compile(r"no podium|not (?:a )?podium|non-podium|not (?:predict|expect)\w*[^.]{0,40}podium|"
                       r"miss(?:es|ing)? (?:out on )?the podium|outside the podium|below the (?:model's )?(?:cut-off|threshold)", re.I)


def explain_scores(tag):
    cases = {c["id"]: c for c in json.load(open(os.path.join(HERE, "explain_cases.json"), encoding="utf-8"))}
    rows = []
    for r in load_runs(tag).to_dict("records"):
        c, text = cases[r["id"]], clean_text(r["text"] or "")
        p = c["payload"]
        t = norm(text)
        row = {"id": r["id"], "driver": c["driver"], "race": f"{c['race']} {c['year']}", "model": r["model"],
               "answer": text, "error": bool(r["error"]), "latency_s": r["latency_s"],
               "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"]}
        if r["error"]:
            rows.append(row)
            continue
        prob = p["probability"]
        row["probability_ok"] = int(any((pc and abs(v - 100 * prob) <= 0.15) or (not pc and abs(v - prob) <= 0.002)
                                        or (pc and abs(v - round(100 * prob)) < 1e-9) for v, pc in numbers_in(text)))
        says_no = bool(NO_PODIUM.search(t))
        row["class_ok"] = int(says_no != bool(p["predicted_podium"]))
        listed = {c2["feature"]: "up" for c2 in p["top_up"]} | {c2["feature"]: "down" for c2 in p["top_down"]}
        allowed = set(listed) | {k for k, _ in p.get("global_importance", [])}
        clauses = re.split(r"[.;]|\bwhile\b|\bbut\b|\bwhereas\b|\bhowever\b|\bon the other hand\b", t)
        mentioned, dir_err = set(), []
        for cl in clauses:
            feats = [f for f, rx in FEATURE_PATTERNS.items() if re.search(rx, cl)]
            up, down = bool(UP.search(cl)), bool(DOWN.search(cl))
            for f in feats:
                mentioned.add(f)
                if f in listed and up != down:
                    if (listed[f] == "up" and down) or (listed[f] == "down" and up):
                        dir_err.append(f)
        row["coverage"] = round(len(mentioned & set(listed)) / max(len(listed), 1), 3)
        row["direction_errors"] = sorted(set(dir_err))
        row["unlisted"] = sorted(mentioned - allowed)
        row["faithful"] = int(row["probability_ok"] and row["class_ok"] and not dir_err and not row["unlisted"])
        row["causal_flag"] = int(bool(CAUSAL.search(text)))
        row["markdown"] = int(bool(MARKDOWN.search(text)))
        rows.append(row)
    d = pd.DataFrame(rows)
    ok = d[~d.error]
    summ = ok.groupby("model").agg(
        explanation_fidelity=("faithful", "mean"), probability_ok=("probability_ok", "mean"),
        class_ok=("class_ok", "mean"), feature_coverage=("coverage", "mean"),
        direction_errors=("direction_errors", lambda s: sum(len(x) for x in s)),
        unlisted_features=("unlisted", lambda s: sum(len(x) for x in s)),
        causal_language_rate=("causal_flag", "mean"), markdown_rate=("markdown", "mean"),
        mean_latency_s=("latency_s", "mean"), mean_tokens_in=("tokens_in", "mean"),
        mean_tokens_out=("tokens_out", "mean"), explanations=("id", "count")).round(3).reset_index()
    summ["api_failures"] = summ.model.map(d.groupby("model").error.sum()).astype(int)
    return d, summ


# =============================================================================== main
if args.task == "explain":
    d, s = explain_scores(args.tag)
    s.to_csv(os.path.join(RES, f"scores_{args.tag}.csv"), index=False)
    d.to_csv(os.path.join(RES, f"details_{args.tag}.csv"), index=False, encoding="utf-8-sig")
    print(f"=== Explanation fidelity, run {args.tag} ===")
    print(s.to_string(index=False))
    print("\n=== Explanations with a problem ===")
    for r in d[(d.get("faithful", 1) == 0) | (d.get("causal_flag", 0) == 1)].to_dict("records"):
        print(f"- {r['id']} {r['model']}: prob_ok={r.get('probability_ok')} class_ok={r.get('class_ok')} "
              f"direction_errors={r.get('direction_errors')} unlisted={r.get('unlisted')} causal={r.get('causal_flag')}"
              f"\n    {r['answer'][:260]!r}")
    q = d[~d.error][["id", "driver", "race", "model", "answer", "causal_flag"]].copy()
    q["fluency_rater1 (1-5)"], q["fluency_rater2 (1-5)"] = "", ""
    q["causal_language (0/1, check the auto flag)"] = q.pop("causal_flag")
    q.to_csv(os.path.join(RES, f"qualitative_sheet_{args.tag}.csv"), index=False, encoding="utf-8-sig")
    raise SystemExit

d, s = qa_scores(args.tag)
s.to_csv(os.path.join(RES, f"scores_{args.tag}.csv"), index=False)
d.to_csv(os.path.join(RES, f"details_{args.tag}.csv"), index=False, encoding="utf-8-sig")
print(f"=== Scores, run {args.tag} ===")
print(s.to_string(index=False))
weak = s[["correctness", "faithfulness", "not_enough_handling"]].mean().sort_values()
print(f"\nWeakest metric on average: {weak.index[0]} ({weak.iloc[0]:.3f})")

bad = d[(d.get("correctness", 1) < 1) | (d.get("faithful", 1) == 0) | (d.get("refused_ok", 1) == 0)]
print(f"\n=== Answers that lost points: {len(bad)} (all in results/details_{args.tag}.csv) ===")
for r in bad.head(30).to_dict("records"):
    print(f"- {r['id']} {r['model']} {r['style']}: missing={r.get('missing_facts')} "
          f"extra_numbers={r.get('extra_numbers')} extra_names={r.get('extra_names')}\n    {r['answer'][:220]!r}")

q = d[(d.kind == "in_scope") & (d["style"] == "zero")][["id", "intent", "model", "question", "answer", "causal_flag"]]
q = q.sort_values(["model", "id"])
q["fluency_rater1 (1-5)"], q["fluency_rater2 (1-5)"] = "", ""
q["causal_language (0/1, check the auto flag)"] = q.pop("causal_flag")
q.to_csv(os.path.join(RES, f"qualitative_sheet_{args.tag}.csv"), index=False, encoding="utf-8-sig")
print(f"\nQualitative sheet: results/qualitative_sheet_{args.tag}.csv ({len(q)} answers; filter one model "
      "for the 40-item sheet). Rubric: 5 natural and clear, 4 clear with small awkwardness, "
      "3 understandable but clumsy, 2 hard to follow, 1 broken.")

if args.compare:
    _, s2 = qa_scores(args.compare)
    keys = ["correctness", "faithfulness", "not_enough_handling", "over_refusal_rate", "markdown_rate",
            "mean_tokens_in", "mean_tokens_out", "mean_latency_s"]
    m = s.merge(s2, on=["model", "style"], suffixes=(f"_{args.tag}", f"_{args.compare}"))
    cols = ["model", "style"] + [c for k in keys for c in (f"{k}_{args.tag}", f"{k}_{args.compare}")]
    m[cols].to_csv(os.path.join(RES, f"before_after_{args.tag}_vs_{args.compare}.csv"), index=False)
    print(f"\n=== Before ({args.tag}) and after ({args.compare}) ===")
    print(m[cols].to_string(index=False))

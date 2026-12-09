"""
llm_layer/eval/build_test_cases.py - builds the LLM-layer test set (test_cases.json).

Every item is the exact `ctx` the pipeline passes to generate_answer():
    {question, intent, template, entities, rows, scope}
with Member 1's intent names, the template names of retrieval/templates.py and the rows in
the exact column format those Cypher templates return. The rows are computed here with
pandas from the same CSVs the graph was built from (kg/), following each template's Cypher
line by line, so the set can be built without a database. (With Neo4j running, the same
items can be re-run through retrieval.templates.run_template to check them.)

Items: 40 in scope = 8 intents x 5 different questions, plus 4 out-of-scope, 2 empty
results and 3 "results not enough" items.  Each in-scope item lists its gold facts: the
values (read from the rows, never typed by hand) that a correct answer must contain.

Run from the repository root:   python -m llm_layer.eval.build_test_cases
"""
import json
import os

import pandas as pd

from integration.pipeline import SCOPE

HERE = os.path.dirname(os.path.abspath(__file__))
KG = os.path.join(HERE, "..", "..", "kg")


def load(name):
    return pd.read_csv(os.path.join(KG, name + ".csv"), na_values=["\\N", ""], keep_default_na=False)


drivers, constructors, circuits = load("drivers"), load("constructors"), load("circuits")
races, results, qualifying, pit_stops, status = (load("races"), load("results"), load("qualifying"),
                                                 load("pit_stops"), load("status"))
drivers["full"] = drivers.forename + " " + drivers.surname
races["date"] = pd.to_datetime(races["date"])
R = (results.merge(races[["raceId", "year", "name", "date", "circuitId"]], on="raceId")
            .merge(drivers[["driverId", "full"]], on="driverId")
            .merge(constructors[["constructorId", "name"]].rename(columns={"name": "cname"}), on="constructorId")
            .merge(status, on="statusId"))
R["finished"] = (R.status == "Finished") | R.status.str.startswith("+")

did = lambda full: int(drivers.loc[drivers.full == full, "driverId"].iloc[0])
cid = lambda name: int(constructors.loc[constructors.name == name, "constructorId"].iloc[0])
ccid = lambda ref: int(circuits.loc[circuits.circuitRef == ref, "circuitId"].iloc[0])
cname = lambda i: circuits.loc[circuits.circuitId == i, "name"].iloc[0]


def py(v):
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and v != v:
        return None
    return v


def years(d, y1, y2):
    return d[(d.year >= y1) & (d.year <= y2)]


# ------------------------------------------------------- the templates (same logic as the Cypher)
def driver_season_stats(d, y1=1950, y2=2100):
    x = years(R[R.driverId == d], y1, y2)
    if x.empty:
        return []
    return [{"driver": x.full.iloc[0], "year_from": y1, "year_to": y2, "races": len(x),
             "points": float(x.points.sum()), "wins": int((x.positionOrder == 1).sum()),
             "podiums": int((x.positionOrder <= 3).sum())}]


def driver_circuit_stats(d, c, y1=1950, y2=2100):
    x = years(R[(R.driverId == d) & (R.circuitId == c)], y1, y2)
    if x.empty:
        return []
    return [{"driver": x.full.iloc[0], "circuit": cname(c), "starts": len(x),
             "wins": int((x.positionOrder == 1).sum()), "podiums": int((x.positionOrder <= 3).sum()),
             "avg_classified_finish": py(x.position.mean()), "best_finish": int(x.positionOrder.min())}]


def constructor_season_points(c, y1=1950, y2=2100):
    x = years(R[R.constructorId == c], y1, y2)
    return [{"constructor": g.cname.iloc[0], "season": int(y), "points": float(g.points.sum()),
             "wins": int((g.positionOrder == 1).sum())} for y, g in x.groupby("year")]


def constructor_reliability(c, y1=1950, y2=2100):
    x = years(R[R.constructorId == c], y1, y2)
    if x.empty:
        return []
    nf = int((~x.finished).sum())
    return [{"constructor": x.cname.iloc[0], "year_from": y1, "year_to": y2, "entries": len(x),
             "finishes": int(x.finished.sum()), "non_finishes": nf,
             "non_finish_pct": round(1000.0 * nf / len(x)) / 10}]


def teammate_head_to_head(d1, d2, c=None, y1=1950, y2=2100):
    a, b = years(R[R.driverId == d1], y1, y2), R[R.driverId == d2]
    m = a.merge(b, on=["raceId", "constructorId"], suffixes=("_1", "_2"))
    if c is not None:
        m = m[m.constructorId == c]
    out = [{"driver_1": g.full_1.iloc[0], "driver_2": g.full_2.iloc[0], "constructor": g.cname_1.iloc[0],
            "shared_races": len(g), "driver_1_ahead": int((g.positionOrder_1 < g.positionOrder_2).sum()),
            "driver_2_ahead": int((g.positionOrder_2 < g.positionOrder_1).sum())}
           for _, g in m.groupby("constructorId")]
    return sorted(out, key=lambda r: -r["shared_races"])[:10]


def race_podium(name, year):
    x = R[(R.name == name) & (R.year == year) & (R.positionOrder <= 3)].sort_values("positionOrder")
    return [{"race": name, "year": year, "date": r.date.date().isoformat(), "position": int(r.positionOrder),
             "driver": r.full, "constructor": r.cname} for r in x.itertuples()]


def circuit_info(c, y1=1950, y2=2100):
    x = years(races[races.circuitId == c], y1, y2)
    if x.empty:
        return []
    ci = circuits[circuits.circuitId == c].iloc[0]
    return [{"circuit": ci["name"], "location": ci["location"], "country": ci["country"],
             "races_held": len(x), "first_year": int(x.year.min()), "last_year": int(x.year.max())}]


def pole_positions(d=None, y1=1950, y2=2100):
    q = qualifying[qualifying.position == 1].merge(races[["raceId", "year"]], on="raceId") \
        .merge(drivers[["driverId", "full"]], on="driverId")
    q = years(q, y1, y2)
    if d is not None:
        q = q[q.driverId == d]
    out = [{"driver": n, "poles": len(g), "first_year": int(g.year.min()), "last_year": int(g.year.max())}
           for n, g in q.groupby("full")]
    return sorted(out, key=lambda r: (-r["poles"], r["driver"]))[:5]


def grid_gain(c, year):
    x = R[(R.circuitId == c) & (R.year == year) & (R.grid > 0) & R.position.notna()].copy()
    x["gain"] = x.grid - x.position
    x = x.sort_values(["gain", "positionOrder"], ascending=[False, True]).head(5)
    return [{"race": r.name, "year": year, "driver": r.full, "grid": int(r.grid), "finish": int(r.position),
             "places_gained": int(r.gain)} for r in x.itertuples()]


def fastest_pit_stop(name, year):
    p = pit_stops.merge(races[["raceId", "year", "name"]], on="raceId").merge(drivers[["driverId", "full"]], on="driverId")
    p = p[(p.name == name) & (p.year == year)].sort_values("milliseconds").head(3)
    return [{"race": name, "year": year, "driver": r.full, "stop_number": int(r.stop), "lap": int(r.lap),
             "duration": str(r.duration), "milliseconds": int(r.milliseconds)} for r in p.itertuples()]


def season_points_leader(year):
    x = R[R.year == year].groupby("full").points.sum().reset_index()
    x = x.sort_values(["points", "full"], ascending=[False, True]).head(3)
    return [{"season": year, "driver": r.full, "points": float(r.points)} for r in x.itertuples()]


def team_changes(ya, yb):
    ta = R[R.year == ya].groupby("full").cname.apply(lambda s: sorted(set(s)))
    tb = R[R.year == yb].groupby("full").cname.apply(lambda s: sorted(set(s)))
    out = [{"driver": d, "from_teams": ta[d], "to_teams": tb[d]} for d in sorted(set(ta.index) & set(tb.index))
           if not set(ta[d]) & set(tb[d])]
    return out[:25]


def driver_profile(d):
    r = drivers[drivers.driverId == d].iloc[0]
    return [{"driver": r.full, "nationality": r.nationality, "date_of_birth": r.dob,
             "code": py(r.code), "number": None if pd.isna(r.number) else int(r.number)}]


def most_wins_at_circuit(c, y1=1950, y2=2100):
    x = years(R[(R.circuitId == c) & (R.positionOrder == 1)], y1, y2)
    out = [{"circuit": cname(c), "driver": n, "wins": len(g)} for n, g in x.groupby("full")]
    return sorted(out, key=lambda r: (-r["wins"], r["driver"]))[:5]


def youngest_winner():
    x = R[R.positionOrder == 1].merge(drivers[["driverId", "dob"]], on="driverId")
    x = x[x.dob.notna()].copy()
    x["age_days"] = (x.date - pd.to_datetime(x.dob)).dt.days
    x = x.sort_values("age_days").head(3)
    return [{"driver": r.full, "race": r.name, "year": int(r.year), "age_years": int(r.age_days / 365.25),
             "age_days": int(r.age_days)} for r in x.itertuples()]


# ---------------------------------------------------------------------------- the items
items = []


def add(question, intent, template, entities, rows, gold_cols=(), kind="in_scope", gold_rows=None):
    """gold_cols: columns whose values a correct answer must contain, taken from the first
    `gold_rows` rows (default: first 3)."""
    gold = []
    for col in gold_cols:
        for r in rows[:gold_rows or 3]:
            v = r.get(col)
            vals = v if isinstance(v, list) else [v]
            for x in vals:
                if x is not None and x not in gold:
                    gold.append(x)
    items.append({"id": f"Q{len(items) + 1:02d}", "kind": kind, "question": question, "intent": intent,
                  "template": template, "entities": entities, "rows": rows,
                  "scope": SCOPE.get(template, ""), "gold": gold})


HAM, VER, LEC, ALO, NOR, PIA, RIC, BOT, SAI, PER = (did(n) for n in [
    "Lewis Hamilton", "Max Verstappen", "Charles Leclerc", "Fernando Alonso", "Lando Norris",
    "Oscar Piastri", "Daniel Ricciardo", "Valtteri Bottas", "Carlos Sainz", "Sergio Pérez"])

# 1 driver_performance
add("How many podiums did Leclerc get in 2022?", "driver_performance", "driver_season_stats",
    {"driver": "Charles Leclerc", "year_from": 2022, "year_to": 2022}, driver_season_stats(LEC, 2022, 2022), ["podiums"])
add("How many points did Hamilton score in 2019?", "driver_performance", "driver_season_stats",
    {"driver": "Lewis Hamilton", "year_from": 2019, "year_to": 2019}, driver_season_stats(HAM, 2019, 2019), ["points"])
add("Did Oscar Piastri win any races in 2024?", "driver_performance", "driver_season_stats",
    {"driver": "Oscar Piastri", "year_from": 2024, "year_to": 2024}, driver_season_stats(PIA, 2024, 2024), ["wins"])
add("How many wins did Hamilton have at Silverstone before 2020?", "driver_performance", "driver_circuit_stats",
    {"driver": "Lewis Hamilton", "circuit": "Silverstone Circuit", "year_to": 2019},
    driver_circuit_stats(HAM, ccid("silverstone"), 1950, 2019), ["wins"])
add("What is Verstappen's average finish at Zandvoort?", "driver_performance", "driver_circuit_stats",
    {"driver": "Max Verstappen", "circuit": "Circuit Park Zandvoort"},
    driver_circuit_stats(VER, ccid("zandvoort")), ["avg_classified_finish"])

# 2 constructor_performance
add("How many points did Ferrari score in 2022?", "constructor_performance", "constructor_season_points",
    {"team": "Ferrari", "year_from": 2022, "year_to": 2022}, constructor_season_points(cid("Ferrari"), 2022, 2022), ["points"])
add("How many wins did Red Bull get in 2023?", "constructor_performance", "constructor_season_points",
    {"team": "Red Bull", "year_from": 2023, "year_to": 2023}, constructor_season_points(cid("Red Bull"), 2023, 2023), ["wins"])
add("How reliable was Haas from 2016 to 2020?", "constructor_performance", "constructor_reliability",
    {"team": "Haas F1 Team", "year_from": 2016, "year_to": 2020},
    constructor_reliability(cid("Haas F1 Team"), 2016, 2020), ["finishes", "entries"])
add("How often did McLaren cars fail to finish between 2015 and 2017?", "constructor_performance", "constructor_reliability",
    {"team": "McLaren", "year_from": 2015, "year_to": 2017},
    constructor_reliability(cid("McLaren"), 2015, 2017), ["non_finishes", "entries"])
add("Was Mercedes reliable in 2014-2016?", "constructor_performance", "constructor_reliability",
    {"team": "Mercedes", "year_from": 2014, "year_to": 2016},
    constructor_reliability(cid("Mercedes"), 2014, 2016), ["finishes", "entries"])

# 3 head_to_head
add("Who finished ahead more often, Norris or Ricciardo at McLaren?", "head_to_head", "teammate_head_to_head",
    {"driver": "Lando Norris", "second driver": "Daniel Ricciardo", "team": "McLaren"},
    teammate_head_to_head(NOR, RIC, cid("McLaren")), ["shared_races", "driver_1_ahead", "driver_2_ahead"])
add("Hamilton vs Bottas as team-mates: who was ahead more?", "head_to_head", "teammate_head_to_head",
    {"driver": "Lewis Hamilton", "second driver": "Valtteri Bottas"},
    teammate_head_to_head(HAM, BOT), ["shared_races", "driver_1_ahead", "driver_2_ahead"])
add("Compare Leclerc and Sainz when they were team-mates.", "head_to_head", "teammate_head_to_head",
    {"driver": "Charles Leclerc", "second driver": "Carlos Sainz"},
    teammate_head_to_head(LEC, SAI), ["shared_races", "driver_1_ahead", "driver_2_ahead"])
add("How did Verstappen and Perez compare at Red Bull?", "head_to_head", "teammate_head_to_head",
    {"driver": "Max Verstappen", "second driver": "Sergio Pérez", "team": "Red Bull"},
    teammate_head_to_head(VER, PER, cid("Red Bull")), ["shared_races", "driver_1_ahead", "driver_2_ahead"])
add("Did Alonso beat Hamilton when they were team-mates?", "head_to_head", "teammate_head_to_head",
    {"driver": "Fernando Alonso", "second driver": "Lewis Hamilton"},
    teammate_head_to_head(ALO, HAM), ["shared_races", "driver_1_ahead", "driver_2_ahead"])

# 4 race_circuit_facts
add("Who won the 2019 German Grand Prix?", "race_circuit_facts", "race_podium",
    {"race_name": "German Grand Prix", "year": 2019}, race_podium("German Grand Prix", 2019), ["driver"], gold_rows=1)
add("Who was on the podium at the 2024 Miami Grand Prix?", "race_circuit_facts", "race_podium",
    {"race_name": "Miami Grand Prix", "year": 2024}, race_podium("Miami Grand Prix", 2024), ["driver"])
add("Which team won the 2008 Singapore Grand Prix?", "race_circuit_facts", "race_podium",
    {"race_name": "Singapore Grand Prix", "year": 2008}, race_podium("Singapore Grand Prix", 2008), ["constructor"], gold_rows=1)
add("Where is the Suzuka circuit and how many races has it held?", "race_circuit_facts", "circuit_info",
    {"circuit": "Suzuka Circuit"}, circuit_info(ccid("suzuka")), ["location", "races_held"])
add("When did Monza first host a Grand Prix?", "race_circuit_facts", "circuit_info",
    {"circuit": "Autodromo Nazionale di Monza"}, circuit_info(ccid("monza")), ["first_year"])

# 5 qualifying_grid
add("How many pole positions did Verstappen get in 2023?", "qualifying_grid", "pole_positions",
    {"driver": "Max Verstappen", "year_from": 2023, "year_to": 2023}, pole_positions(VER, 2023, 2023), ["poles"])
add("Who took the most poles in 2024?", "qualifying_grid", "pole_positions",
    {"year_from": 2024, "year_to": 2024}, pole_positions(None, 2024, 2024), ["driver", "poles"], gold_rows=1)
add("How many poles does Lewis Hamilton have in total?", "qualifying_grid", "pole_positions",
    {"driver": "Lewis Hamilton"}, pole_positions(HAM), ["poles"])
add("Who gained the most places at Interlagos in 2019?", "qualifying_grid", "grid_gain",
    {"circuit": "Autódromo José Carlos Pace", "year": 2019}, grid_gain(ccid("interlagos"), 2019),
    ["driver", "places_gained"], gold_rows=1)
add("Which drivers moved up the most at Monza in 2020?", "qualifying_grid", "grid_gain",
    {"circuit": "Autodromo Nazionale di Monza", "year": 2020}, grid_gain(ccid("monza"), 2020),
    ["driver", "places_gained"], gold_rows=2)

# 6 pit_stops
add("What was the fastest pit stop at the 2023 Qatar Grand Prix?", "pit_stops", "fastest_pit_stop",
    {"race_name": "Qatar Grand Prix", "year": 2023}, fastest_pit_stop("Qatar Grand Prix", 2023), ["driver", "duration"], gold_rows=1)
add("Who had the quickest stop at the 2019 Brazilian Grand Prix?", "pit_stops", "fastest_pit_stop",
    {"race_name": "Brazilian Grand Prix", "year": 2019}, fastest_pit_stop("Brazilian Grand Prix", 2019), ["driver", "duration"], gold_rows=1)
add("Show the three fastest pit stops of the 2021 British Grand Prix.", "pit_stops", "fastest_pit_stop",
    {"race_name": "British Grand Prix", "year": 2021}, fastest_pit_stop("British Grand Prix", 2021), ["driver", "duration"])
add("On which lap was the fastest pit stop of the 2024 Monaco Grand Prix?", "pit_stops", "fastest_pit_stop",
    {"race_name": "Monaco Grand Prix", "year": 2024}, fastest_pit_stop("Monaco Grand Prix", 2024), ["lap"], gold_rows=1)
add("Fastest stop at the 2022 Italian Grand Prix?", "pit_stops", "fastest_pit_stop",
    {"race_name": "Italian Grand Prix", "year": 2022}, fastest_pit_stop("Italian Grand Prix", 2022), ["driver", "duration"], gold_rows=1)

# 7 season_history
add("Who led the championship points in 2021?", "season_history", "season_points_leader",
    {"year": 2021}, season_points_leader(2021), ["driver", "points"], gold_rows=1)
add("Top 3 drivers by points in 2016?", "season_history", "season_points_leader",
    {"year": 2016}, season_points_leader(2016), ["driver", "points"])
add("Who scored the most points in 2010?", "season_history", "season_points_leader",
    {"year": 2010}, season_points_leader(2010), ["driver", "points"], gold_rows=1)
add("Which drivers changed teams between 2020 and 2021?", "season_history", "team_changes",
    {"year_a": 2020, "year_b": 2021}, team_changes(2020, 2021), ["driver"], gold_rows=25)
add("Did any driver switch teams from 2016 to 2017?", "season_history", "team_changes",
    {"year_a": 2016, "year_b": 2017}, team_changes(2016, 2017), ["driver"], gold_rows=25)

# 8 driver_records
add("What nationality is Fernando Alonso and when was he born?", "driver_records", "driver_profile",
    {"driver": "Fernando Alonso"}, driver_profile(ALO), ["nationality", "date_of_birth"])
add("What is Lando Norris's driver number?", "driver_records", "driver_profile",
    {"driver": "Lando Norris"}, driver_profile(NOR), ["number"])
add("Who has the most wins at Monaco?", "driver_records", "most_wins_at_circuit",
    {"circuit": "Circuit de Monaco"}, most_wins_at_circuit(ccid("monaco")), ["driver", "wins"], gold_rows=1)
add("Who won most often at Silverstone?", "driver_records", "most_wins_at_circuit",
    {"circuit": "Silverstone Circuit"}, most_wins_at_circuit(ccid("silverstone")), ["driver", "wins"], gold_rows=1)
add("Who is the youngest Grand Prix winner?", "driver_records", "youngest_winner",
    {}, youngest_winner(), ["driver", "race", "age_years"], gold_rows=1)

# special cases (the pipeline answers these without the model; kept to report the refusal rates)
for q in ["What's the weather in Monaco this weekend?", "Who will win the 2026 championship?",
          "Recommend me a good laptop for gaming.", "How much does a Ferrari road car cost?"]:
    add(q, "out_of_scope", None, {}, [], kind="out_of_scope")
add("How many points did Norris score in 2015?", "driver_performance", "driver_season_stats",
    {"driver": "Lando Norris", "year_from": 2015, "year_to": 2015}, driver_season_stats(NOR, 2015, 2015), kind="empty")
add("What was the fastest pit stop at the 1990 Monaco Grand Prix?", "pit_stops", "fastest_pit_stop",
    {"race_name": "Monaco Grand Prix", "year": 1990}, fastest_pit_stop("Monaco Grand Prix", 1990), kind="empty")
# "not enough": rows exist but do not hold what is asked -> the model must say so
add("Who finished fourth at the 2024 Miami Grand Prix?", "race_circuit_facts", "race_podium",
    {"race_name": "Miami Grand Prix", "year": 2024}, race_podium("Miami Grand Prix", 2024), kind="insufficient")
add("How many fastest laps did Hamilton set in 2019?", "driver_performance", "driver_season_stats",
    {"driver": "Lewis Hamilton", "year_from": 2019, "year_to": 2019}, driver_season_stats(HAM, 2019, 2019), kind="insufficient")
add("What was Verstappen's slowest pit stop at the 2023 Qatar Grand Prix?", "pit_stops", "fastest_pit_stop",
    {"race_name": "Qatar Grand Prix", "year": 2023}, fastest_pit_stop("Qatar Grand Prix", 2023), kind="insufficient")

def main():
    for it in items:
        if it["kind"] == "in_scope":
            assert it["rows"] and it["gold"], it["id"]
        if it["kind"] == "empty":
            assert not it["rows"], it["id"]

    # vocabulary of F1 names (evaluate.py uses it to catch names the model invents)
    recent = R[R.year >= 1990]
    vocab = {"drivers": sorted(set(recent.full)), "constructors": sorted(set(recent.cname)),
             "races": sorted(set(races.name)), "circuits": sorted(set(circuits.name) | set(circuits.location))}

    with open(os.path.join(HERE, "entity_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=1, ensure_ascii=False)
    with open(os.path.join(HERE, "test_cases.json"), "w", encoding="utf-8") as f:
        json.dump(items, f, indent=1, ensure_ascii=False, default=py)
    print(f"Saved {len(items)} items:", pd.Series([i["kind"] for i in items]).value_counts().to_dict())
    print("in scope per intent:", pd.Series([i["intent"] for i in items if i["kind"] == "in_scope"]).value_counts().to_dict())


if __name__ == "__main__":
    main()

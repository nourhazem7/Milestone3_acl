# Intent specification v1 (Milestone 3)

This file is the contract between the parts of the system. **Team A** (intent classification and entity extraction, session cache) builds classifiers that output these intent names and this entity format. **Team B** (retrieval and LLM layer) receives exactly these names and entities. The templates for every intent are in `src/retrieval/templates.py`.

Status: **proposal, to be approved by the whole team.** If an intent changes, update this file, `templates.py` and the labelled question sets together.

---

## 1. The 13 intents

The brief needs at least 10 intents, with at least one in each of its 7 rows, plus an out-of-scope intent and a podium-prediction intent. We use **11 retrieval intents + out-of-scope + podium prediction = 13**. That covers both ways of reading the brief's count, with a margin.

| # | Intent | Brief's row | Entities needed | Template(s) | Multi-hop | New vs M2 queries |
|---|---|---|---|---|---|---|
| 1 | `driver_season_stats` | Driver performance | driver (+ optional season or range) | `driver_season_stats` | **Yes** (Result→Race→Season) | No (close to Q1) |
| 2 | `driver_circuit_record` | Driver performance | driver + circuit (+ optional range) | `driver_circuit_record` | **Yes** (Result→Race→Circuit, Race→Season) | No (close to Q4) |
| 3 | `constructor_season_stats` | Constructor performance | constructor (+ optional season or range) | `constructor_season_stats` | **Yes** (Result→Race→Season) | **Yes** |
| 4 | `constructor_reliability` | Constructor performance | constructor (+ optional range) | `constructor_reliability` | **Yes** (Result→Race→Season) | No (Q2) |
| 5 | `teammate_head_to_head` | Head-to-head | two drivers (+ optional range) | `teammate_head_to_head` | **Yes** | No (Q3) |
| 6 | `race_result` | Race and circuit facts | race (Grand Prix name + year) | `race_result` | No | **Yes** |
| 7 | `circuit_info` | Race and circuit facts | circuit (+ optional range) | `circuit_info` | **Yes** (Circuit←Race→Season) | **Yes** |
| 8 | `qualifying` | Qualifying and grid | driver (+ optional range) **or** race | `qualifying_driver`, `qualifying_race` | **Yes** for the driver template | **Yes** |
| 9 | `grid_gains` | Qualifying and grid | race | `grid_gains` | No | **Yes** |
| 10 | `pit_stop_stats` | Pit stops and strategy | race | `pit_stop_stats` | No | **Yes** |
| 11 | `season_overview` | Season and history | one season | `season_overview` | **Yes** (Season←Race←Result→Driver) | **Yes** |
| 12 | `podium_prediction` | (required extra) | driver + race (+ any feature values given) | prediction module + `prerace_*` templates | | |
| 13 | `out_of_scope` | (required extra) | none | none: fixed refusal | | |

**Brief requirements check:**

- All 7 rows covered.
- 7 intents cross two or more hops (the brief needs 3).
- Intents 2 and 5 take two entities (the brief needs 2).
- 7 of the 11 are new compared with the Milestone 2 queries (the brief needs 6).

---

## 2. Four different questions per intent

The brief says each intent must handle **4 different questions, not 4 paraphrases**. Each line below asks for a different thing, and the matching template returns a column that answers it. These are *examples for the spec*. The classifier's example phrasings and the labelled test set must be written separately and worded differently, as the brief requires.

**1. `driver_season_stats`.** Columns: Entries, Points, Wins, Podiums, Best_Finish.
- How many podiums did Leclerc get in 2022? *(podiums, one season)*
- How many points did Norris score in 2021? *(points)*
- How many races has Alonso won in his career? *(wins, no year means whole dataset)*
- What was Russell's best finish in 2019? *(best finish)*

**2. `driver_circuit_record`.** Columns: Starts, Wins, Podiums, Avg_Finish, Best_Finish.
- How many wins did Hamilton have at Silverstone before 2020? *(wins, year limit)*
- What is Alonso's average finish at Monaco? *(average finish)*
- How many podiums has Leclerc scored at Monza? *(podiums)*
- How many times has Verstappen started at Spa? *(starts)*

**3. `constructor_season_stats`.** Columns: Races, Entries, Points, Wins, Podiums.
- How many points did Ferrari score in 2019? *(points)*
- How many wins did Red Bull get between 2010 and 2013? *(wins, range)*
- How many podiums did McLaren have in 2024? *(podiums)*
- In how many races did Williams compete in 2020? *(races)*

**4. `constructor_reliability`.** Columns: Entries, Classified, Reliability.
- How reliable was Williams between 2014 and 2021? *(reliability share)*
- How many classified finishes did Ferrari have in 2022? *(classified count)*
- What share of Haas's race entries ended classified in 2018? *(one season)*
- How many race entries did Mercedes have from 2014 to 2021? *(entries)*

**5. `teammate_head_to_head`.** Columns: Constructor, Shared_Races, Driver_1_Ahead, Driver_2_Ahead.
- Who finished ahead more often, Norris or Ricciardo? *(ahead counts)*
- How many races did Hamilton and Nico Rosberg share as teammates? *(shared races)*
- At which team were Hamilton and Bottas teammates? *(constructor)*
- How did Leclerc compare with Sainz in 2022? *(range limit)*

**6. `race_result`.** Columns: Position, Driver, Constructor, Grid, Points, Status, Time.
- Who won the 2019 German Grand Prix? *(top_n = 1)*
- Who finished on the podium at the 2021 Abu Dhabi Grand Prix? *(top_n = 3)*
- Who finished in the top 10 of the 2023 Monaco Grand Prix? *(top_n = 10)*
- What was the winning time of the 2020 British Grand Prix? *(time)*

**7. `circuit_info`.** Columns: Location, Country, Races_Held, First_Season, Last_Season, Grand_Prix_Names.
- Where is Suzuka? *(location, country)*
- How many Grand Prix has Monza hosted? *(races held)*
- When was the first Grand Prix at Silverstone? *(first season)*
- How many races were held at Spa between 2000 and 2010? *(range)*

**8. `qualifying`.** Driver template: Qualifying_Sessions, Poles, Q3_Appearances, Best_Qualifying. Race template: qualifying order with Q1/Q2/Q3 times.
- How many poles did Verstappen get in 2023? *(driver: poles)*
- How many times did Alonso reach Q3 in 2015? *(driver: Q3 appearances)*
- Who qualified on pole for the 2021 Italian Grand Prix? *(race: top_n = 1)*
- What was the top 5 in qualifying for the 2023 Belgian Grand Prix? *(race: top_n = 5)*

**9. `grid_gains`.** Columns: Grid, Finish, Places_Gained.
- Which driver gained the most places from the grid at Monza in 2021? *(top_n = 1)*
- Who were the five biggest climbers in the 2016 Brazilian Grand Prix? *(top_n = 5)*
- How many places did the best climber gain at the 2023 Canadian Grand Prix? *(places gained)*
- From which grid slot did the biggest gainer start in the 2019 German Grand Prix? *(grid)*

**10. `pit_stop_stats`.** Columns: Total_Stops, Avg_Stops_Per_Driver, Driver, Stops, Fastest_Stop_s.
- What was the fastest pit stop at the 2023 Qatar Grand Prix? *(fastest, top_n = 1)*
- How many pit stops were made in total at the 2021 Hungarian Grand Prix? *(total)*
- On average, how many stops did each driver make in the 2019 Monaco Grand Prix? *(average)*
- How many stops did Hamilton make at the 2021 Abu Dhabi Grand Prix? *(one driver's row: use top_n = 25 so every driver is returned)*

**11. `season_overview`.** Columns: Races, Drivers, Driver, Points, Wins.
- Who scored the most points in 2016? *(points leader, top_n = 1)*
- How many races were there in 2021? *(races)*
- How many drivers took part in 2010? *(drivers)*
- Who were the top 5 points scorers in 2008? *(top_n = 5)*

**12. `podium_prediction`.** Routes to the prediction view.
- Predict Norris at the 2024 Miami Grand Prix.
- Will Leclerc finish on the podium at the 2024 Monaco Grand Prix starting from pole?
- What are Piastri's podium chances at the 2024 Italian Grand Prix?
- Predict Verstappen from grid 10 at the 2023 Belgian Grand Prix.

**13. `out_of_scope`.** Fixed refusal, no retrieval, no trace. Two kinds:
- *Not Formula 1:* "What's the weather in Cairo tomorrow?", "Recommend a good movie."
- *Formula 1, but not in the knowledge graph:*
  - lap-by-lap times ("What was Verstappen's time on lap 20 of the 2021 Dutch Grand Prix?");
  - sprint races ("Who won the 2023 São Paulo sprint?");
  - salaries and contracts;
  - car technical specifications;
  - future seasons ("Who will win the 2026 championship?").

---

## 3. Shared entity format

Entity extraction returns one dictionary. Every value is an **ID from the graph** or a year, never the user's raw text.

```python
{
    "driver_id": 1,          # Driver.driverId
    "driver_id_2": None,     # second driver (head-to-head only)
    "constructor_id": None,  # Constructor.constructorId
    "circuit_id": None,      # Circuit.circuitId
    "race_id": None,         # Race.raceId, resolved from Grand Prix name + year
    "year": None,            # single season (season_overview)
    "year_from": None,       # range start; one season -> year_from = year_to
    "year_to": None,         # range end
    "top_n": None,           # list length when the user asks for "top 5" etc.
}
```

**Rules:**

- **No year mentioned:** leave both range values empty. `build_params()` fills the whole dataset (1950–2024).
- **"Before 2020"** sets `year_to = 2019`. **"Since 2015"** sets `year_from = 2015`. **"Between 2014 and 2021"** includes both ends.
- **Race = Grand Prix name + year.** That pair is unique in the data (checked: 0 duplicates). Circuit + year is **not** unique: in 2020, Silverstone, Bahrain and Austria each held two races. When the user gives a circuit and a year that matches two races, **ask which Grand Prix they mean**.
- **Missing required entity** (see "Entities needed"): ask the user. `build_params()` raises an error naming the missing slot.
- **Ambiguous name:** ask the user, never guess. Surnames shared by several drivers include Schumacher (Michael, Ralf, Mick), Verstappen (Max, Jos), Hill (Damon, Graham, Phil), Rosberg (Nico, Keke) and Hamilton (Lewis, Duncan).
- **Aliases** map to IDs: "redbull" / "red bull racing" → Red Bull (9); "mercedes amg" → Mercedes (131); a circuit's city ("Monte Carlo", "Spa") → its circuit.

**Follow-ups (session cache):**

- A message that names no new intent keeps the cached intent.
- A new message replaces **only the slots it names**:
  - "And in 2020?" keeps the driver or team and replaces the season.
  - "What about Norris?" keeps the season and replaces the driver.
- An out-of-scope message does **not** clear the cache.

---

## 4. Data coverage (answers outside these ranges return "no data")

| Data | Years in the graph |
|---|---|
| Races and results | 1950–2024 |
| Qualifying | 1994–2024 (Q3 only since 2006) |
| Pit stops | 2011–2024 |
| Podium model (prediction) | 1990–2024 |

**Points are Grand Prix points only:** the graph has no sprint results and no standings. Leclerc's 2022 total is therefore 291 in the graph, not the official 308. The answer's scope line must say this.

---

## 5. Templates and how they were checked

- Every template is in `src/retrieval/templates.py`. Each is parameterised (no user text in Cypher) and ends with `LIMIT` or an aggregation.
- Each groups by a real node, so "nothing found" returns **zero rows**, which the app turns into "the knowledge graph has no data for that question", without calling the LLM.
- `race_result` also has a `graph_cypher` that returns nodes and relationships, so the interface can draw the subgraph. The other list-style templates (`qualifying_race`, `grid_gains`, `pit_stop_stats`) still need one.
- `prerace_driver_at_circuit` and `prerace_constructor_reliability` supply the prediction explainer's graph facts, using only races **strictly before** the scored race.

**Checking:** `eval/template_examples.json` holds one example per template, with the answer computed independently in pandas from the raw CSVs. Run `python eval/check_templates.py` against your Neo4j. It reports OK or the exact mismatch for each template.

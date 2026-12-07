"""
retrieval/templates.py - Milestone 3, Section 2: parameterised Cypher templates.

* Schema is exactly the Milestone 2 one (see create_kg.py). Nothing is renamed.
* The LLM never writes Cypher. Entities are resolved to IDs/names by the entity
  extractor, then passed as PARAMETERS. User text is never concatenated.
* Every template returns named columns and ends with LIMIT or an aggregation.
* Year filters are always year_from/year_to (inclusive). The extractor turns
  "in 2019" into 2019..2019 and "before 2020" into 1950..2019.
* before_date (ISO string) is the strict leakage guard for the prediction path:
  only races with Race.date < before_date are used.

Run `python -m retrieval.templates` next to config.txt for a live smoke test.
"""

from neo4j.time import Date, DateTime, Time, Duration

DEFAULTS = {
    "year_from": 1950,
    "year_to": 2100,
    "before_date": None,
    "constructor_id": None,
    "driver_id": None,
    "race_name": None,
}

# Reusable fragments (static text only, no user input ever goes in here).
_YEARS = "ra.year >= $year_from AND ra.year <= $year_to"
_BEFORE = "($before_date IS NULL OR ra.date < date($before_date))"
_NAME = "{x}.forename + ' ' + {x}.surname"

TEMPLATES = {
    # ------------------------------------------------------------ driver_performance
    "driver_season_stats": {
        "intent": "driver_performance",
        "required": ["driver_id"],
        "optional": ["year_from", "year_to", "before_date"],
        "cypher": f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)
      -[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {_YEARS} AND {_BEFORE}
RETURN {_NAME.format(x='d')} AS driver,
       $year_from AS year_from, $year_to AS year_to,
       count(r) AS races,
       sum(r.points) AS points,
       sum(CASE WHEN r.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums
LIMIT 1""",
    },
    "driver_circuit_stats": {
        "intent": "driver_performance",
        "required": ["driver_id", "circuit_id"],
        "optional": ["year_from", "year_to", "before_date"],
        "cypher": f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)
      -[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuit_id}})
WHERE {_YEARS} AND {_BEFORE}
RETURN {_NAME.format(x='d')} AS driver, c.circuit_name AS circuit,
       count(r) AS starts,
       sum(CASE WHEN r.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       avg(r.position) AS avg_classified_finish,
       min(r.positionOrder) AS best_finish
LIMIT 1""",
    },
    # ------------------------------------------------------- constructor_performance
    "constructor_season_points": {
        "intent": "constructor_performance",
        "required": ["constructor_id"],
        "optional": ["year_from", "year_to", "before_date"],
        "cypher": f"""
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(r:Result)
      -[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {_YEARS} AND {_BEFORE}
RETURN c.constructor_name AS constructor, s.year AS season,
       sum(r.points) AS points,
       sum(CASE WHEN r.positionOrder = 1 THEN 1 ELSE 0 END) AS wins
ORDER BY season
LIMIT 80""",
    },
    "constructor_reliability": {
        "intent": "constructor_performance",
        "required": ["constructor_id"],
        "optional": ["year_from", "year_to", "before_date"],
        # Reliability = share of entries whose status is not 'Finished' or '+N Laps'.
        # Includes accidents and disqualifications (the graph has no cause category).
        "cypher": f"""
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(r:Result)
      -[:FOR_RACE]->(ra:Race), (r)-[:HAS_STATUS]->(st:Status)
WHERE {_YEARS} AND {_BEFORE}
RETURN c.constructor_name AS constructor,
       $year_from AS year_from, $year_to AS year_to,
       count(r) AS entries,
       sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+'
                THEN 1 ELSE 0 END) AS finishes,
       sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+'
                THEN 0 ELSE 1 END) AS non_finishes,
       toFloat(round(1000.0 * sum(CASE WHEN st.status = 'Finished'
                OR st.status STARTS WITH '+' THEN 0 ELSE 1 END) / count(r))) / 10
           AS non_finish_pct
LIMIT 1""",
    },
    # ------------------------------------------------------------------ head_to_head
    "teammate_head_to_head": {
        "intent": "head_to_head",
        "required": ["driver_id", "driver_id_2"],
        "optional": ["constructor_id", "year_from", "year_to", "before_date"],
        "cypher": f"""
MATCH (d1:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(ra:Race),
      (r1)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(r2:Result)
      -[:FOR_RACE]->(ra),
      (r2)-[:BY_DRIVER]->(d2:Driver {{driverId: $driver_id_2}})
WHERE {_YEARS} AND {_BEFORE}
  AND ($constructor_id IS NULL OR c.constructorId = $constructor_id)
RETURN {_NAME.format(x='d1')} AS driver_1, {_NAME.format(x='d2')} AS driver_2,
       c.constructor_name AS constructor,
       count(ra) AS shared_races,
       sum(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 ELSE 0 END) AS driver_1_ahead,
       sum(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 ELSE 0 END) AS driver_2_ahead
ORDER BY shared_races DESC
LIMIT 10""",
    },
    # ------------------------------------------------------------ race_circuit_facts
    "race_podium": {
        "intent": "race_circuit_facts",
        "required": ["race_name", "year"],
        "optional": [],
        "cypher": f"""
MATCH (ra:Race {{name: $race_name, year: $year}})<-[:FOR_RACE]-(r:Result)
      -[:BY_DRIVER]->(d:Driver), (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.positionOrder <= 3
RETURN ra.name AS race, ra.year AS year, ra.date AS date,
       r.positionOrder AS position, {_NAME.format(x='d')} AS driver,
       c.constructor_name AS constructor
ORDER BY position
LIMIT 3""",
    },
    "circuit_info": {
        "intent": "race_circuit_facts",
        "required": ["circuit_id"],
        "optional": ["year_from", "year_to"],
        "cypher": """
MATCH (c:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(ra:Race)
WHERE ra.year >= $year_from AND ra.year <= $year_to
RETURN c.circuit_name AS circuit, c.circuit_loc AS location,
       c.circuit_country AS country,
       count(ra) AS races_held, min(ra.year) AS first_year, max(ra.year) AS last_year
LIMIT 1""",
    },
    # ------------------------------------------------------------- qualifying_grid
    "pole_positions": {  # driver optional: without it, returns the top 5 pole-sitters
        "intent": "qualifying_grid",
        "required": [],
        "optional": ["driver_id", "year_from", "year_to", "before_date"],
        "cypher": f"""
MATCH (q:Qualifying {{position: 1}})-[:FOR_RACE]->(ra:Race),
      (q)-[:BY_DRIVER]->(d:Driver)
WHERE {_YEARS} AND {_BEFORE}
  AND ($driver_id IS NULL OR d.driverId = $driver_id)
RETURN {_NAME.format(x='d')} AS driver, count(q) AS poles,
       min(ra.year) AS first_year, max(ra.year) AS last_year
ORDER BY poles DESC
LIMIT 5""",
    },
    "grid_gain": {
        "intent": "qualifying_grid",
        "required": ["circuit_id", "year"],
        "optional": [],
        # grid 0 = pit-lane start, position NULL = not classified: both excluded.
        "cypher": f"""
MATCH (ra:Race {{year: $year}})-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuit_id}})
MATCH (r:Result)-[:FOR_RACE]->(ra), (r)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid > 0 AND r.position IS NOT NULL
RETURN ra.name AS race, ra.year AS year, {_NAME.format(x='d')} AS driver,
       r.grid AS grid, r.position AS finish, r.grid - r.position AS places_gained
ORDER BY places_gained DESC
LIMIT 5""",
    },
    "q3_appearances": {
        "intent": "qualifying_grid",
        "required": ["driver_id"],
        "optional": ["year_from", "year_to", "before_date"],
        "cypher": f"""
MATCH (q:Qualifying)-[:FOR_RACE]->(ra:Race),
      (q)-[:BY_DRIVER]->(d:Driver {{driverId: $driver_id}})
WHERE q.q3 IS NOT NULL AND {_YEARS} AND {_BEFORE}
RETURN {_NAME.format(x='d')} AS driver, count(q) AS q3_appearances
LIMIT 1""",
    },
    # ------------------------------------------------------------------- pit_stops
    "fastest_pit_stop": {
        "intent": "pit_stops",
        "required": ["race_name", "year"],
        "optional": [],
        "cypher": f"""
MATCH (ra:Race {{name: $race_name, year: $year}})<-[:FOR_RACE]-(p:PitStop)
      -[:BY_DRIVER]->(d:Driver)
RETURN ra.name AS race, ra.year AS year, {_NAME.format(x='d')} AS driver,
       p.stop AS stop_number, p.lap AS lap, p.duration AS duration,
       p.milliseconds AS milliseconds
ORDER BY p.milliseconds ASC
LIMIT 3""",
    },
    "avg_pit_stops": {  # race_name optional: without it, averages over the whole season
        "intent": "pit_stops",
        "required": ["year"],
        "optional": ["race_name"],
        "cypher": """
MATCH (ra:Race)<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE ra.year = $year AND ($race_name IS NULL OR ra.name = $race_name)
WITH ra, d, count(p) AS stops
RETURN ra.year AS year, count(DISTINCT ra) AS races, count(DISTINCT d) AS drivers,
       toFloat(round(100.0 * avg(stops))) / 100 AS avg_stops_per_driver_per_race
LIMIT 1""",
    },
    # -------------------------------------------------------------- season_history
    "season_points_leader": {
        "intent": "season_history",
        "required": ["year"],
        "optional": [],
        # Sum of race points per driver; official tables with dropped scores can differ.
        "cypher": f"""
MATCH (s:Season {{year: $year}})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)
      -[:BY_DRIVER]->(d:Driver)
RETURN s.year AS season, {_NAME.format(x='d')} AS driver, sum(r.points) AS points
ORDER BY points DESC
LIMIT 3""",
    },
    "drivers_in_season": {
        "intent": "season_history",
        "required": ["year"],
        "optional": [],
        "cypher": """
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)
      -[:BY_DRIVER]->(d:Driver)
RETURN s.year AS season, count(DISTINCT d) AS driver_count,
       collect(DISTINCT d.surname)[..40] AS drivers
LIMIT 1""",
    },
    "team_changes": {
        "intent": "season_history",
        "required": ["year_a", "year_b"],
        "optional": [],
        # "Changed team" = drivers in both seasons with no constructor in common.
        # Renamed teams (Racing Point -> Aston Martin) have different IDs: false positives.
        "cypher": f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(:Race {{year: $year_a}}),
      (r1)-[:FOR_CONSTRUCTOR]->(c1:Constructor)
WITH d, collect(DISTINCT c1) AS teams_a
MATCH (d)<-[:BY_DRIVER]-(r2:Result)-[:FOR_RACE]->(:Race {{year: $year_b}}),
      (r2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WITH d, teams_a, collect(DISTINCT c2) AS teams_b
WHERE none(x IN teams_b WHERE x IN teams_a)
RETURN {_NAME.format(x='d')} AS driver,
       [x IN teams_a | x.constructor_name] AS from_teams,
       [x IN teams_b | x.constructor_name] AS to_teams
ORDER BY driver
LIMIT 25""",
    },
    # -------------------------------------------------------------- driver_records
    "driver_profile": {
        "intent": "driver_records",
        "required": ["driver_id"],
        "optional": [],
        "cypher": f"""
MATCH (d:Driver {{driverId: $driver_id}})
RETURN {_NAME.format(x='d')} AS driver, d.nationality AS nationality,
       d.dob AS date_of_birth, d.code AS code, d.number AS number
LIMIT 1""",
    },
    "most_wins_at_circuit": {
        "intent": "driver_records",
        "required": ["circuit_id"],
        "optional": ["year_from", "year_to", "before_date"],
        "cypher": f"""
MATCH (c:Circuit {{circuitId: $circuit_id}})<-[:AT_CIRCUIT]-(ra:Race)
      <-[:FOR_RACE]-(r:Result {{positionOrder: 1}})-[:BY_DRIVER]->(d:Driver)
WHERE {_YEARS} AND {_BEFORE}
RETURN c.circuit_name AS circuit, {_NAME.format(x='d')} AS driver, count(r) AS wins
ORDER BY wins DESC
LIMIT 5""",
    },
    "youngest_winner": {
        "intent": "driver_records",
        "required": [],
        "optional": [],
        "cypher": """
MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result {positionOrder: 1})-[:FOR_RACE]->(ra:Race)
WHERE d.dob IS NOT NULL
WITH d, ra, duration.inDays(d.dob, ra.date).days AS age_days
RETURN d.forename + ' ' + d.surname AS driver, ra.name AS race, ra.year AS year,
       toInteger(age_days / 365.25) AS age_years, age_days
ORDER BY age_days ASC
LIMIT 3""",
    },
}

INTENTS = sorted({t["intent"] for t in TEMPLATES.values()})  # + podium_prediction, out_of_scope


def _plain(value):
    """Neo4j temporal types -> ISO strings so rows are JSON/LLM friendly."""
    if isinstance(value, (Date, DateTime, Time)):
        return value.iso_format()
    if isinstance(value, Duration):
        return str(value)
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def missing_params(name, entities):
    """Required parameters the extractor did not supply (drives clarifying questions)."""
    return [p for p in TEMPLATES[name]["required"] if entities.get(p) is None]


def build_params(name, entities):
    spec = TEMPLATES[name]
    absent = missing_params(name, entities)
    if absent:
        raise ValueError("missing required entities: " + ", ".join(absent))
    params = {}
    for key in spec["required"] + spec["optional"]:
        params[key] = entities.get(key, DEFAULTS.get(key))
        if params[key] is None and key in DEFAULTS:
            params[key] = DEFAULTS[key]
    return params


def run_template(session, name, entities):
    """Executes one template. Returns the full trace the UI and the log need.
    rows == [] means 'the knowledge graph has no data for that question'."""
    params = build_params(name, entities)
    cypher = TEMPLATES[name]["cypher"].strip()
    records = session.run(cypher, params)
    rows = [{k: _plain(v) for k, v in rec.items()} for rec in records]
    return {"template": name, "intent": TEMPLATES[name]["intent"],
            "cypher": cypher, "params": params, "rows": rows}


# ------------------------------------------------------------------ smoke test
if __name__ == "__main__":
    import os
    from neo4j import GraphDatabase
    from integration.db import read_config

    cfg = read_config(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "..", "config.txt"))
    driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
    with driver.session(database=cfg.get("DATABASE") or None) as s:
        def one(q, **p):
            rec = s.run(q, p).single()
            return rec[0] if rec else None
        did = lambda sn: one("MATCH (d:Driver {surname:$n}) RETURN d.driverId LIMIT 1", n=sn)
        cid = lambda n: one("MATCH (c:Constructor {constructor_name:$n}) "
                            "RETURN c.constructorId", n=n)
        ccid = lambda n: one("MATCH (c:Circuit {circuit_name:$n}) RETURN c.circuitId", n=n)
        max_year = one("MATCH (r:Race) RETURN max(r.year)")
        print("latest season in graph:", max_year)

        silverstone = ccid("Silverstone Circuit")
        monza = ccid("Autodromo Nazionale di Monza")
        cases = [
            ("driver_season_stats", dict(driver_id=did("Hamilton"), year_from=2019, year_to=2019)),
            ("driver_circuit_stats", dict(driver_id=did("Hamilton"), circuit_id=silverstone, year_to=2019)),
            ("constructor_season_points", dict(constructor_id=cid("Williams"), year_from=2014, year_to=2020)),
            ("constructor_reliability", dict(constructor_id=cid("Williams"), year_from=2014, year_to=2020)),
            ("teammate_head_to_head", dict(driver_id=did("Norris"), driver_id_2=did("Ricciardo"), constructor_id=cid("McLaren"))),
            ("race_podium", dict(race_name="German Grand Prix", year=2019)),
            ("circuit_info", dict(circuit_id=silverstone)),
            ("pole_positions", dict(year_from=2020, year_to=2020)),
            ("grid_gain", dict(circuit_id=monza, year=2019)),
            ("q3_appearances", dict(driver_id=did("Leclerc"), year_from=2019, year_to=2020)),
            ("fastest_pit_stop", dict(race_name="Italian Grand Prix", year=2019)),
            ("avg_pit_stops", dict(year=2019)),
            ("season_points_leader", dict(year=2019)),
            ("drivers_in_season", dict(year=2019)),
            ("team_changes", dict(year_a=2019, year_b=2020)),
            ("driver_profile", dict(driver_id=did("Verstappen"))),
            ("most_wins_at_circuit", dict(circuit_id=silverstone)),
            ("youngest_winner", dict()),
            ("fastest_pit_stop", dict(race_name="Italian Grand Prix", year=2005)),  # empty-result path (pre-2011)
        ]
        for name, ents in cases:
            out = run_template(s, name, ents)
            print("{:<28} {:>2} rows  {}".format(name, len(out["rows"]),
                  out["rows"][0] if out["rows"] else "-> EMPTY"))
    driver.close()

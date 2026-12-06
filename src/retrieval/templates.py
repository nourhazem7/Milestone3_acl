"""
templates.py - the Cypher template library (Milestone 3, Section 2).

Rules every template follows (from the brief):
  * Deterministic and parameterised: user text is NEVER pasted into Cypher.
    Entities arrive as IDs ($driver_id, $race_id, ...) chosen by entity extraction.
  * Milestone 2 schema and relationship directions only. No new labels or relationships.
  * Named columns (AS ...).
  * Every template ends with LIMIT or an aggregation, so the LLM context stays small.
  * Every template groups by a real node, so "nothing found" gives ZERO rows
    (never a row of zeros). Zero rows -> "the knowledge graph has no data".

Shared parameters (filled by entity extraction, with defaults from DEFAULTS):
  driver_id, driver_id_2, constructor_id, circuit_id, race_id   -> integers (IDs in the graph)
  year_from, year_to   -> season range. One season = same value twice. No year given = whole dataset.
  year                 -> a single season (season_overview only)
  top_n                -> how many rows to return for list-style answers
"""

DEFAULTS = {"year_from": 1950, "year_to": 2024, "top_n": 3}

NON_STARTS = "['Did not qualify', 'Did not prequalify', 'Withdrew']"
CLASSIFIED = "(st.status = 'Finished' OR st.status STARTS WITH '+')"

TEMPLATES = {
    # ------------------------------------------------------------------ 1. Driver performance
    "driver_season_stats": {
        "intent": "driver_season_stats",
        "needs": ["driver_id"],
        "optional": ["year_from", "year_to"],
        "hops": "Driver <- Result -> Race -> Season (multi-hop)",
        "graphical": False,
        "scope": "Grand Prix results only (no sprint races).",
        "cypher": """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to
RETURN d.forename + ' ' + d.surname AS Driver,
       min(s.year) AS From_Season, max(s.year) AS To_Season,
       count(r) AS Entries,
       sum(r.points) AS Points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins,
       sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
       min(r.position) AS Best_Finish
""",
    },
    "driver_circuit_record": {
        "intent": "driver_circuit_record",
        "needs": ["driver_id", "circuit_id"],
        "optional": ["year_from", "year_to"],
        "hops": "Driver <- Result -> Race -> Circuit, Race -> Season, Result -> Status (multi-hop, 2 entities)",
        "graphical": False,
        "scope": "Grand Prix results only. A start excludes 'Did not qualify', 'Did not prequalify' and 'Withdrew'.",
        "cypher": f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuit_id}})
MATCH (ra)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to
MATCH (r)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN {NON_STARTS}
RETURN d.forename + ' ' + d.surname AS Driver, c.circuit_name AS Circuit,
       min(s.year) AS From_Season, max(s.year) AS To_Season,
       count(DISTINCT ra) AS Starts,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins,
       sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
       round(toFloat(sum(r.positionOrder)) / count(r), 2) AS Avg_Finish,
       min(r.position) AS Best_Finish
""",
    },
    # ------------------------------------------------------------------ 2. Constructor performance
    "constructor_season_stats": {
        "intent": "constructor_season_stats",
        "needs": ["constructor_id"],
        "optional": ["year_from", "year_to"],
        "hops": "Constructor <- Result -> Race -> Season (multi-hop)",
        "graphical": False,
        "scope": "Grand Prix results only (no sprint races). Renamed teams have separate IDs (e.g. Renault and Alpine).",
        "cypher": """
MATCH (c:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to
RETURN c.constructor_name AS Constructor,
       min(s.year) AS From_Season, max(s.year) AS To_Season,
       count(DISTINCT ra) AS Races, count(r) AS Entries,
       sum(r.points) AS Points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins,
       sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS Podiums
""",
    },
    "constructor_reliability": {
        "intent": "constructor_reliability",
        "needs": ["constructor_id"],
        "optional": ["year_from", "year_to"],
        "hops": "Constructor <- Result -> Race -> Season, Result -> Status (multi-hop)",
        "graphical": False,
        "scope": "Classified = status 'Finished' or '+N Lap(s)'. Reliability = classified / entries.",
        "cypher": f"""
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to
MATCH (r)-[:HAS_STATUS]->(st:Status)
WITH c, min(s.year) AS From_Season, max(s.year) AS To_Season, count(r) AS Entries,
     sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS Classified
RETURN c.constructor_name AS Constructor, From_Season, To_Season, Entries, Classified,
       round(toFloat(Classified) / Entries, 4) AS Reliability
""",
    },
    # ------------------------------------------------------------------ 3. Head-to-head
    "teammate_head_to_head": {
        "intent": "teammate_head_to_head",
        "needs": ["driver_id", "driver_id_2"],
        "optional": ["year_from", "year_to"],
        "hops": "Driver <- Result -> Race <- Result -> Driver, both Results -> same Constructor (2 entities)",
        "graphical": False,
        "scope": "Only races where both drivers drove for the same constructor. 'Ahead' compares positionOrder.",
        "cypher": """
MATCH (d1:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(a:Result)-[:FOR_RACE]->(ra:Race)<-[:FOR_RACE]-(b:Result)-[:BY_DRIVER]->(d2:Driver {driverId: $driver_id_2})
MATCH (a)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(b)
MATCH (ra)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to
RETURN d1.forename + ' ' + d1.surname AS Driver_1, d2.forename + ' ' + d2.surname AS Driver_2,
       c.constructor_name AS Constructor,
       min(s.year) AS From_Season, max(s.year) AS To_Season,
       count(DISTINCT ra) AS Shared_Races,
       sum(CASE WHEN a.positionOrder < b.positionOrder THEN 1 ELSE 0 END) AS Driver_1_Ahead,
       sum(CASE WHEN b.positionOrder < a.positionOrder THEN 1 ELSE 0 END) AS Driver_2_Ahead
ORDER BY Shared_Races DESC
LIMIT 10
""",
    },
    # ------------------------------------------------------------------ 4. Race and circuit facts
    "race_result": {
        "intent": "race_result",
        "needs": ["race_id"],
        "optional": ["top_n"],
        "hops": "Race <- Result -> Driver / Constructor / Status, Race -> Circuit",
        "graphical": True,
        "scope": "Classification of one Grand Prix, ordered by finishing order.",
        "cypher": """
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (r)-[:HAS_STATUS]->(st:Status)
MATCH (ra)-[:AT_CIRCUIT]->(ci:Circuit)
RETURN ra.year AS Season, ra.name AS Race, toString(ra.date) AS Date, ci.circuit_name AS Circuit,
       r.positionOrder AS Position, d.forename + ' ' + d.surname AS Driver,
       c.constructor_name AS Constructor, r.grid AS Grid, r.points AS Points,
       st.status AS Status, r.time AS Time
ORDER BY Position
LIMIT $top_n
""",
        # second, deterministic query used only by the interface to draw the subgraph
        "graph_cypher": """
MATCH (ra:Race {raceId: $race_id})<-[fr:FOR_RACE]-(r:Result)-[bd:BY_DRIVER]->(d:Driver)
WHERE r.positionOrder <= $top_n
MATCH (r)-[fc:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (ra)-[ac:AT_CIRCUIT]->(ci:Circuit)
RETURN ra, r, d, c, ci, fr, bd, fc, ac
LIMIT 50
""",
    },
    "circuit_info": {
        "intent": "circuit_info",
        "needs": ["circuit_id"],
        "optional": ["year_from", "year_to"],
        "hops": "Circuit <- Race -> Season (multi-hop)",
        "graphical": False,
        "scope": "Races counted are Grand Prix held at this circuit in the dataset (1950-2024).",
        "cypher": """
MATCH (ci:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to
RETURN ci.circuit_name AS Circuit, ci.circuit_loc AS Location, ci.circuit_country AS Country,
       count(ra) AS Races_Held, min(s.year) AS First_Season, max(s.year) AS Last_Season,
       collect(DISTINCT ra.name)[0..5] AS Grand_Prix_Names
""",
    },
    # ------------------------------------------------------------------ 5. Qualifying and grid
    "qualifying_driver": {
        "intent": "qualifying",
        "needs": ["driver_id"],
        "optional": ["year_from", "year_to"],
        "hops": "Driver <- Qualifying -> Race -> Season (multi-hop)",
        "graphical": False,
        "scope": "Qualifying data starts in 1994. Q3 exists only since 2006.",
        "cypher": """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to
RETURN d.forename + ' ' + d.surname AS Driver,
       min(s.year) AS From_Season, max(s.year) AS To_Season,
       count(q) AS Qualifying_Sessions,
       sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS Poles,
       sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS Q3_Appearances,
       min(q.position) AS Best_Qualifying
""",
    },
    "qualifying_race": {
        "intent": "qualifying",
        "needs": ["race_id"],
        "optional": ["top_n"],
        "hops": "Race <- Qualifying -> Driver / Constructor",
        "graphical": True,
        "scope": "Qualifying data starts in 1994.",
        "cypher": """
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
MATCH (q)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN ra.year AS Season, ra.name AS Race, q.position AS Qualifying_Position,
       d.forename + ' ' + d.surname AS Driver, c.constructor_name AS Constructor,
       q.q1 AS Q1, q.q2 AS Q2, q.q3 AS Q3
ORDER BY Qualifying_Position
LIMIT $top_n
""",
    },
    "grid_gains": {
        "intent": "grid_gains",
        "needs": ["race_id"],
        "optional": ["top_n"],
        "hops": "Race <- Result -> Driver",
        "graphical": True,
        "scope": "Classified finishers only; pit-lane starters (grid 0) are excluded. Gain = grid - finishing position.",
        "cypher": """
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid > 0 AND r.position IS NOT NULL
RETURN ra.year AS Season, ra.name AS Race, d.forename + ' ' + d.surname AS Driver,
       r.grid AS Grid, r.position AS Finish, r.grid - r.position AS Places_Gained
ORDER BY Places_Gained DESC, Finish ASC
LIMIT $top_n
""",
    },
    # ------------------------------------------------------------------ 6. Pit stops and strategy
    "pit_stop_stats": {
        "intent": "pit_stop_stats",
        "needs": ["race_id"],
        "optional": ["top_n"],
        "hops": "Race <- PitStop -> Driver",
        "graphical": True,
        "scope": "Pit-stop data starts in 2011. Stop time is time in the pit lane, not stationary time.",
        "cypher": """
MATCH (ra:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WITH ra, d, count(p) AS Stops, min(p.milliseconds) AS Fastest_ms
WITH ra, collect({driver: d.forename + ' ' + d.surname, stops: Stops, fastest_ms: Fastest_ms}) AS per_driver,
     sum(Stops) AS Total_Stops, round(avg(Stops), 2) AS Avg_Stops_Per_Driver
UNWIND per_driver AS x
RETURN ra.year AS Season, ra.name AS Race, Total_Stops, Avg_Stops_Per_Driver,
       x.driver AS Driver, x.stops AS Stops, round(x.fastest_ms / 1000.0, 3) AS Fastest_Stop_s
ORDER BY Fastest_Stop_s ASC, Driver ASC
LIMIT $top_n
""",
    },
    # ------------------------------------------------------------------ 7. Season and history
    "season_overview": {
        "intent": "season_overview",
        "needs": ["year"],
        "optional": ["top_n"],
        "hops": "Season <- Race <- Result -> Driver (multi-hop)",
        "graphical": False,
        "scope": "Points are Grand Prix points only (no sprints, no dropped-score rules), so this can differ from the official championship.",
        "cypher": """
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(ra:Race)
WITH s, count(ra) AS Races
MATCH (s)<-[:IN_SEASON]-(:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WITH s, Races, d, sum(r.points) AS Points, sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins
WITH s, Races, count(d) AS Drivers,
     collect({driver: d.forename + ' ' + d.surname, points: Points, wins: Wins}) AS standings
UNWIND standings AS x
RETURN s.year AS Season, Races, Drivers, x.driver AS Driver, x.points AS Points, x.wins AS Wins
ORDER BY Points DESC, Wins DESC, Driver ASC
LIMIT $top_n
""",
    },
    # ------------------------------------------------------------------ Section 4c: pre-race facts for the prediction explainer
    # Both use only races whose date is STRICTLY BEFORE the scored race.
    "prerace_driver_at_circuit": {
        "intent": "podium_prediction",
        "needs": ["driver_id", "race_id"],
        "optional": [],
        "hops": "Race -> Circuit <- Race <- Result -> Driver (multi-hop)",
        "graphical": False,
        "scope": "Only races at this circuit held strictly before the scored race.",
        "cypher": f"""
MATCH (target:Race {{raceId: $race_id}})-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci)
WHERE ra.date < target.date
MATCH (r)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN {NON_STARTS}
RETURN d.forename + ' ' + d.surname AS Driver, ci.circuit_name AS Circuit,
       count(DISTINCT ra) AS Previous_Starts,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Previous_Wins,
       sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS Previous_Podiums,
       round(toFloat(sum(r.positionOrder)) / count(r), 2) AS Avg_Finish
""",
    },
    "prerace_constructor_reliability": {
        "intent": "podium_prediction",
        "needs": ["constructor_id", "race_id"],
        "optional": [],
        "hops": "Race <- Result -> Constructor, Result -> Status",
        "graphical": False,
        "scope": "This season and the previous one, only races strictly before the scored race.",
        "cypher": f"""
MATCH (target:Race {{raceId: $race_id}})
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)
WHERE ra.date < target.date AND ra.year >= target.year - 1
MATCH (r)-[:HAS_STATUS]->(st:Status)
WITH c, count(r) AS Entries, sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS Classified
RETURN c.constructor_name AS Constructor, Entries, Classified,
       round(toFloat(Classified) / Entries, 4) AS Reliability
""",
    },
}


def build_params(template_name, entities):
    """Merge extracted entities with defaults; raise if a required entity is missing.
    The caller turns the error into a clarifying question for the user."""
    t = TEMPLATES[template_name]
    params = dict(DEFAULTS)
    params.update({k: v for k, v in entities.items() if v is not None})
    missing = [k for k in t["needs"] if params.get(k) is None]
    if missing:
        raise ValueError(f"missing entities for {template_name}: {missing}")
    return params


def choose_template(intent, entities):
    """Pick the template for an intent. Only 'qualifying' has two templates:
    a driver -> the driver's qualifying record, otherwise a race -> that race's qualifying order."""
    if intent == "qualifying":
        return "qualifying_driver" if entities.get("driver_id") else "qualifying_race"
    return intent

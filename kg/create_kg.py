#!/usr/bin/env python3
"""
create_kg.py - ACL Milestone 2: Formula 1 Knowledge Graph in Neo4j.

Reads the 9 raw CSV files that sit next to this script and builds the graph
with the exact schema of the milestone brief.

  * Connection settings are read BY KEY from config.txt (URI, USERNAME,
    PASSWORD and, if present, DATABASE). No database name is hardcoded.
  * Parent nodes (Driver, Constructor, Circuit, Season, Status, Race) are
    loaded before the fact nodes (Result, Qualifying, PitStop).
  * Uniqueness constraints + MERGE make the script safe to re-run.
  * Missing values (\\N or empty cells) are never stored: the property is
    simply left off the node.

Run:  python create_kg.py
"""

import csv
import os
import sys
import time
from datetime import date

from neo4j import GraphDatabase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH_SIZE = 5000
MISSING = {"", "\\N"}

EXPECTED_NODES = 51113
EXPECTED_RELATIONSHIPS = 163510


# --------------------------------------------------------------------------
# Value converters (CSV text -> Neo4j type)
# --------------------------------------------------------------------------
def to_int(value):
    try:
        return int(value)
    except ValueError:
        return int(float(value))  # tolerates "12.0"


def to_float(value):
    return float(value)


def to_date(value):
    # datetime.date is stored by the driver as a native Neo4j Date
    return date.fromisoformat(value)


def to_str(value):
    return value


I, F, D, S = to_int, to_float, to_date, to_str


# --------------------------------------------------------------------------
# Schema: one entry per CSV file, in load order (parents first).
#   key   : (node property, function(row) -> raw key text, converter)
#   props : node property -> (CSV column, converter)
#   rels  : (relationship type, parent label, parent key property,
#            CSV column holding the foreign key)   -- parent keys are all ints
# --------------------------------------------------------------------------
def column(name):
    return lambda row: row[name]


def pit_stop_event_id(row):
    return "{}:{}:{}".format(row["raceId"], row["driverId"], row["stop"])


SCHEMA = [
    {
        "file": "drivers.csv",
        "label": "Driver",
        "key": ("driverId", column("driverId"), I),
        "props": {
            "driverRef": ("driverRef", S),
            "number": ("number", I),
            "code": ("code", S),
            "forename": ("forename", S),
            "surname": ("surname", S),
            "dob": ("dob", D),
            "nationality": ("nationality", S),
        },
        "rels": [],
    },
    {
        "file": "constructors.csv",
        "label": "Constructor",
        "key": ("constructorId", column("constructorId"), I),
        "props": {
            "constructorRef": ("constructorRef", S),
            "constructor_name": ("name", S),
            "constructor_nationality": ("nationality", S),
        },
        "rels": [],
    },
    {
        "file": "circuits.csv",
        "label": "Circuit",
        "key": ("circuitId", column("circuitId"), I),
        "props": {
            "circuitRef": ("circuitRef", S),
            "circuit_name": ("name", S),
            "circuit_loc": ("location", S),
            "circuit_country": ("country", S),
            "lat": ("lat", F),
            "lng": ("lng", F),
            "alt": ("alt", I),
        },
        "rels": [],
    },
    {
        "file": "seasons.csv",
        "label": "Season",
        "key": ("year", column("year"), I),
        "props": {},
        "rels": [],
    },
    {
        "file": "status.csv",
        "label": "Status",
        "key": ("statusId", column("statusId"), I),
        "props": {"status": ("status", S)},
        "rels": [],
    },
    {
        "file": "races.csv",
        "label": "Race",
        "key": ("raceId", column("raceId"), I),
        "props": {
            "year": ("year", I),
            "round": ("round", I),
            "name": ("name", S),
            "date": ("date", D),
            "time": ("time", S),
        },
        "rels": [
            ("AT_CIRCUIT", "Circuit", "circuitId", "circuitId"),
            ("IN_SEASON", "Season", "year", "year"),
        ],
    },
    {
        "file": "results.csv",
        "label": "Result",
        "key": ("resultId", column("resultId"), I),
        "props": {
            "number": ("number", I),
            "grid": ("grid", I),
            "position": ("position", I),
            "positionText": ("positionText", S),
            "positionOrder": ("positionOrder", I),
            "points": ("points", F),
            "laps": ("laps", I),
            "time": ("time", S),
            "milliseconds": ("milliseconds", I),
            "fastestLap": ("fastestLap", I),
            "rank": ("rank", I),
            "fastestLapTime": ("fastestLapTime", S),
            "fastestLapSpeed": ("fastestLapSpeed", F),
        },
        "rels": [
            ("FOR_RACE", "Race", "raceId", "raceId"),
            ("BY_DRIVER", "Driver", "driverId", "driverId"),
            ("FOR_CONSTRUCTOR", "Constructor", "constructorId", "constructorId"),
            ("HAS_STATUS", "Status", "statusId", "statusId"),
        ],
    },
    {
        "file": "qualifying.csv",
        "label": "Qualifying",
        "key": ("qualifyId", column("qualifyId"), I),
        "props": {
            "number": ("number", I),
            "position": ("position", I),
            "q1": ("q1", S),
            "q2": ("q2", S),
            "q3": ("q3", S),
        },
        "rels": [
            ("FOR_RACE", "Race", "raceId", "raceId"),
            ("BY_DRIVER", "Driver", "driverId", "driverId"),
            ("FOR_CONSTRUCTOR", "Constructor", "constructorId", "constructorId"),
        ],
    },
    {
        "file": "pit_stops.csv",
        "label": "PitStop",
        "key": ("eventId", pit_stop_event_id, S),
        "props": {
            "stop": ("stop", I),
            "lap": ("lap", I),
            "time": ("time", S),
            "duration": ("duration", S),
            "milliseconds": ("milliseconds", I),
        },
        "rels": [
            ("FOR_RACE", "Race", "raceId", "raceId"),
            ("BY_DRIVER", "Driver", "driverId", "driverId"),
        ],
    },
]


# --------------------------------------------------------------------------
# config.txt
# --------------------------------------------------------------------------
def read_config(path):
    """Reads KEY=VALUE lines into a dict. Values are looked up by key, so the
    order of the lines and any extra lines (e.g. DATABASE) do not matter."""
    if not os.path.isfile(path):
        sys.exit("ERROR: config.txt not found at " + path)
    config = {}
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)  # passwords may contain '='
            config[key.strip().upper()] = value.strip()
    for required in ("URI", "USERNAME", "PASSWORD"):
        if not config.get(required):
            sys.exit("ERROR: config.txt has no value for " + required)
    return config


# --------------------------------------------------------------------------
# CSV -> rows
# --------------------------------------------------------------------------
def is_missing(value):
    return value is None or value.strip() in MISSING


def read_rows(spec):
    """Returns (node_rows, rel_rows).
    node_rows: [{"key": ..., "props": {...}}]  (props never holds a missing value)
    rel_rows : {index of relationship in spec["rels"]: [{"key": ..., "fk": ...}]}"""
    path = os.path.join(BASE_DIR, spec["file"])
    if not os.path.isfile(path):
        sys.exit("ERROR: " + spec["file"] + " not found next to create_kg.py")

    key_prop, key_func, key_conv = spec["key"]
    node_rows = []
    rel_rows = {i: [] for i in range(len(spec["rels"]))}

    with open(path, newline="", encoding="utf-8-sig") as handle:
        for raw in csv.DictReader(handle):
            key = key_conv(key_func(raw).strip())
            props = {key_prop: key}
            for prop, (col, conv) in spec["props"].items():
                value = raw.get(col)
                if is_missing(value):
                    continue  # omit the property entirely
                props[prop] = conv(value.strip())
            node_rows.append({"key": key, "props": props})

            for i, (_, _, _, fk_col) in enumerate(spec["rels"]):
                fk = raw.get(fk_col)
                if not is_missing(fk):
                    rel_rows[i].append({"key": key, "fk": to_int(fk.strip())})
    return node_rows, rel_rows


# --------------------------------------------------------------------------
# Neo4j writes
# --------------------------------------------------------------------------
def run_batched(session, query, rows):
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        session.execute_write(lambda tx, b=batch: tx.run(query, rows=b).consume())


def create_constraints(session):
    for spec in SCHEMA:
        label, key_prop = spec["label"], spec["key"][0]
        session.run(
            "CREATE CONSTRAINT {name} IF NOT EXISTS "
            "FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE".format(
                name=label.lower() + "_" + key_prop.lower() + "_unique",
                label=label, prop=key_prop)
        ).consume()


def load(session, spec, csv_counts):
    label, key_prop = spec["label"], spec["key"][0]
    node_rows, rel_rows = read_rows(spec)
    csv_counts["nodes"][label] = len({row["key"] for row in node_rows})

    # MERGE on the unique key, then set the properties (SET n = map replaces
    # the property set, so a re-run leaves exactly the same node behind).
    run_batched(
        session,
        "UNWIND $rows AS row "
        "MERGE (n:{label} {{{key}: row.key}}) "
        "SET n = row.props".format(label=label, key=key_prop),
        node_rows,
    )

    for i, (rel_type, parent_label, parent_key, _) in enumerate(spec["rels"]):
        run_batched(
            session,
            "UNWIND $rows AS row "
            "MATCH (n:{label} {{{key}: row.key}}) "
            "MATCH (p:{plabel} {{{pkey}: row.fk}}) "
            "MERGE (n)-[:{rel}]->(p)".format(
                label=label, key=key_prop, plabel=parent_label,
                pkey=parent_key, rel=rel_type),
            rel_rows[i],
        )
        pattern = "(:{})-[:{}]->(:{})".format(label, rel_type, parent_label)
        csv_counts["rels"][pattern] = len(
            {(row["key"], row["fk"]) for row in rel_rows[i]})

    print("  loaded {:<12} {:>6} rows from {}".format(
        label, len(node_rows), spec["file"]))


# --------------------------------------------------------------------------
# Verification printout
# --------------------------------------------------------------------------
def single_value(session, query):
    return session.run(query).single()[0]


def verify(session, csv_counts):
    print("\n=== Verification: nodes per label ===")
    print("  {:<14}{:>10}{:>10}".format("Label", "In graph", "In CSV"))
    for spec in SCHEMA:
        label = spec["label"]
        found = single_value(
            session, "MATCH (n:{}) RETURN count(n)".format(label))
        expected = csv_counts["nodes"][label]
        print("  {:<14}{:>10}{:>10}  {}".format(
            label, found, expected, "OK" if found == expected else "MISMATCH"))

    print("\n=== Verification: relationships per pattern ===")
    print("  {:<46}{:>10}{:>10}".format("Pattern", "In graph", "In CSV"))
    for pattern, expected in csv_counts["rels"].items():
        found = single_value(
            session, "MATCH {} RETURN count(*)".format(pattern))
        print("  {:<46}{:>10}{:>10}  {}".format(
            pattern, found, expected, "OK" if found == expected else "MISMATCH"))

    print("\n=== Verification: relationships per type ===")
    for record in session.run(
            "MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS total "
            "ORDER BY type"):
        print("  {:<18}{:>10}".format(record["type"], record["total"]))

    total_nodes = single_value(session, "MATCH (n) RETURN count(n)")
    total_rels = single_value(session, "MATCH ()-[r]->() RETURN count(r)")
    print("\n=== Verification: totals (whole database) ===")
    print("  Nodes         {:>8}  (expected {})  {}".format(
        total_nodes, EXPECTED_NODES,
        "OK" if total_nodes == EXPECTED_NODES else "MISMATCH"))
    print("  Relationships {:>8}  (expected {})  {}".format(
        total_rels, EXPECTED_RELATIONSHIPS,
        "OK" if total_rels == EXPECTED_RELATIONSHIPS else "MISMATCH"))


# --------------------------------------------------------------------------
def main():
    config = read_config(os.path.join(BASE_DIR, "config.txt"))
    # DATABASE is optional: when the line is absent the server's default
    # database is used. The name is never hardcoded here.
    database = config.get("DATABASE") or None

    driver = GraphDatabase.driver(
        config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    started = time.time()
    try:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            print("Creating uniqueness constraints ...")
            create_constraints(session)
            print("Loading CSV files (parents first, then facts) ...")
            csv_counts = {"nodes": {}, "rels": {}}
            for spec in SCHEMA:
                load(session, spec, csv_counts)
            verify(session, csv_counts)
    finally:
        driver.close()
    print("\nDone in {:.1f}s.".format(time.time() - started))


if __name__ == "__main__":
    main()

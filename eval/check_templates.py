"""
check_templates.py - runs every Cypher template on your Neo4j and compares the
result with the answer computed independently in pandas from the raw CSVs.

Run from the repository root:   python eval/check_templates.py
Needs config.txt in the repository root (URI, USERNAME, PASSWORD, optional DATABASE).
"""
import json
import os
import sys

from neo4j import GraphDatabase

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.retrieval.templates import TEMPLATES, build_params  # noqa: E402


def read_config(path):
    cfg = {}
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                cfg[k.strip().upper()] = v.strip()
    return cfg


def same(expected, actual):
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(expected - actual) <= 0.0001 + 1e-9
    if isinstance(expected, list) and isinstance(actual, list):
        return sorted(map(str, expected)) == sorted(map(str, actual))
    return str(expected) == str(actual)


def main():
    cfg = read_config(os.path.join(ROOT, "config.txt"))
    examples = json.load(open(os.path.join(ROOT, "eval", "template_examples.json"), encoding="utf-8"))
    driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
    passed = 0
    with driver.session(database=cfg.get("DATABASE") or None) as session:
        for ex in examples:
            name = ex["template"]
            params = build_params(name, ex["params"])
            print(f"\n=== {name}: {ex['question']}")
            try:
                rows = [r.data() for r in session.run(TEMPLATES[name]["cypher"], params)]
            except Exception as err:  # a syntax or runtime error in the template
                print("  ERROR:", type(err).__name__, str(err)[:300])
                continue
            problems = []
            if len(rows) < len(ex["expected_rows"]):
                problems.append(f"expected at least {len(ex['expected_rows'])} rows, got {len(rows)}")
            for i, exp in enumerate(ex["expected_rows"][:len(rows)]):
                for col, val in exp.items():
                    if col not in rows[i]:
                        problems.append(f"row {i + 1}: column {col} missing")
                    elif not same(val, rows[i][col]):
                        problems.append(f"row {i + 1}: {col} expected {val!r}, got {rows[i][col]!r}")
            for r in rows[:5]:
                print("  ", r)
            if problems:
                print("  MISMATCH:")
                for p in problems:
                    print("   -", p)
            else:
                passed += 1
                print("  OK")
    driver.close()
    print(f"\n{passed} of {len(examples)} templates match the pandas answers.")


if __name__ == "__main__":
    main()

"""integration/db.py - Neo4j connection from config.txt (same keys as create_kg.py)."""
import os
from contextlib import contextmanager


def read_config(path):
    cfg = {}
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip().upper()] = v.strip()
    for key in ("URI", "USERNAME", "PASSWORD"):
        if not cfg.get(key):
            raise ValueError("config.txt has no value for " + key)
    return cfg


class Database:
    def __init__(self, config_path="config.txt"):
        from neo4j import GraphDatabase
        if not os.path.isfile(config_path):
            raise FileNotFoundError(config_path + " not found")
        cfg = read_config(config_path)
        self._driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
        self._driver.verify_connectivity()
        self._database = cfg.get("DATABASE") or None

    @contextmanager
    def session(self):
        with self._driver.session(database=self._database) as s:
            yield s

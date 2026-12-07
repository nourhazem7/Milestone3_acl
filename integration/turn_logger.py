"""integration/turn_logger.py - one JSON line per turn (Section 3.b logging requirement)."""
import json
import os
import time
import uuid


class TurnLogger:
    def __init__(self, path="logs/turns.jsonl"):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    @staticmethod
    def new_id():
        return uuid.uuid4().hex[:12]

    def log(self, record):
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

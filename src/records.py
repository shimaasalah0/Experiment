"""Small helpers for the results files. Every record is one line of JSON (a .jsonl file).

Records are appended one at a time, so a crash never loses earlier work, and nothing is ever overwritten.
"""
import json
from pathlib import Path


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_rules(path="data/rules.csv"):
    import pandas as pd

    return pd.read_csv(path).to_dict("records")

"""Step 9: test the assessor with control MRs whose quality is known in advance.

data/negative_controls.json holds, for each rule, one good MR (it should be accepted) and four MRs
with one deliberate flaw each (they should be rejected on the expected criterion).
If the assessor accepts flawed MRs, revise the assessor prompt or change the assessor model.

Run:  python -m src.negative_controls --run-dir results/controls_v1
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.assess import assess_mr, describe_decision
from src.config import ASSESSOR_MODEL
from src.llm import ask
from src.records import append_jsonl, load_rules, read_jsonl
from src.schema import MetamorphicRelation


def handled_correctly(control, record):
    if record["accepted"] is None:
        return False
    if control["flaw"] == "none":
        return record["accepted"]
    return (not record["accepted"]) and control["expected_failed_criterion"] in record["failed_criteria"]


def run_controls(run_dir, rules, controls_path="data/negative_controls.json", ask_fn=ask, model=ASSESSOR_MODEL, think=None):
    out = Path(run_dir) / "negative_controls.jsonl"
    rules_by_id = {r["rule_id"]: r for r in rules}
    controls = json.loads(Path(controls_path).read_text(encoding="utf-8"))
    done = {r["control_id"] for r in read_jsonl(out)}
    for number, control in enumerate(controls, start=1):
        if control["control_id"] in done:
            continue
        MetamorphicRelation(**control["mr"])  # controls must fit the schema; only their content is flawed
        record = assess_mr(rules_by_id[control["rule_id"]], control["mr"], ask_fn, model, think)
        record = {
            "control_id": control["control_id"],
            "rule_id": control["rule_id"],
            "flaw": control["flaw"],
            "expected_failed_criterion": control["expected_failed_criterion"],
            **record,
        }
        record["handled_correctly"] = handled_correctly(control, record)
        append_jsonl(out, record)
        print(f"[control {number}/{len(controls)}] {control['control_id']}: {describe_decision(record)}"
              f" -> {'correct' if record['handled_correctly'] else 'WRONG'}")
    return summarise_controls(read_jsonl(out))


def summarise_controls(records):
    df = pd.DataFrame(records)
    if df.empty:
        return df
    df["rejected"] = df["accepted"] == False  # noqa: E712 (None means an assessment error)
    table = df.groupby("flaw").agg(
        controls=("control_id", "count"),
        rejected=("rejected", "sum"),
        handled_correctly=("handled_correctly", "sum"),
    )
    order = ["none", "rule_mismatch", "missing_limitation", "implausible", "unclear_result"]
    return table.reindex([f for f in order if f in table.index])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="results/controls")
    parser.add_argument("--model", default=ASSESSOR_MODEL, help="assessor model to test, e.g. qwen3:8b")
    parser.add_argument("--no-think", action="store_true", help="switch off the reasoning step of thinking models")
    args = parser.parse_args()
    table = run_controls(args.run_dir, load_rules(), model=args.model, think=False if args.no_think else None)
    print("\nNegative controls ('none' = good MRs, which should be accepted):")
    print(table.to_string())

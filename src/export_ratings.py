"""Step 12: rating sheets for the two human raters.

The sheets are blinded: they do not show the strategy, the condition, the seed or the assessor's decision,
and the MRs are in a random order. key.csv links each item back to its MR. Do NOT give key.csv to the raters.

Run:  python -m src.export_ratings results/<run folder>            (all MRs)
      python -m src.export_ratings results/<run folder> --per-cell 2  (stratified sample: 2 seeds per strategy x rule x MR type)
"""
import argparse
import random
from pathlib import Path

import pandas as pd

from src.assess import CRITERIA
from src.records import load_rules, read_jsonl

MR_FIELDS = ["mr_type", "given", "when", "then", "inserted_object", "insertion_region",
             "target_object", "expected_change", "rationale"]
SHUFFLE_SEED = 2027


def sample_slots(gen, per_cell):
    if per_cell is None:
        return [g["mr_id"] for g in gen]
    rng = random.Random(SHUFFLE_SEED)
    cells = {}
    for g in gen:
        cells.setdefault((g["strategy"], g["rule_id"], g["mr_type"]), []).append(g["mr_id"])
    chosen = []
    for key in sorted(cells):
        ids = sorted(cells[key])
        chosen += rng.sample(ids, min(per_cell, len(ids)))
    return chosen


def export(run_dir, per_cell=None):
    run_dir = Path(run_dir)
    folder = run_dir / "ratings"
    for name in ("rater1.csv", "rater2.csv"):
        if (folder / name).exists():
            raise SystemExit(f"{folder / name} already exists. Rename or move it first, so no ratings are lost.")
    rules = {r["rule_id"]: r["rule_text"] for r in load_rules()}
    gen = read_jsonl(run_dir / "generation.jsonl")
    refined = {r["mr_id"]: r for r in read_jsonl(run_dir / "refinement.jsonl") if r["status"] == "valid"}
    slots = sample_slots(gen, per_cell)
    chosen = set(slots)

    items = []
    for g in gen:
        if g["mr_id"] not in chosen:
            continue
        if g["status"] == "valid":
            items.append({"mr_id": g["mr_id"], "version": "initial", "rule_id": g["rule_id"], **g["mr"]})
        if g["mr_id"] in refined:
            items.append({"mr_id": g["mr_id"], "version": "refined", "rule_id": g["rule_id"], **refined[g["mr_id"]]["mr"]})
    random.Random(SHUFFLE_SEED).shuffle(items)
    for number, item in enumerate(items, start=1):
        item["item_id"] = f"I{number:03d}"

    folder.mkdir(parents=True, exist_ok=True)
    sheet = pd.DataFrame([{
        "item_id": i["item_id"],
        "rule_id": i["rule_id"],
        "rule_text": rules[i["rule_id"]],
        **{f: i[f] for f in MR_FIELDS},
        **{c: "" for c in CRITERIA},
        "comment": "",
    } for i in items])
    for name in ("rater1.csv", "rater2.csv"):
        sheet.to_csv(folder / name, index=False, encoding="utf-8-sig")
    pd.DataFrame([{"item_id": i["item_id"], "mr_id": i["mr_id"], "version": i["version"]} for i in items]) \
        .to_csv(folder / "key.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"mr_id": slots}).to_csv(folder / "sampled_slots.csv", index=False, encoding="utf-8-sig")
    (folder / "INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    print(f"{len(items)} MRs from {len(slots)} generation attempts written to {folder}")
    print("Give each rater ONLY their own sheet (rater1.csv or rater2.csv) and INSTRUCTIONS.txt. Keep key.csv.")


INSTRUCTIONS = """Rating instructions

Each row is one metamorphic relation (MR) written for the traffic rule shown in the same row.
Rate each MR on its own. Do not discuss your ratings with the other rater until both sheets are finished.

For each of the three columns, enter 1 (pass) or 0 (fail):

rule_alignment: the MR follows from the traffic rule and tests the situation the rule describes, in the place
  where it happens. The rationale explains the link, and says so if part of the rule (such as driver speed,
  timing or whether a driver stops) cannot be tested from a single image.
  Pass example: for a pedestrian-crossing rule, one person is inserted on the crosswalk.
  Fail example: for the same rule, a truck is inserted on the road far from the crossing.

physical_plausibility: the inserted object is realistic in its place and size, clearly visible, and (in a
  Preservation MR) does not cover an object of the target class.
  Pass example: one car inserted in a driving lane at a size that matches its distance.
  Fail example: a bus inserted on the crosswalk on top of the pedestrian.

expected_result_clarity: "then" states an exact, countable change in the target class that matches the MR type.
  Pass example: "The number of detected persons increases by exactly one."
  Fail example: "The detector should handle the new person correctly."

Use the comment column for anything unclear. Save the file as CSV when you finish.
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--per-cell", type=int, default=None)
    args = parser.parse_args()
    export(args.run_dir, args.per_cell)

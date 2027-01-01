"""Tests the whole pipeline with a FAKE language model, so no Ollama is needed."""
import json
import re

import pandas as pd

from src.analyze import acceptance_table, generation_table, load_run, loop_table, slot_outcomes, write_analysis
from src.assess import run_assessment
from src.config import ASSESSOR_MODEL
from src.export_ratings import export
from src.generate import run_generation
from src.negative_controls import run_controls
from src.parse import parse_mr
from src.records import load_rules
from src.refine import run_refinement

GOOD = {
    "Addition": {"mr_type": "Addition", "given": "A crossing", "when": "One person is inserted on the crosswalk",
                 "then": "The number of detected persons increases by exactly one", "inserted_object": "person",
                 "insertion_region": "pedestrian_crossing", "target_object": "person",
                 "expected_change": "plus_one_inserted_class", "rationale": "Follows from the rule. Stopping cannot be tested."},
    "Preservation": {"mr_type": "Preservation", "given": "A crossing", "when": "One car is inserted on the right roadside",
                     "then": "The number of detected persons stays the same", "inserted_object": "car",
                     "insertion_region": "right_roadside", "target_object": "person",
                     "expected_change": "no_change", "rationale": "Follows from the rule. Stopping cannot be tested."},
}
BAD_ADDITION = {**GOOD["Addition"], "inserted_object": "truck", "target_object": "truck", "insertion_region": "road_center"}


def verdict(ok_alignment=True):
    return json.dumps({
        "rule_alignment": {"pass": ok_alignment, "reason": "ok" if ok_alignment else "not linked to the rule"},
        "physical_plausibility": {"pass": True, "reason": "ok"},
        "expected_result_clarity": {"pass": True, "reason": "ok"},
        "feedback": "" if ok_alignment else "insert a person on the crosswalk",
    })


def fake_ask(model, prompt, temperature, seed):
    if model == ASSESSOR_MODEL:
        mr_part = prompt.split("MR to review:")[1]
        text = verdict(ok_alignment='"truck"' not in mr_part)
    else:
        mr_type = re.search(r"MR of type (\w+)", prompt).group(1)
        if "Your previous MR" in prompt:                 # refiner: fixes the MR
            text = json.dumps(GOOD[mr_type])
        elif "Final answer:" in prompt and seed == 42:  # CoT: forgets the JSON
            text = "Reasoning: the rule is about pedestrians.\nFinal answer: an MR with a person."
        elif "Here are two examples" in prompt:          # few-shot: good MRs
            text = json.dumps(GOOD[mr_type])
        elif mr_type == "Addition":                      # zero-shot: a rule-mismatch Addition MR
            text = "Here is the MR:\n```json\n" + json.dumps(BAD_ADDITION) + "\n```"
        else:
            text = json.dumps(GOOD[mr_type])
    return {"model": model, "temperature": temperature, "seed": seed, "text": text, "seconds": 0.0}


def run_pipeline(run_dir):
    rules = load_rules()[:2]
    run_generation(run_dir, rules, seeds=[42, 43], ask_fn=fake_ask)
    run_assessment(run_dir, rules, ask_fn=fake_ask)
    run_refinement(run_dir, rules, ask_fn=fake_ask)
    return rules


def test_parse_mr():
    assert parse_mr("no json here")[1] == "no_json"
    assert parse_mr("Reasoning: {not json}\nFinal answer: " + json.dumps(GOOD["Addition"]))[1] is None
    assert parse_mr(json.dumps({**GOOD["Addition"], "insertion_region": "level_crossing"}))[1] == "schema_error"


def test_pipeline_counts(tmp_path):
    run_pipeline(tmp_path)
    gen, assess, refine = load_run(tmp_path)
    assert len(gen) == 3 * 2 * 2 * 2                                  # strategies x rules x MR types x seeds
    table = generation_table(gen)
    assert table.loc["cot", "schema_failures"] == 4                    # seed 42, 2 rules x 2 MR types
    slots = slot_outcomes(gen, assess, refine)
    assert (assess["stage"] == "initial").sum() == (gen["status"] == "valid").sum()   # each MR assessed once
    loop = loop_table(slots)
    assert loop.loc["zero_shot", "rejected_initially"] == 4
    assert loop.loc["zero_shot", "accepted_after_refinement"] == 4
    acc = acceptance_table(slots)
    assert acc.loc["zero_shot", "accepted_without_loop"] == 4 and acc.loc["zero_shot", "accepted_with_loop"] == 8


def test_resume_does_not_repeat_work(tmp_path):
    run_pipeline(tmp_path)
    before = [len(x) for x in load_run(tmp_path)]
    run_pipeline(tmp_path)
    assert [len(x) for x in load_run(tmp_path)] == before


def test_negative_controls(tmp_path):
    table = run_controls(tmp_path, load_rules(), ask_fn=fake_ask)
    assert table.loc["none", "handled_correctly"] == 5                 # the fake assessor accepts good MRs
    assert table["controls"].sum() == 25


def test_ratings_and_human_analysis(tmp_path):
    run_pipeline(tmp_path)
    export(tmp_path)
    for name in ("rater1.csv", "rater2.csv"):
        sheet = pd.read_csv(tmp_path / "ratings" / name, encoding="utf-8-sig")
        assert "strategy" not in sheet.columns and "mr_id" not in sheet.columns    # blinded
        for c in ("rule_alignment", "physical_plausibility", "expected_result_clarity"):
            sheet[c] = (~sheet["inserted_object"].eq("truck")).astype(int)        # raters reject the truck MRs
        sheet.to_csv(tmp_path / "ratings" / name, index=False, encoding="utf-8-sig")
    write_analysis(tmp_path)
    summary = (tmp_path / "analysis" / "summary.md").read_text(encoding="utf-8")
    assert summary.index("Assessor versus human raters") < summary.index("Generation")   # main finding first
    validity = pd.read_csv(tmp_path / "analysis" / "validity.csv", index_col=0)
    assert validity.loc["zero_shot", "valid_without_loop"] == 4
    assert validity.loc["zero_shot", "valid_with_loop"] == 8

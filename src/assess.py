"""Step 7: assessment. Each MR is assessed ONCE, and that one decision is used in both conditions.

The assessor only marks each criterion pass or fail. The code makes the decision:
an MR is accepted only if all three criteria pass.
"""
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from src.config import ASSESSOR_MODEL, ASSESSOR_SEED, ASSESSOR_TEMPERATURE
from src.llm import ask
from src.parse import describe_errors, extract_json
from src.prompts import build_assessor_prompt
from src.records import append_jsonl, read_jsonl

CRITERIA = ["rule_alignment", "physical_plausibility", "expected_result_clarity"]


class CriterionResult(BaseModel):
    evidence: str = ""  # the exact MR text the assessor judged (asked for from assessor prompt v2)
    passed: bool = Field(alias="pass")
    reason: str = ""


class AssessorVerdict(BaseModel):
    rule_alignment: CriterionResult
    physical_plausibility: CriterionResult
    expected_result_clarity: CriterionResult
    feedback: str = ""


def assess_mr(rule, mr, ask_fn=ask, model=ASSESSOR_MODEL, think=None):
    """Assess one MR. Returns a record with the verdict, or with the reason the verdict could not be read."""
    prompt = build_assessor_prompt(rule["rule_id"], rule["rule_text"], mr)
    extra = {} if think is None else {"think": think}
    answer = ask_fn(model, prompt, ASSESSOR_TEMPERATURE, ASSESSOR_SEED, **extra)
    record = {
        "model": answer["model"],
        "temperature": answer["temperature"],
        "seconds": answer["seconds"],
        "think": think,
        "prompt": prompt,
        "raw_answer": answer["text"],
        "verdict": None,
        "failed_criteria": None,
        "accepted": None,
        "assessment_error": None,
    }
    data = extract_json(answer["text"])
    if data is None:
        record["assessment_error"] = "No JSON object was found in the assessor's answer"
        return record
    try:
        verdict = AssessorVerdict(**data)
    except ValidationError as error:
        record["assessment_error"] = describe_errors(error)
        return record
    failed = [c for c in CRITERIA if not getattr(verdict, c).passed]
    record["verdict"] = verdict.model_dump(by_alias=True)
    record["failed_criteria"] = failed
    record["accepted"] = not failed
    return record


def run_assessment(run_dir, rules, ask_fn=ask):
    """Assess every schema-valid generated MR once (stage 'initial')."""
    run_dir = Path(run_dir)
    out = run_dir / "assessment.jsonl"
    rules_by_id = {r["rule_id"]: r for r in rules}
    done = {(r["mr_id"], r["stage"]) for r in read_jsonl(out)}
    valid = [g for g in read_jsonl(run_dir / "generation.jsonl") if g["status"] == "valid"]
    for number, gen in enumerate(valid, start=1):
        if (gen["mr_id"], "initial") in done:
            continue
        record = {"mr_id": gen["mr_id"], "stage": "initial", **assess_mr(rules_by_id[gen["rule_id"]], gen["mr"], ask_fn)}
        append_jsonl(out, record)
        print(f"[assessment {number}/{len(valid)}] {gen['mr_id']}: {describe_decision(record)}")
    return read_jsonl(out)


def describe_decision(record):
    if record["accepted"] is None:
        return "ASSESSMENT ERROR"
    return "accepted" if record["accepted"] else "rejected (" + ", ".join(record["failed_criteria"]) + ")"

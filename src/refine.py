"""Step 8: the refine loop (used only in the 'with loop' condition).

An MR rejected in its initial assessment is refined ONCE with the assessor's feedback,
and the refined MR is assessed once.
"""
import json
from pathlib import Path

from src.assess import assess_mr, describe_decision
from src.config import GENERATOR_MODEL, GENERATOR_TEMPERATURE
from src.llm import ask
from src.parse import parse_mr
from src.prompts import build_refiner_prompt
from src.records import append_jsonl, read_jsonl


def feedback_text(verdict, failed_criteria):
    lines = [f"- {c}: {verdict[c]['reason']}" for c in failed_criteria]
    if verdict.get("feedback"):
        lines.append(f"What to change: {verdict['feedback']}")
    return "\n".join(lines)


def run_refinement(run_dir, rules, ask_fn=ask):
    run_dir = Path(run_dir)
    out = run_dir / "refinement.jsonl"
    rules_by_id = {r["rule_id"]: r for r in rules}
    generated = {g["mr_id"]: g for g in read_jsonl(run_dir / "generation.jsonl")}
    done = {r["mr_id"] for r in read_jsonl(out)}
    rejected = [a for a in read_jsonl(run_dir / "assessment.jsonl") if a["stage"] == "initial" and a["accepted"] is False]
    for number, assessment in enumerate(rejected, start=1):
        mr_id = assessment["mr_id"]
        if mr_id in done:
            continue
        gen = generated[mr_id]
        rule = rules_by_id[gen["rule_id"]]
        feedback = feedback_text(assessment["verdict"], assessment["failed_criteria"])
        prompt = build_refiner_prompt(rule["rule_id"], rule["rule_text"], gen["mr_type"], json.dumps(gen["mr"], ensure_ascii=False), feedback)
        answer = ask_fn(GENERATOR_MODEL, prompt, GENERATOR_TEMPERATURE, gen["seed"])
        mr, error_type, error_message = parse_mr(answer["text"])
        append_jsonl(out, {
            "mr_id": mr_id,
            "strategy": gen["strategy"],
            "rule_id": gen["rule_id"],
            "mr_type": gen["mr_type"],
            "seed": gen["seed"],
            "model": answer["model"],
            "seconds": answer["seconds"],
            "feedback": feedback,
            "prompt": prompt,
            "raw_answer": answer["text"],
            "status": "valid" if mr else "schema_failure",
            "error_type": error_type,
            "error_message": error_message,
            "mr": mr,
        })
        line = f"[refinement {number}/{len(rejected)}] {mr_id}: "
        if mr is None:
            print(line + f"refined MR SCHEMA FAILURE ({error_type})")
            continue
        record = {"mr_id": mr_id, "stage": "after_refinement", **assess_mr(rule, mr, ask_fn)}
        append_jsonl(run_dir / "assessment.jsonl", record)
        print(line + "refined MR " + describe_decision(record))
    return read_jsonl(out)

"""Step 6: generation. Every attempt is recorded, including schema failures. Nothing is retried or discarded."""
from pathlib import Path

from src.config import GENERATOR_MODEL, GENERATOR_TEMPERATURE, SEEDS
from src.llm import ask
from src.parse import parse_mr
from src.prompts import STRATEGIES, build_generator_prompt
from src.records import append_jsonl, read_jsonl

STRATEGY_CODES = {"zero_shot": "ZS", "few_shot": "FS", "cot": "CoT"}
MR_TYPES = ["Preservation", "Addition"]


def make_mr_id(strategy, rule_id, mr_type, seed):
    """For example 'FS-R2-A-s43' = few-shot, rule R2, Addition, seed 43."""
    return f"{STRATEGY_CODES[strategy]}-{rule_id}-{mr_type[0]}-s{seed}"


def generation_jobs(rules, strategies=STRATEGIES, seeds=SEEDS):
    for strategy in strategies:
        for rule in rules:
            for mr_type in MR_TYPES:
                for seed in seeds:
                    yield strategy, rule, mr_type, seed


def run_generation(run_dir, rules, strategies=STRATEGIES, seeds=SEEDS, ask_fn=ask):
    out = Path(run_dir) / "generation.jsonl"
    done = {r["mr_id"] for r in read_jsonl(out)}  # lets an interrupted run continue where it stopped
    jobs = list(generation_jobs(rules, strategies, seeds))
    for number, (strategy, rule, mr_type, seed) in enumerate(jobs, start=1):
        mr_id = make_mr_id(strategy, rule["rule_id"], mr_type, seed)
        if mr_id in done:
            continue
        prompt = build_generator_prompt(strategy, rule["rule_id"], rule["rule_text"], mr_type)
        answer = ask_fn(GENERATOR_MODEL, prompt, GENERATOR_TEMPERATURE, seed)
        mr, error_type, error_message = parse_mr(answer["text"])
        append_jsonl(out, {
            "mr_id": mr_id,
            "strategy": strategy,
            "rule_id": rule["rule_id"],
            "mr_type": mr_type,
            "seed": seed,
            "model": answer["model"],
            "temperature": answer["temperature"],
            "seconds": answer["seconds"],
            "prompt": prompt,
            "raw_answer": answer["text"],
            "status": "valid" if mr else "schema_failure",
            "error_type": error_type,
            "error_message": error_message,
            "mr": mr,
        })
        print(f"[generation {number}/{len(jobs)}] {mr_id}: {'valid' if mr else 'SCHEMA FAILURE (' + error_type + ')'}")
    return read_jsonl(out)

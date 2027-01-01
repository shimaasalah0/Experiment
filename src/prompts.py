"""Builds the prompts from the template files in the prompts/ folder."""
from pathlib import Path
from string import Template
from typing import get_args

from src.schema import REGION_DESCRIPTIONS, ObjectClass

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
STRATEGIES = ["zero_shot", "few_shot", "cot"]


def load(name):
    return Template((PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8"))


def objects_text():
    return "\n".join(f"- {obj}" for obj in get_args(ObjectClass))


def regions_text():
    return "\n".join(f"- {name}: {meaning}" for name, meaning in REGION_DESCRIPTIONS.items())


def build_generator_prompt(strategy, rule_id, rule_text, mr_type):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    values = {
        "rule_id": rule_id,
        "rule_text": rule_text,
        "mr_type": mr_type,
        "objects": objects_text(),
        "regions": regions_text(),
    }
    common = load("generator_common").substitute(values)
    return load(strategy).substitute(values, common=common)


def mr_fields_text(mr):
    """The MR as one 'field: value' line per field, which is easier for the assessor to read than JSON."""
    return "\n".join(f"- {field}: {value}" for field, value in mr.items())


def build_assessor_prompt(rule_id, rule_text, mr):
    return load("assessor").substitute(
        rule_id=rule_id, rule_text=rule_text, regions=regions_text(), mr_fields=mr_fields_text(mr)
    )


def build_refiner_prompt(rule_id, rule_text, mr_type, mr_json, feedback):
    values = {
        "rule_id": rule_id,
        "rule_text": rule_text,
        "mr_type": mr_type,
        "objects": objects_text(),
        "regions": regions_text(),
    }
    common = load("generator_common").substitute(values)
    return load("refiner").substitute(values, common=common, mr_json=mr_json, feedback=feedback)
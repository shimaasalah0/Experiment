"""Turns a model's raw answer into a checked MR, or records why it could not.

The same extraction is used for every prompting strategy, so the comparison stays fair.
"""
import json
import re

from pydantic import ValidationError

from src.schema import MetamorphicRelation

FINAL_ANSWER = re.compile(r"final answer\s*:", re.IGNORECASE)
THINKING = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)  # reasoning block of "thinking" models such as qwen3


def extract_json(text):
    """Return the first JSON object in the text. For CoT answers, only the part after 'Final answer:' is searched."""
    text = THINKING.sub("", text)
    parts = FINAL_ANSWER.split(text, maxsplit=1)
    if len(parts) == 2:
        text = parts[1]
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text[start:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    return None


def describe_errors(error):
    return "; ".join(
        f"{'.'.join(str(p) for p in err['loc']) or 'MR'}: {err['msg']}" for err in error.errors()
    )


def parse_mr(text):
    """Return (mr_dict, error_type, error_message). error_type is None when the MR is valid."""
    data = extract_json(text)
    if data is None:
        return None, "no_json", "No JSON object was found in the answer"
    try:
        mr = MetamorphicRelation(**data)
    except ValidationError as error:
        return None, "schema_error", describe_errors(error)
    return mr.model_dump(), None, None

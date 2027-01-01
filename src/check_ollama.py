"""Step 5 check: are both models installed, and can the generator write one MR?"""
import pandas as pd

from src.config import ASSESSOR_MODEL, GENERATOR_MODEL, GENERATOR_TEMPERATURE, SEEDS
from src.llm import ask, installed_models
from src.prompts import build_generator_prompt

models = installed_models()
for name in (GENERATOR_MODEL, ASSESSOR_MODEL):
    status = f"installed (digest {models[name][:12]})" if name in models else "MISSING - run: ollama pull " + name
    print(f"{name}: {status}")

rule = pd.read_csv("data/rules.csv").iloc[0]
prompt = build_generator_prompt("zero_shot", rule.rule_id, rule.rule_text, "Addition")
answer = ask(GENERATOR_MODEL, prompt, GENERATOR_TEMPERATURE, SEEDS[0])

print(f"\nAnswer from {answer['model']} (seed {answer['seed']}, {answer['seconds']} s):\n")
print(answer["text"])

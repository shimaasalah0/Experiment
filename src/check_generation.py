"""Generation only (no assessment): a fast check of the schema failure rate after a prompt change.

Run:  python -m src.check_generation --run-dir results/generation_check
"""
import argparse

import pandas as pd

from src.analyze import generation_table
from src.config import SEEDS
from src.generate import run_generation
from src.records import load_rules

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="results/generation_check")
    parser.add_argument("--rules", type=int, default=2, help="number of rules to use (from the top of rules.csv)")
    parser.add_argument("--seeds", type=int, default=1, help="number of seeds to use")
    args = parser.parse_args()
    records = run_generation(args.run_dir, load_rules()[: args.rules], seeds=SEEDS[: args.seeds])
    print("\n" + generation_table(pd.DataFrame(records)).to_string())

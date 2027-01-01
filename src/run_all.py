"""Step 10: the full run. Generation -> assessment (once) -> refinement -> analysis.

Run:  python -m src.run_all                      (full run: 150 generation attempts)
      python -m src.run_all --quick              (small test: 1 seed, 2 rules = 12 attempts)
      python -m src.run_all --run-dir results/run_2027-01-05   (continue an interrupted run)

Everything is saved in the run folder as it happens, so an interrupted run can be continued with --run-dir.
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

from src import config
from src.analyze import write_analysis
from src.assess import run_assessment
from src.generate import run_generation
from src.llm import installed_models
from src.negative_controls import run_controls
from src.prompts import PROMPT_DIR, STRATEGIES
from src.records import load_rules
from src.refine import run_refinement


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_run_info(run_dir, rules, seeds, models):
    path = run_dir / "run_info.json"
    info = {
        "settings": {k: v for k, v in vars(config).items() if k.isupper()},
        "seeds_used": seeds,
        "rules_used": [r["rule_id"] for r in rules],
        "strategies": STRATEGIES,
        "model_digests": {m: models.get(m) for m in (config.GENERATOR_MODEL, config.ASSESSOR_MODEL)},
        "prompt_sha256": {p.name: sha256(p) for p in sorted(PROMPT_DIR.glob("*.txt"))},
        "rules_sha256": sha256("data/rules.csv"),
        "git_commit": git_commit(),
    }
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        changed = [k for k in ("settings", "model_digests", "prompt_sha256", "rules_sha256") if old.get(k) != info[k]]
        if changed:
            raise SystemExit(f"This run folder was started with different {', '.join(changed)}. Start a new run folder instead.")
        old.setdefault("resumed_at", []).append(datetime.now().isoformat(timespec="seconds"))
        info = old
    else:
        info["started_at"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--quick", action="store_true", help="1 seed and 2 rules, to test the pipeline")
    parser.add_argument("--with-controls", action="store_true", help="also assess the negative controls")
    args = parser.parse_args()

    models = installed_models()
    missing = [m for m in (config.GENERATOR_MODEL, config.ASSESSOR_MODEL) if m not in models]
    if missing:
        raise SystemExit("Missing models: " + ", ".join(missing) + ". Run 'ollama pull <name>' first.")

    rules = load_rules()
    seeds = config.SEEDS
    if args.quick:
        rules, seeds = rules[:2], seeds[:1]
    name = ("quick_" if args.quick else "run_") + datetime.now().strftime("%Y-%m-%d_%H%M")
    run_dir = Path(args.run_dir or Path("results") / name)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_run_info(run_dir, rules, seeds, models)
    print(f"Run folder: {run_dir}\n")

    run_generation(run_dir, rules, seeds=seeds)
    run_assessment(run_dir, rules)
    run_refinement(run_dir, rules)
    if args.with_controls:
        run_controls(run_dir, load_rules())
    write_analysis(run_dir)


if __name__ == "__main__":
    main()

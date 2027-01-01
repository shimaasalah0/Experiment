"""Step 11: analysis tables. Reads a run folder and writes CSV tables plus summary.md into <run>/analysis/.

If the human ratings have been filled in (Step 12), it also reports validity, Cohen's kappa,
the gap between the assessor and the human raters, and the statistical tests.

Run:  python -m src.analyze results/<run folder>
"""
import argparse
from pathlib import Path

import pandas as pd

from src.assess import CRITERIA
from src.records import read_jsonl

STRATEGY_ORDER = ["zero_shot", "few_shot", "cot"]


def load_run(run_dir):
    run_dir = Path(run_dir)
    gen = pd.DataFrame(read_jsonl(run_dir / "generation.jsonl"))
    assess = pd.DataFrame(read_jsonl(run_dir / "assessment.jsonl"))
    refine = pd.DataFrame(read_jsonl(run_dir / "refinement.jsonl"))
    return gen, assess, refine


def by_strategy(df):
    return df.set_index("strategy").reindex([s for s in STRATEGY_ORDER if s in set(df["strategy"])])


def pct(part, whole):
    return round(100 * part / whole, 1) if whole else 0.0


def generation_table(gen):
    rows = []
    for strategy, g in gen.groupby("strategy"):
        failures = (g["status"] == "schema_failure").sum()
        rows.append({
            "strategy": strategy,
            "attempts": len(g),
            "schema_valid": (g["status"] == "valid").sum(),
            "schema_failures": failures,
            "no_json": (g["error_type"] == "no_json").sum(),
            "schema_error": (g["error_type"] == "schema_error").sum(),
            "failure_rate_%": pct(failures, len(g)),
        })
    return by_strategy(pd.DataFrame(rows))


def as_bool(value):
    """True/False, or None when there is no decision (pandas may give numpy booleans or NaN)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return bool(value)


def slot_outcomes(gen, assess, refine):
    """One row per generation attempt (slot), with its decision in both conditions."""
    initial = assess[assess["stage"] == "initial"].set_index("mr_id") if len(assess) else pd.DataFrame()
    after = assess[assess["stage"] == "after_refinement"].set_index("mr_id") if len(assess) else pd.DataFrame()
    refined = refine.set_index("mr_id") if len(refine) else pd.DataFrame()
    rows = []
    for _, g in gen.iterrows():
        mr_id = g["mr_id"]
        init = as_bool(initial["accepted"].get(mr_id)) if len(initial) else None
        ref_status = refined["status"].get(mr_id) if len(refined) else None
        ref_status = None if isinstance(ref_status, float) else ref_status
        ref_acc = as_bool(after["accepted"].get(mr_id)) if len(after) else None
        rows.append({
            "mr_id": mr_id,
            "strategy": g["strategy"],
            "rule_id": g["rule_id"],
            "mr_type": g["mr_type"],
            "seed": g["seed"],
            "schema_valid": g["status"] == "valid",
            "initial_accepted": init,
            "initial_failed_criteria": initial["failed_criteria"].get(mr_id) if len(initial) else None,
            "refined_status": ref_status,
            "refined_accepted": ref_acc,
            "accepted_without_loop": init is True,
            "accepted_with_loop": init is True or ref_acc is True,
        })
    return pd.DataFrame(rows)


def assessment_table(slots):
    rows = []
    for strategy, s in slots.groupby("strategy"):
        valid = s[s["schema_valid"]]
        row = {
            "strategy": strategy,
            "schema_valid": len(valid),
            "accepted": (valid["initial_accepted"] == True).sum(),  # noqa: E712
            "rejected": (valid["initial_accepted"] == False).sum(),  # noqa: E712
            "assessment_errors": valid["initial_accepted"].isna().sum(),
        }
        for c in CRITERIA:
            row[f"failed_{c}"] = valid["initial_failed_criteria"].apply(lambda f: isinstance(f, list) and c in f).sum()
        rows.append(row)
    return by_strategy(pd.DataFrame(rows))


def loop_table(slots):
    rows = []
    for strategy, s in slots.groupby("strategy"):
        rejected = s[s["initial_accepted"] == False]  # noqa: E712
        rows.append({
            "strategy": strategy,
            "rejected_initially": len(rejected),
            "refined_schema_valid": (rejected["refined_status"] == "valid").sum(),
            "refined_schema_failures": (rejected["refined_status"] == "schema_failure").sum(),
            "accepted_after_refinement": (rejected["refined_accepted"] == True).sum(),  # noqa: E712
        })
    return by_strategy(pd.DataFrame(rows))


def acceptance_table(slots):
    rows = []
    for strategy, s in slots.groupby("strategy"):
        rows.append({
            "strategy": strategy,
            "attempts": len(s),
            "accepted_without_loop": s["accepted_without_loop"].sum(),
            "accepted_with_loop": s["accepted_with_loop"].sum(),
            "without_loop_%": pct(s["accepted_without_loop"].sum(), len(s)),
            "with_loop_%": pct(s["accepted_with_loop"].sum(), len(s)),
        })
    return by_strategy(pd.DataFrame(rows))


def controls_table(run_dir):
    from src.negative_controls import summarise_controls

    records = read_jsonl(Path(run_dir) / "negative_controls.jsonl")
    return summarise_controls(records) if records else None


# ---------- human ratings (Step 12) ----------

def cohen_kappa(a, b):
    a, b = pd.Series(a).astype(int).values, pd.Series(b).astype(int).values
    n = len(a)
    if n == 0:
        return float("nan")
    observed = (a == b).mean()
    p_a, p_b = a.mean(), b.mean()
    expected = p_a * p_b + (1 - p_a) * (1 - p_b)
    return round((observed - expected) / (1 - expected), 3) if expected < 1 else 1.0


def load_ratings(run_dir):
    folder = Path(run_dir) / "ratings"
    files = [folder / "rater1.csv", folder / "rater2.csv", folder / "key.csv", folder / "sampled_slots.csv"]
    if not all(f.exists() for f in files):
        return None
    r1, r2 = (pd.read_csv(f, encoding="utf-8-sig") for f in files[:2])
    if r1[CRITERIA].isna().any().any() or r2[CRITERIA].isna().any().any():
        return None  # ratings not finished yet
    key = pd.read_csv(files[2], encoding="utf-8-sig")
    slots = pd.read_csv(files[3], encoding="utf-8-sig")["mr_id"].tolist()
    items = key.copy()
    for name, r in (("r1", r1), ("r2", r2)):
        r = r.set_index("item_id")
        for c in CRITERIA:
            items[f"{name}_{c}"] = items["item_id"].map(r[c]).astype(int)
        items[f"{name}_accept"] = items[[f"{name}_{c}" for c in CRITERIA]].all(axis=1)
    items["valid"] = items["r1_accept"] & items["r2_accept"]
    return items, slots


def human_analysis(run_dir, slots_df, assess):
    loaded = load_ratings(run_dir)
    if loaded is None:
        return None
    from scipy.stats import binomtest, chi2_contingency

    items, sampled = loaded
    out = {}

    # agreement between the two raters
    rows = [{"measure": "overall decision", "kappa": cohen_kappa(items["r1_accept"], items["r2_accept"])}]
    rows += [{"measure": c, "kappa": cohen_kappa(items[f"r1_{c}"], items[f"r2_{c}"])} for c in CRITERIA]
    out["rater_agreement"] = pd.DataFrame(rows).set_index("measure")

    # assessor versus human raters (the main finding)
    stage = items["version"].map({"initial": "initial", "refined": "after_refinement"})
    decisions = assess.set_index(["mr_id", "stage"])["accepted"]
    items["assessor_accept"] = [decisions.get((m, s)) for m, s in zip(items["mr_id"], stage)]
    known = items.dropna(subset=["assessor_accept"])
    known_accept = known["assessor_accept"].astype(bool)
    out["assessor_vs_humans"] = pd.DataFrame([{
        "items": len(known),
        "assessor_accepted": known_accept.sum(),
        "humans_valid": known["valid"].sum(),
        "assessor_accepted_but_invalid": (known_accept & ~known["valid"]).sum(),
        "assessor_rejected_but_valid": (~known_accept & known["valid"]).sum(),
        "kappa_assessor_vs_humans": cohen_kappa(known_accept, known["valid"]),
    }])

    # validity of each method, over the sampled slots (schema failures count as not valid)
    valid_item = items.set_index(["mr_id", "version"])["valid"]
    s = slots_df[slots_df["mr_id"].isin(sampled)].copy()
    s["valid_without_loop"] = [bool(valid_item.get((m, "initial"), False)) for m in s["mr_id"]]
    s["valid_with_loop"] = [
        bool(valid_item.get((m, "initial"), False)) if acc is True else bool(valid_item.get((m, "refined"), False))
        for m, acc in zip(s["mr_id"], s["initial_accepted"])
    ]
    rows = []
    for strategy, g in s.groupby("strategy"):
        rows.append({
            "strategy": strategy,
            "slots": len(g),
            "valid_without_loop": g["valid_without_loop"].sum(),
            "valid_with_loop": g["valid_with_loop"].sum(),
            "without_loop_%": pct(g["valid_without_loop"].sum(), len(g)),
            "with_loop_%": pct(g["valid_with_loop"].sum(), len(g)),
        })
    out["validity"] = by_strategy(pd.DataFrame(rows))

    # tests: strategies compared (chi-square), loop compared within each strategy (McNemar, exact)
    tests = []
    for condition in ("without_loop", "with_loop"):
        table = [[g[f"valid_{condition}"].sum(), (~g[f"valid_{condition}"]).sum()] for _, g in s.groupby("strategy")]
        try:
            chi2, p, dof, expected = chi2_contingency(table)
            note = "some expected counts < 5: interpret with care" if (expected < 5).any() else ""
            tests.append({"test": f"chi-square, strategies ({condition})", "statistic": round(chi2, 3), "p_value": round(p, 4), "note": note})
        except ValueError as error:
            tests.append({"test": f"chi-square, strategies ({condition})", "statistic": None, "p_value": None, "note": str(error)})
    for strategy, g in s.groupby("strategy"):
        b = (g["valid_without_loop"] & ~g["valid_with_loop"]).sum()
        c = (~g["valid_without_loop"] & g["valid_with_loop"]).sum()
        p = binomtest(int(min(b, c)), int(b + c), 0.5).pvalue if b + c else 1.0
        tests.append({"test": f"McNemar exact, loop effect ({strategy})", "statistic": f"b={b}, c={c}", "p_value": round(p, 4), "note": ""})
    out["tests"] = pd.DataFrame(tests).set_index("test")
    return out


# ---------- output ----------

def markdown_table(df):
    df = df.reset_index() if df.index.name else df
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    line = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, line, *body])


def write_analysis(run_dir):
    run_dir = Path(run_dir)
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    gen, assess, refine = load_run(run_dir)
    if gen.empty:
        print("No generation records yet.")
        return
    slots = slot_outcomes(gen, assess, refine)
    sections = []
    human = human_analysis(run_dir, slots, assess)
    if human:  # the assessor-human gap is the main finding, so it comes first
        sections += [
            ("Assessor versus human raters", human["assessor_vs_humans"]),
            ("Validity (both raters accept all three criteria)", human["validity"]),
            ("Agreement between the two raters (Cohen's kappa)", human["rater_agreement"]),
            ("Statistical tests", human["tests"]),
        ]
    controls = controls_table(run_dir)
    if controls is not None:
        sections.append(("Negative controls", controls))
    sections += [
        ("Generation: attempts and schema failures", generation_table(gen)),
        ("Initial assessment (each MR assessed once)", assessment_table(slots)),
        ("Refine loop", loop_table(slots)),
        ("Assessor acceptance without and with the loop", acceptance_table(slots)),
    ]
    slots.to_csv(out / "slot_outcomes.csv", index=False)
    text = [f"# Results for {run_dir.name}\n"]
    if not human:
        text.append("_Human ratings not filled in yet: validity and kappa are not shown._\n")
    for title, table in sections:
        table.to_csv(out / (title.split(" (")[0].split(":")[0].lower().replace(" ", "_") + ".csv"))
        text += [f"## {title}\n", markdown_table(table), ""]
    (out / "summary.md").write_text("\n".join(text), encoding="utf-8")
    print(f"Analysis written to {out / 'summary.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    write_analysis(parser.parse_args().run_dir)

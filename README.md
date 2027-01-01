# Experiment: LLM-generated metamorphic relations for AV object detection

Code for the PSM experiment *Empirical Study on LLM-Generated Metamorphic Relations for Autonomous Vehicle Object Detection* (UTM, 2026/2027).

An LLM (Llama 3.1 8B) writes metamorphic relations (MRs) from traffic rules with three prompting strategies
(zero-shot, few-shot, chain-of-thought). A second LLM (Qwen 2.5 7B) assesses each MR once; in the "with loop"
condition a rejected MR is refined once with the assessor's feedback. Two human raters decide which MRs are valid.

## Setup

1. Install [Ollama](https://ollama.com) and pull the models: `ollama pull llama3.1:8b` and `ollama pull qwen2.5:7b`
2. `python -m venv .venv` then `.venv\Scripts\activate` (Windows)
3. `pip install -r requirements.txt`

## Running

| What | Command |
|---|---|
| Check the code (no Ollama needed) | `python -m pytest tests -v` |
| Check Ollama and see one MR | `python -m src.check_ollama` |
| Test the assessor with control MRs | `python -m src.negative_controls --run-dir results/controls_v1` |
| Small test run (12 attempts) | `python -m src.run_all --quick` |
| Full run (150 attempts) | `python -m src.run_all` |
| Continue an interrupted run | `python -m src.run_all --run-dir results/<run folder>` |
| Rating sheets for the human raters | `python -m src.export_ratings results/<run folder>` |
| Tables (again, after ratings are filled in) | `python -m src.analyze results/<run folder>` |

## Files

| Path | Contents |
|---|---|
| `data/rules.csv` | The five traffic rules (R1 Vienna Convention; R2 to R5 MUTCD 11th Edition) |
| `data/negative_controls.json` | 25 control MRs: one good and four with a known flaw for each rule |
| `prompts/` | The prompt templates exactly as sent to the models |
| `src/schema.py` | The MR format (9 fields, 8 object classes, 6 regions) |
| `src/config.py` | Models, temperatures, seeds |
| `src/generate.py`, `assess.py`, `refine.py` | Generation, assessment (once per MR), refinement (once) |
| `src/analyze.py` | Tables written to `results/<run>/analysis/summary.md` |
| `results/` | Every run: every prompt, raw answer and decision, including failures |

Nothing is discarded: every generation attempt, schema failure, assessment and refinement is kept in the run folder.

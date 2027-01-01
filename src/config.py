"""Experiment settings, kept in one place so they can be reported in Chapter 3."""

GENERATOR_MODEL = "llama3.1:8b"   # writes and refines the MRs
ASSESSOR_MODEL = "qwen3:8b"       # judges the MRs (a different model family). Chosen with the negative controls:
                                  # qwen2.5:7b got 13/25 (prompt v1); qwen3:8b got 22/25 (prompt v2, thinking on)

GENERATOR_TEMPERATURE = 0.7       # some randomness, so different seeds give different MRs
ASSESSOR_TEMPERATURE = 0.0        # no randomness, so the same MR always gets the same judgement

SEEDS = [42, 43, 44, 45, 46]      # 5 seeds -> 5 rules x 3 strategies x 2 MR types x 5 seeds = 150 MRs
CONTEXT_LENGTH = 4096             # tokens the model can read and write in one call
ASSESSOR_SEED = 0                 # fixed, so repeated assessments of the same MR are identical

"""Numeric defaults of SAEBench's first-letter absorption evaluation (https://github.com/adamkarvonen/SAEBench,
sae_bench/evals/absorption), used here as fixed protocol constants. This file holds values only, not SAEBench code.
The SAEBench adapter (helper code ported from SAEBench) is not included in this repository; see README.md,
section "SAEBench adapter"."""
LETTERS = "abcdefghijklmnopqrstuvwxyz"
# k-sparse probing and probe filter (SAEBench absorption eval defaults)
F1_JUMP_THRESHOLD, MAX_K, MIN_GT_PROBE_F1 = 0.03, 10, 0.6
KSP_L1, KSP_BATCH, KSP_EPOCHS = 0.01, 4096, 50

ADAPTER_MISSING = ("This step needs the SAEBench adapter (phase4/saebench_port.py and phase4/absorption.py), which is not "
                   "included in this repository because SAEBench has no license yet. See README.md, section "
                   "\"SAEBench adapter\".")

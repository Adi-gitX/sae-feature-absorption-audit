# Phase 4 protocol: real-LM transfer (fixed before any test seed was run)

Written 2026-12-12 (IST) after data preparation and the validation-only lambda calibration, before tuning/test runs.

## Model, data, SAE
* Model: EleutherAI/pythia-160m-deduped, residual stream after block 8 (TransformerLens `blocks.8.hook_resid_post`,
  HF `hidden_states[9]`), d = 768. Plain HuggingFace transformers, float32, CPU.
* Screening (results/sweep70.log, results/sweep160.log): SAEBench requires >= 20 letters whose ground-truth first-letter
  probe has test F1 > 0.6. Pythia-70M-deduped reaches at most 7 letters at any layer (0-5), so it cannot be scored;
  Pythia-160M-deduped layer 8 (the SAEBench / notebook setting) reaches 24 (screen on 50% of the vocabulary).
* Corpus: NeelNanda/pile-10k (The Pile, Pythia's training distribution). Documents split 9,000 train / 1,000 held out.
  Context 128 (BOS + 127 tokens); the BOS position is excluded from SAE training and evaluation.
  ~1.65M training tokens (one epoch, no repetition), 100k held-out tokens for FVU / L0 / dead latents,
  128 held-out sequences (16,384 tokens) for CE loss.
* Activations scaled by one constant so that E||s x||^2 = d (SAELens convention); FVU is scale invariant; latents are
  reported in raw units (scale folded in) for the absorption metric.
* SAE: BatchTopK, m = 2048 (2.7x), k = 32, AuxK (k_aux 32, coef 1/32, dead after 100 steps), Adam lr 1e-3 (x0.1 for
  the last 20%), batch 1024, 1,500-1,600 steps, decoder rows renormalised every step, b_dec initialised to the mean of
  16k training tokens, penalty warm-up 200 steps. Penalties and controls are the exact synthetic-study implementations
  (src/saes.py); phase4/fast_sae.py computes identical gradients faster (tests/test_phase4.py).

## Metrics
* Primary: SAEBench first-letter absorption, `mean_absorption_fraction` averaged over letters whose GT probe F1 > 0.6
  (port of sae_bench/evals/absorption, defaults unchanged; this port, the SAEBench adapter, is not included in the public repository, see README.md). Also reported:
  SAEBench full-absorption rate (Chanin et al. 2024 style), mean number of split features.
* FVU, L0, dead-latent fraction (no firing on 100k held-out tokens), CE loss recovered
  = (CE_zero - CE_SAE)/(CE_zero - CE_clean), patching all non-BOS positions at block 8; zero ablation replaces them by 0.

## Selection (validation seed 100 only)
* Grid centre for each penalty = synthetic selected lambda x (R_syn / R_real), R = ||grad Omega|| / ||grad recon|| on a
  300-step BatchTopK SAE (phase4/calibrate.py, results/phase4_calibration.json); grid = centre x {0.3, 1, 3, 10}.
* Rule (same as synthetic): lowest validation absorption subject to FVU <= 1.25 x BatchTopK validation FVU.
* All controls use CoDI's selected lambda.

## Test
* Seeds 0-4, eight arms: BatchTopK, CoDI, UniDI_matched, ExDI_matched, CoDI_shuffled_gm, CoDI_freq, OrtSAE, C2R.
* Statistics: per-arm means with bootstrap 95% CIs; paired (by seed) bootstrap 95% CIs of CoDI minus each arm;
  two-sided Wilcoxon signed-rank with Holm correction over the four Gate-2 controls (and separately over the
  three reference arms BatchTopK/OrtSAE/C2R). NOTE: with n = 5 the smallest attainable two-sided Wilcoxon p is
  0.0625, so the Wilcoxon test cannot reach 0.05; Gate 2 therefore uses the paired bootstrap CI plus seed consistency.

## Gate 2 (decision rule)
* PASS (mechanism transfers): CoDI absorption lower than each of UniDI_matched, ExDI_matched, CoDI_shuffled_gm and
  CoDI_freq, with every paired bootstrap 95% CI excluding zero and CoDI lower on at least 4 of 5 seeds for each.
* PARTIAL: CoDI lower than BatchTopK (CI excludes zero) but at least one control criterion fails.
* FAIL: CoDI not lower than BatchTopK (CI includes zero or reversed).
* FVU and CE loss recovered are reported for every arm regardless of the verdict.

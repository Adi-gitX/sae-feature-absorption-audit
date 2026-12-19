#!/usr/bin/env bash
# Reproduce "What Does Feature Absorption Measure? An Inference-Time Intervention Audit of 32 Language-Model SAEs".
#   bash RUN_ALL.sh paper   (default) regenerate ledger, macros, tables, figures, PDF and the number audit from the shipped raw results
#   bash RUN_ALL.sh full    first re-run every experiment (downloads public checkpoints; CPU only, many CPU-hours), then do "paper"
# The optional GPU notebook gpu_ready/train_channel2_sae_colab.ipynb is UNEXECUTED and is NOT part of this pipeline.
set -euo pipefail
cd "$(dirname "$0")"
bash scripts/decompress_results.sh   # restore the gzip-compressed raw result files (confirmatory_p2_saebench.json, evergreen_autopsy.json, evergreen_autopsy3.json, confirmatory_p1_planted.json, evergreen_autopsy2.json)
MODE="paper"; if [ $# -ge 1 ]; then MODE="$1"; fi
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
PY=.venv/bin/python
export PYTHONHASHSEED=0

if [ "$MODE" = "full" ]; then
  # Experiment 1 (synthetic decoder surgery) and Experiment 2 (planted channels)
  $PY experiments/confirmatory_expA_controls.py
  $PY experiments/confirmatory_p1_planted.py
  # Experiment 3: 18 SAEBench Pythia-160M SAEs, then 8 SAEBench Gemma-2-2B SAEs (see CHECKPOINTS.json)
  $PY scripts/confirm_download.py
  $PY experiments/confirmatory_p2_saebench.py
  $PY scripts/confirm_download_gemma.py
  $PY scripts/confirm_gemma_prepare.py
  MODEL_TAG=gemma $PY experiments/confirmatory_p2_saebench.py
  # CoDI vs BatchTopK autopsy (requires the CoDI/BatchTopK SAEs of the earlier study in evergreen_ckpt/) and r_ij
  for s in "" 2 3 4; do $PY experiments/evergreen_autopsy$s.py; done
  $PY experiments/evergreen_self_blinding.py
  $PY scripts/confirm_p2_analyze.py
  # Experiment 4: FPR-matched C2 specificity and the WordNet semantic hierarchy
  $PY experiments/v3_c2_specificity.py
  $PY experiments/v3_semantic_build_words.py
  for a in pythia gemma analyze; do $PY experiments/v3_semantic_hierarchy.py $a; done
  # Experiment 5: frozen-decoder pursuit (4k/16k), then depth replication and 65k pursuit
  $PY experiments/v3_pursuit.py
  $PY scripts/v4_gemma_multilayer_prepare.py
  $PY experiments/v4_multilayer.py 5 12 20
  $PY experiments/v4_multilayer.py analyze
  $PY experiments/v4_pursuit_65k_summary.py
  # Experiment 6: encoder-decoder re-alignment (+ NNLS refit), semantic refit, per-letter events, paired bootstrap CIs
  for a in pythia gemma semantic_pythia semantic_gemma; do $PY experiments/v4_encoder_realignment.py $a; done
  $PY scripts/v4_realignment_summary.py
  for m in pythia gemma; do $PY experiments/v5_semantic_refit.py $m; done
  for m in pythia gemma; do $PY experiments/v5_realign_letter_events.py $m; done
  $PY experiments/v5_bootstrap_cis.py
  # Final polish: held-out probe-selection validation (26 SAEBench SAEs; Gemma also with split seeds 1, 2) and the
  # NNLS baseline-fairness consolidation of the stored Experiment 5/6 runs (no new inference)
  for m in pythia gemma; do $PY experiments/v5_probe_bias_validation.py $m; done
  for s in 1 2; do SPLIT_SEED=$s $PY experiments/v5_probe_bias_validation.py gemma; done
  $PY experiments/v5_nnls_baseline_fairness.py

  # Analyses added in the December revision: probe recall on non-event prompts, non-negative OMP at the encoder's L0, g_j on re-alignment events
  $PY experiments/v6_nonabsorbed_recall.py
  for m in pythia gemma; do $PY experiments/v6_omp_pursuit.py $m; done
  for m in pythia gemma; do $PY experiments/v6_gj_events.py $m; done
fi

# Paper: ledger -> macros/tables -> figures -> PDF -> audit
$PY paper_v5/build_verified_ledger.py
(cd paper_v5 && ../$PY make_tex_numbers.py && ../$PY make_figures.py)
# Macros and tables of the December revision (numbers_v3.tex, tables/v6_omp.tex, tables/v6_gj.tex) from results/v6_*.json
$PY paper/make_numbers_v6.py
(cd paper_v5 && pdflatex -interaction=nonstopmode main.tex >/dev/null && bibtex main >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null)
$PY paper_v5/audit_paper_numbers.py
# Check that the December-revision macros and tables regenerate byte-identically
$PY paper/make_numbers_v6.py --check

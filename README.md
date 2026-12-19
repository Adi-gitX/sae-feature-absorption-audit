# What Does Feature Absorption Measure? An Inference-Time Intervention Audit of 32 Language-Model SAEs

**Author:** Adithya Kammati (Newton School of Technology, Rishihood University, India) · [@Adi-gitX](https://github.com/Adi-gitX)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25189334.svg)](https://doi.org/10.5281/zenodo.25189334)

**Status:** preprint, revised December 2026 after an external pre-submission review (supersedes the revision of 15 Dec 2026); archived on Zenodo (the concept DOI always resolves to the latest version), [doi:10.5281/zenodo.25189334](https://doi.org/10.5281/zenodo.25189334). Paper: [`paper/main.pdf`](paper/main.pdf) (LaTeX source in [`paper/source/`](paper/source/)).

## Abstract

Feature absorption, where a sparse autoencoder (SAE) latent for a general concept stays silent because more specific latents have taken over, is a standard SAEBench metric and the target of a growing family of remedies. We ask what this metric measures on real language models. By inference-time interventions on the frozen SAE (counterfactual re-encodings; no SAE is trained or modified) we split every full-absorption event into three channels: absorber crowding (C1), encoder recall failure while the parent concept is still linearly present (C2), and a residual (C3); a permuted-cosine null with a closed-form floor estimates, at the population level, how many of the metric's hits chance alone produces. On planted ground truth the diagnostic recovers the correct channel in 96.4%-100% of events. On 32 official SAEs of Pythia-160M and Gemma-2-2B (six architectures, 4k-65k latents, three depths), removing the absorber restores the parent latent on the first-letter task in at most 1.75% of events in any one SAE, yet a probe held to the latent's own false-positive rate detects on average 91.4% (Pythia) and 98.7% (Gemma) of them, against 99.2% and 99.4% of the same letter's prompts on which the latent fires. This is consistent with a decoder-orthogonality penalty we trained in a preliminary study leaving absorption unchanged. The frozen-decoder pursuit rules we tested do not undo absorption either: at matched L0, matching pursuit raises full absorption on all 17 SAEs, and orthogonal matching pursuit, which reconstructs at least as well as the SAE's own encoder on 17 of 17 SAEs, restores the parent latent on at most 10.1% of events. A label-free, zero-retraining repair that re-aligns each encoder row with its own decoder row and refits magnitudes by non-negative least squares restores the parent latent on 27.2% of events (pooled over the 8 BatchTopK and JumpReLU SAEs; 95% CI over letters [24.1, 31.3]) at an FVE cost of 2.3-7.0 points; on the 65k SAEs it restores 14.2%-33.5% of events, against 0.1%-3.2% for semi-amortized pursuit. Most events persist, and on the WordNet task full absorption does not fall. Consistent with our bound, every restored event has a positive decoder read-out beyond the encoder row; that condition holds on almost all events, so the bound does not explain why most persist. On the first-letter task, the events the metric registers are mostly labeled encoder recall failures and rarely absorber crowding, and a frozen dictionary can only partly undo them. Our tests intervene on trained SAEs without retraining them, so they do not show how training produced the encoder, and our intervals do not cover variation across SAE training runs.

## Headline results

All numbers are generated from the raw result files by `paper_v5/build_verified_ledger.py` and checked by `paper_v5/audit_paper_numbers.py`.

| Claim | Result |
|---|---|
| SAEs audited (no SAE trained for any real-LM result) | 32 official checkpoints (18 SAEBench Pythia-160M L8, 8 SAEBench Gemma-2-2B L12, 6 Gemma Scope L5/L12/L20); full-absorption events: 38,250 (Pythia), 9,467 (Gemma SAEBench), 8,383 (Gemma Scope) |
| Planted-ground-truth recovery of the correct channel | 96.4%-100% of events |
| C1 (absorber crowding): absorber subtraction restores the parent latent | at most 1.75% of events in any SAE (held-out main-latent selection: at most 2.07%) |
| Largest combined C1 share in any SAE (adds probe-orthogonal removal; Pythia 4k Matryoshka) | 15.3%; pooled over Pythia 2.3%, Gemma 0.2%, Gemma Scope 0.23% |
| C2 (encoder recall failure, parent still decodable): probe at the latent's own FPR detects | 91.4% (Pythia) / 98.7% (Gemma SAEBench) of events, against 99.2% / 99.4% of the same letter's prompts on which the latent fires |
| Frozen-decoder pursuit | matching pursuit raises full absorption on all 17 SAEs tested at matched L0; orthogonal matching pursuit reconstructs at least as well as the encoder on 17 of 17 SAEs and restores the parent latent on at most 10.1% of events |
| Encoder-decoder re-alignment + NNLS refit, restoration of the parent latent | 27.2% of events at beta=1, pooled over the 8 BatchTopK and JumpReLU SAEs (95% CI [24.1, 31.3]), FVE cost 2.3-7.0 points; 20.7% at beta=0.5 (95% CI [18.4, 24.1]), FVE cost 0.6-3.6 points |
| Re-alignment vs. pursuit at 65k (BatchTopK/JumpReLU) | re-alignment restores 14.2%-33.5% of events, semi-amortized FISTA 0.1%-3.2%, matching pursuit 0.8%-3.5% |
| Decoder read-out g_j on re-alignment events (8 BatchTopK/JumpReLU SAEs) | some main latent has g_j > 0 on 96.3%-99.9% of events; no restored event lacks a positive g_j |

The claims are scoped to what the inference-time interventions establish: C1 tests *absorber crowding* on a frozen SAE; it does not rule out learned representational absorption (paper Section 2 and Limitations). The permutation null is a population-level estimate of the share of metric hits expected by chance, not an individual-event false-positive rate. Gemma main-latent selection is sensitive to the SAEBench k-selection rule (Appendix C.3, held-out validation), so per-SAE Gemma rates carry several points of selection uncertainty.

## Quickstart

```bash
git clone https://github.com/Adi-gitX/sae-feature-absorption-audit.git && cd sae-feature-absorption-audit
bash RUN_ALL.sh paper   # a few minutes on CPU: ledger -> macros/tables -> figures -> PDF -> number audit (ends with PASS), then the check of the December-revision macros and tables
bash RUN_ALL.sh full    # re-runs every experiment from public checkpoints first (CPU only, many CPU-hours, tens of GB of downloads); needs the SAEBench adapter, which is not included (see below)
```

`RUN_ALL.sh` creates `.venv` from `requirements.txt` (66 pinned packages; Python 3.13, CPU PyTorch) and needs TeX Live (`pdflatex`, `bibtex`). Five large raw-result files are stored as `results/*.json.gz` and restored byte-identically by `scripts/decompress_results.sh` (called by `RUN_ALL.sh`).

## Layout

| Path | Contents |
|---|---|
| `paper/` | author-identified preprint PDF and its LaTeX source (arXiv-ready); `paper/make_numbers_v6.py` builds the macros and tables added in the December revision |
| `paper_v5/` | paper build directory: `main.tex`, ledger `verified_numbers.json`, generated `numbers.tex` and `numbers_v3.tex`, tables, figures, and the four paper scripts |
| `paper_scripts/` | links to `build_verified_ledger.py`, `make_tex_numbers.py`, `make_figures.py`, `audit_paper_numbers.py` |
| `experiments/`, `scripts/`, `src/`, `phase4/`, `tests/` | all experiment code except the SAEBench adapter (see [SAEBench adapter](#saebench-adapter-not-included)); the shared three-channel diagnostic is `experiments/confirm_channels.py` |
| `results/` | raw result JSONs (per-event rows) and run logs read by the ledger, including `v5_probe_bias_validation_*.json`, `v5_nnls_baseline_fairness.json` and the December-revision outputs `v6_nonabsorbed_recall.json`, `v6_omp_{pythia,gemma}.json` and `v6_gj_{pythia,gemma}.json`; no activation caches |
| `CHECKPOINTS.json` | the 32 official SAE checkpoints: Hugging Face repo, file, revision, SHA-256, layer, width, architecture, measured L0/FVE |
| `confirm_cache/`, `phase4_cache/` | small metadata JSONs only (official SAEBench scores, configs) |
| `gpu_ready/` | optional GPU notebook (see below) |

## Optional GPU notebook: UNEXECUTED

`gpu_ready/train_channel2_sae_colab.ipynb` is an **unexecuted optional extension**. It has never been run (0 outputs, 0 executed cells) and **no number, table or figure in the paper comes from it**. It proposes training Pythia-160M SAEs from scratch with an encoder-decoder alignment objective as future work.

## SAEBench adapter: not included

The absorption metric audited here is SAEBench's first-letter absorption evaluation from the upstream SAEBench repository, https://github.com/adamkarvonen/SAEBench (`sae_bench/evals/absorption`). **The adapter that computes the standard absorption score through SAEBench is not included in this repository, because upstream SAEBench has no license yet. It will be added once the license allows.** The adapter is two files: `phase4/saebench_port.py` (SAEBench's vocabulary filter, in-context prompt builder and multi-probe trainer, ported) and `phase4/absorption.py` (SAEBench's dense k-sparse probing and absorption calculation, ported). `phase4/saebench_constants.py` keeps only SAEBench's numeric defaults (thresholds, maximum k, probe settings), not its code. A script that needs the adapter stops with a message pointing to this section.

Runs without the adapter (checked on a clean copy of this repository):

* `bash RUN_ALL.sh paper`: `paper_v5/build_verified_ledger.py`, `paper_v5/make_tex_numbers.py` (`paper_v5/numbers.tex` and all 21 tables in `paper_v5/tables/`), `paper_v5/make_figures.py` (all 7 figures), the LaTeX build and `paper_v5/audit_paper_numbers.py`, all from the shipped result files; it ends with PASS and regenerates the ledger, macros and tables byte-identically.
* Experiments 1 and 2 (synthetic): `experiments/confirmatory_expA_controls.py`, `experiments/confirmatory_p1_planted.py`.
* Analyses of the stored results: `scripts/confirm_p2_analyze.py`, `experiments/v3_semantic_hierarchy.py analyze`, `experiments/v4_multilayer.py analyze`, `experiments/v4_pursuit_65k_summary.py`, `scripts/v4_realignment_summary.py`, `experiments/v5_bootstrap_cis.py`, `experiments/v5_nnls_baseline_fairness.py`, `experiments/v6_nonabsorbed_recall.py` and `paper/make_numbers_v6.py`.
* `bash RUN_ALL.sh paper` also regenerates `numbers_v3.tex`, `tables/v6_omp.tex` and `tables/v6_gj.tex` with `paper/make_numbers_v6.py` and checks that they are byte-identical to the shipped copies.
* `tests/test_phase4.py` (its test of the ported absorption rules is skipped).

Do not use the adapter, but were not re-run for this check (they download checkpoints): `scripts/confirm_download.py`, `scripts/confirm_download_gemma.py`.

Run without the adapter, but need first-letter probing data that only the adapter can build (these caches are not shipped):

* `experiments/confirmatory_p2_saebench.py` (Experiment 3; Pythia needs `phase4_cache/probe_data.pt` from `phase4/prepare.py`, Gemma needs `confirm_cache/gemma/probe_data.pt` from `scripts/confirm_gemma_prepare.py`), and the scripts that reuse that data: `experiments/v3_c2_specificity.py`, `experiments/v3_pursuit.py`, `experiments/v4_encoder_realignment.py`, `experiments/v5_semantic_refit.py`, `experiments/v5_realign_letter_events.py`, `experiments/v5_probe_bias_validation.py`, `experiments/v6_omp_pursuit.py` and `experiments/v6_gj_events.py`.
* `experiments/v3_semantic_hierarchy.py pythia|gemma` (it also trains its semantic probes with the adapter's probe trainer unless `v3_cache/semantic_{pythia,gemma}.pt` exists).
* `experiments/v4_multilayer.py 5 12 20` (needs `v4_cache/` from `scripts/v4_gemma_multilayer_prepare.py`).

Need the adapter: `phase4/prepare.py`, `phase4/layer_sweep.py`, `phase4/run.py` (and with it `phase4/pipeline.sh` and `experiments/evergreen_pythia_train.py`), `scripts/confirm_gemma_prepare.py`, `scripts/v4_gemma_multilayer_prepare.py`, `scripts/confirm_validate_dense_port.py`, and the CoDI autopsy (`experiments/evergreen_autopsy.py`, `evergreen_autopsy2.py` to `evergreen_autopsy5.py`, `evergreen_autopsy_v2.py`, and `experiments/evergreen_self_blinding.py pythia`), which also needs the unreleased CoDI SAEs. `bash RUN_ALL.sh full` therefore does not complete without the adapter.

## Notes

* All reported experiments ran on CPU (8 cores, no GPU); no SAE was trained for any real-LM result.
* Gemma-2-2B weights were loaded from the ungated mirror `unsloth/gemma-2-2b` (bit-identity with `google/gemma-2-2b` not verified; the official SAEs reproduce their released L0 on these activations).
* The CoDI/BatchTopK autopsy (Appendix F) uses small SAEs from an earlier study that are not public checkpoints; its raw results are shipped in `results/evergreen_autopsy*`.
* Anonymous venue builds (NeurIPS / ICML templates) are kept out of this repository.

## Citation

```bibtex
@misc{kammati2026absorption,
  title     = {What Does Feature Absorption Measure? An Inference-Time Intervention Audit of 32 Language-Model SAEs},
  author    = {Kammati, Adithya},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25189334},
  url       = {https://doi.org/10.5281/zenodo.25189334},
  note      = {Preprint (revised December 2026). Code and data: https://github.com/Adi-gitX/sae-feature-absorption-audit}
}
```

## License

Code: MIT (see `LICENSE`). Third-party SAE checkpoints and models are used under their own licenses.

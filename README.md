# What Does Feature Absorption Measure? A Causal Audit of 32 Language-Model SAEs

**Author:** Adithya Kammati (Newton School of Technology, Rishihood University, India) · [@Adi-gitX](https://github.com/Adi-gitX)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25189335.svg)](https://doi.org/10.5281/zenodo.25189335)

**Status:** preprint, frozen 13 Dec 2026; archived on Zenodo, [doi:10.5281/zenodo.25189335](https://doi.org/10.5281/zenodo.25189335). Paper: [`paper/main.pdf`](paper/main.pdf) (LaTeX source in [`paper/source/`](paper/source/)).

## Abstract

Feature absorption, where a sparse autoencoder (SAE) latent for a general concept stays silent because more specific latents have taken over, is a standard SAEBench metric and the target of a growing family of remedies. We ask what this metric measures on real language models. By counterfactual tests on the frozen SAE we split every full-absorption event into three channels: inference-time absorber crowding (C1), encoder recall failure while the parent concept is still linearly present (C2), and a residual (C3); a permuted-cosine null with a closed-form floor estimates, at the population level, how many of the metric's hits chance alone produces. On planted ground truth the diagnostic recovers the correct channel in 96.4%-100% of events. On 32 official SAEs of Pythia-160M and Gemma-2-2B (six architectures, 4k-65k latents, three depths), removing the absorber restores the parent latent in at most 1.75% of events, yet a probe held to the latent's own false-positive rate detects 91.4%-98.7% of them. This is consistent with decoder orthogonality leaving absorption unchanged. Frozen-decoder sparse pursuit fails too: at matched L0, matching pursuit raises full absorption on all 17 SAEs tested. A label-free, zero-retraining repair that re-aligns each encoder row with its own decoder row and refits magnitudes by non-negative least squares restores the parent latent on 27.2% of events (95% CI [24.1, 31.3]) at a small FVE cost, 7.9-159x more than pursuit at 65k. As our bound predicts, it leaves most events and the semantic hierarchy unrepaired. On real LMs, the events the metric registers are mostly labelled encoder recall failures and rarely inference-time crowding, and a frozen dictionary can only partly undo them.

## Headline results

All numbers are generated from the raw result files by `paper_v5/build_verified_ledger.py` and checked by `paper_v5/audit_paper_numbers.py`.

| Claim | Result |
|---|---|
| SAEs audited (no SAE trained for any real-LM result) | 32 official checkpoints (18 SAEBench Pythia-160M L8, 8 SAEBench Gemma-2-2B L12, 6 Gemma Scope L5/L12/L20); full-absorption events: 38,250 (Pythia), 9,467 (Gemma SAEBench), 8,383 (Gemma Scope) |
| Planted-ground-truth recovery of the correct channel | 96.4%-100% of events |
| C1 (inference-time absorber crowding): absorber subtraction restores the parent latent | at most 1.75% of events in any SAE (held-out main-latent selection: at most 2.07%) |
| Largest combined C1 share in any SAE (adds probe-orthogonal removal; Pythia 4k Matryoshka) | 15.3%; pooled over Pythia 2.3%, Gemma 0.2%, Gemma Scope 0.23% |
| C2 (encoder recall failure, parent still decodable): probe at the latent's own FPR detects | 91.4% (Pythia) / 98.7% (Gemma SAEBench) of events |
| Frozen-decoder pursuit | matching pursuit raises full absorption on all 17 SAEs tested at matched L0 |
| Encoder-decoder re-alignment + NNLS refit, restoration of the parent latent | 27.2% of events at beta=1 (95% CI [24.1, 31.3]); 20.7% at beta=0.5 (95% CI [18.4, 24.1]); FVE cost 0.6-3.6 points at beta=0.5 |
| Restoration relative to pursuit at 65k | 7.9-159x (semi-amortized FISTA), 7.0-29x (matching pursuit) |

The causal claims are scoped to what the interventions establish: C1 tests *inference-time absorber crowding* on a frozen SAE; it does not rule out learned representational absorption (paper Section 2 and Limitations). The permutation null is a population-level estimate of the share of metric hits expected by chance, not an individual-event false-positive rate. Gemma main-latent selection is sensitive to the SAEBench k-selection rule (Appendix C.3, held-out validation), so per-SAE Gemma rates carry several points of selection uncertainty.

## Quickstart

```bash
git clone https://github.com/Adi-gitX/sae-feature-absorption-audit.git && cd sae-feature-absorption-audit
bash RUN_ALL.sh paper   # a few minutes on CPU: ledger -> macros/tables -> figures -> PDF -> number audit (ends with PASS)
bash RUN_ALL.sh full    # re-runs every experiment from public checkpoints first (CPU only, many CPU-hours, tens of GB of downloads)
```

`RUN_ALL.sh` creates `.venv` from `requirements.txt` (66 pinned packages; Python 3.13, CPU PyTorch) and needs TeX Live (`pdflatex`, `bibtex`). Five large raw-result files are stored as `results/*.json.gz` and restored byte-identically by `scripts/decompress_results.sh` (called by `RUN_ALL.sh`).

## Layout

| Path | Contents |
|---|---|
| `paper/` | author-identified preprint PDF and its LaTeX source (arXiv-ready) |
| `paper_v5/` | paper build directory: `main.tex`, ledger `verified_numbers.json`, generated `numbers.tex`, tables, figures, and the four paper scripts |
| `paper_scripts/` | links to `build_verified_ledger.py`, `make_tex_numbers.py`, `make_figures.py`, `audit_paper_numbers.py` |
| `experiments/`, `scripts/`, `src/`, `phase4/`, `tests/` | all experiment code; the shared three-channel diagnostic is `experiments/confirm_channels.py` |
| `results/` | raw result JSONs (per-event rows) and run logs read by the ledger, including `v5_probe_bias_validation_*.json` and `v5_nnls_baseline_fairness.json`; no activation caches |
| `CHECKPOINTS.json` | the 32 official SAE checkpoints: Hugging Face repo, file, revision, SHA-256, layer, width, architecture, measured L0/FVE |
| `confirm_cache/`, `phase4_cache/` | small metadata JSONs only (official SAEBench scores, configs) |
| `gpu_ready/` | optional GPU notebook (see below) |

## Optional GPU notebook: UNEXECUTED

`gpu_ready/train_channel2_sae_colab.ipynb` is an **unexecuted optional extension**. It has never been run (0 outputs, 0 executed cells) and **no number, table or figure in the paper comes from it**. It proposes training Pythia-160M SAEs from scratch with an encoder-decoder alignment objective as future work.

## Notes

* All reported experiments ran on CPU (8 cores, no GPU); no SAE was trained for any real-LM result.
* Gemma-2-2B weights were loaded from the ungated mirror `unsloth/gemma-2-2b` (bit-identity with `google/gemma-2-2b` not verified; the official SAEs reproduce their released L0 on these activations).
* The CoDI/BatchTopK autopsy (Appendix F) uses small SAEs from an earlier study that are not public checkpoints; its raw results are shipped in `results/evergreen_autopsy*`.
* Anonymous venue builds (NeurIPS / ICML templates) are kept out of this repository.

## Citation

```bibtex
@misc{kammati2026absorption,
  title     = {What Does Feature Absorption Measure? A Causal Audit of 32 Language-Model SAEs},
  author    = {Kammati, Adithya},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25189335},
  url       = {https://doi.org/10.5281/zenodo.25189335},
  note      = {Preprint. Code and data: https://github.com/Adi-gitX/sae-feature-absorption-audit}
}
```

## License

Code: MIT (see `LICENSE`). Third-party SAE checkpoints and models are used under their own licenses.

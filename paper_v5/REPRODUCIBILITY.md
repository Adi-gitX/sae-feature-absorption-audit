# Reproducibility: paper_v4

paper_v4 extends paper_v3 with three additions: (i) a depth replication on Gemma Scope JumpReLU SAEs at layers 5, 12 and 20; (ii) frozen-decoder pursuit completed at 65k latents (17 SAEs in total); and (iii) Experiment 6, label-free encoder–decoder re-alignment with an NNLS magnitude refit. Steps for Experiments 1–5 are unchanged, and every v3 number (657 macros) is reproduced unchanged.

All paths are relative to the package root.
- Environment: `.venv` with Python 3.13.5, torch 2.15.0+cpu, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0, and pdfTeX (TeX Live 2025).
- Hardware: 8 CPU cores, no GPU.

## 1. Experiments (results/*.json)
| Step | Command | Seeds / scope | Wall time |
|---|---|---|---|
| Exp 1 (synthetic surgery + controls) | `.venv/bin/python experiments/confirmatory_expA_controls.py` | seeds 0–14; N=128, d=64, m=128, k=5, 2500 steps, λ_CoDI=1; adaptation 500 steps | 5.9 min |
| Exp 2 (planted three-channel validation) | `.venv/bin/python experiments/confirmatory_p1_planted.py` | seeds 0–9; d=768, 8 families, threshold θ=0.3 and TopK k=10 | 2.6 min |
| Exp 3 Pythia (18 official SAEs) | `.venv/bin/python scripts/confirm_download.py` then `.venv/bin/python experiments/confirmatory_p2_saebench.py` | Pythia-160M-deduped L8; 4k/16k/65k × 6 archs; 7,943 prompts, 22 letters | 25 min of scoring (plus cached activations) |
| Exp 3 Gemma (8 official SAEs) | `.venv/bin/python scripts/confirm_download_gemma.py`, `.venv/bin/python scripts/confirm_gemma_prepare.py`, `MODEL_TAG=gemma .venv/bin/python experiments/confirmatory_p2_saebench.py` | unsloth/gemma-2-2b (mirror of gated google/gemma-2-2b) L12; 16k/65k × 4 archs; 8,000/3,000 word split, 2,723 prompts, 26 letters | 4 min of scoring; about 25 min to prepare activations |
| P2 analysis | `.venv/bin/python scripts/confirm_p2_analyze.py` | per-checkpoint table, agreement with official scores, pooled within-architecture permutation tests (20,000 permutations) | < 1 min |
| CoDI autopsy | `.venv/bin/python experiments/evergreen_autopsy{,2,3,4}.py` (+ `*_analyze.py`), `.venv/bin/python experiments/evergreen_self_blinding.py` (r_ij) | 5 BatchTopK + 5 CoDI Pythia SAEs (m=2048, k=32) | already run; outputs in results/evergreen_*.json |

| Exp 4a (FPR-matched C2 specificity, 26 SAEs) | `.venv/bin/python experiments/v3_c2_specificity.py` | all 18 Pythia + 8 Gemma official SAEs; FPR-matched parent probe + wrong-letter control | see `results/v3_c2_specificity.log` |
| Exp 4b (WordNet semantic hierarchy, 18 SAEs) | `.venv/bin/python experiments/v3_semantic_build_words.py`, then `.venv/bin/python experiments/v3_semantic_hierarchy.py pythia`, `... gemma`, `... analyze` | 13 categories, 658 single-token words (needs NLTK WordNet in `v3_cache/nltk_data`), 8 templates, 70/30 word split (seed 0); Pythia 4k/16k/65k × 4 archs, Gemma 16k/65k × 3 archs | see `results/v3_semantic_hierarchy_{pythia,gemma}.log` |
| Exp 5 (frozen-decoder pursuit) | `.venv/bin/python experiments/v3_pursuit.py` (spawns pythia + gemma workers; resumable) | baseline / semi-amortized FISTA / zero-init FISTA (Pythia only) / matching pursuit; T=20, L0 tolerance 5%, λ calibrated on 512 tokens, FVE/L0 on 2,048 tokens | see `results/v3_pursuit_{pythia,gemma}.log` |
| V4-1 depth replication (Gemma Scope L5/L12/L20, 16k+65k JumpReLU) | `.venv/bin/python scripts/v4_gemma_multilayer_prepare.py`, then `.venv/bin/python experiments/v4_multilayer.py 5 12 20`, then `.venv/bin/python experiments/v4_multilayer.py analyze` | google/gemma-scope-2b-pt-res, L0 closest to 40; same 8,000/3,000 word split; full absorption, C1/C2/C3, FPR-matched C2 + wrong-letter control | see `results/v4_multilayer.log`; outputs `results/v4_multilayer{,_L5,_L12,_L20}.json` |
| V4-2 pursuit at 65k | Pythia 65k Matryoshka completion: `experiments/v3_pursuit.py pythia` with `MODES=baseline,semi_fista,mp_zero` and `OUT_JSON=results/v4_pursuit_pythia_65k_matryoshka.json`; then `.venv/bin/python experiments/v4_pursuit_65k_summary.py` | 65k rows from `results/v3_pursuit_{pythia,gemma}.json` (finished after the v3 freeze) + the Matryoshka run → `results/v4_pursuit_65k.json` | about 24 min for the Matryoshka run (45 s + 792 s + 596 s) (see its log) |
| V4-3 encoder–decoder re-alignment (Exp 6) | `.venv/bin/python experiments/v4_encoder_realignment.py {pythia,gemma,semantic_pythia,semantic_gemma}`, then `.venv/bin/python scripts/v4_realignment_summary.py` | v_j(β)=unit((1−β)unit(e_j)+β w_j), β∈{0,0.25,0.5,0.75,1}; moment matching on N_STAT=4,096 generic tokens; per-token L0 matching; NNLS refit (60 projected FISTA steps) on the re-aligned support; semantic runs without refit | logs `results/v4_encoder_realignment_*.log` |

**Pursuit snapshot.** The pursuit workers were still running (65k checkpoints) when the paper was frozen. To keep the paper reproducible, the ledger reads frozen copies taken at 13:50 IST on 2026-12-13: `results/v3_pursuit_pythia_frozen.json` (8 SAEs: 4k and 16k × BatchTopK, JumpReLU, Standard, Matryoshka) and `results/v3_pursuit_gemma_frozen.json` (3 SAEs: 16k × BatchTopK, JumpReLU, Matryoshka). Their SHA256 hashes are stored in `verified_numbers.json` under `v3_pursuit.source_files`. Rows that appear only in the logs (e.g. Gemma 65k BatchTopK) are not used.

The official SAEBench absorption scores used for comparison are cached in `confirm_cache/saebench_official_absorption.json`. Checkpoint choices (trainer IDs, L0 about 40) are listed in Appendix E of the paper and in `experiments/confirmatory_p2_saebench.py` (SEL, gemma_trainer).

## 2. Paper build (every number is generated)
```bash
cd paper_v4
../.venv/bin/python build_verified_ledger.py   # results/*.json -> verified_numbers.json (adds v3_c2, v3_semantic, v3_pursuit, v4_pursuit, v4_multilayer, v4_realign)
../.venv/bin/python make_tex_numbers.py        # -> numbers.tex (1,077 macros) + tables/*.tex (incl. v4_pursuit_{main,65k_full}, v4_multilayer, v4_realign_{main,raw,sem})
../.venv/bin/python make_figures.py            # -> figures/fig{1..6}*.pdf/.png (warnings are errors)
pdflatex main && bibtex main && pdflatex main && pdflatex main
../.venv/bin/python audit_paper_numbers.py     # exits 0 on PASS
```
Run the ledger script from the repository root or from paper_v4 (it resolves paths itself); it imports the v4 experiment config, so the torch import makes it take 1–3 minutes.

## 3. What the audit checks
- Regenerating the ledger, macros and tables from the result JSONs reproduces byte-identical files.
- No undefined macros, references or citations, and no overfull boxes in the LaTeX log.
- Every raw numeric literal in the body matches the ledger (at 0–3 decimals or as a percentage) or a whitelist of design constants (seeds, dimensions, SAEBench thresholds, years).
- No TODO/TBD/XX/??/placeholder text in the source, tables or PDF.
- v4 only: 35 headline v4 macros are recomputed independently from the raw result JSONs; the frozen v3 pursuit snapshot equals the 4k/16k entries of the complete pursuit files; all 657 v3 macros are unchanged; every v4 macro used in the text is defined; every referenced figure exists as PDF and PNG.
- Any LaTeX, package, class or pdfTeX warning, overfull box, or bibtex warning is a FAIL (underfull boxes are reported as info).
- All 34 cited keys exist in references.bib and are either discussed in LITERATURE_ORIGINALITY_AUDIT.md or verified against the arXiv API or canonical URLs.

## 4. Known reproducibility caveats
- Pursuit (Exp 5) covers 17 SAEs up to 65k latents (zero-init FISTA at 65k on Pythia BatchTopK and JumpReLU only), with one deterministic run per SAE. One zero-init FISTA run (Pythia 16k Standard) missed the 5% L0 tolerance (19.6%); it is excluded from all summaries and flagged in Appendix Table 10.
- The semantic hierarchy uses the cached activations in `v3_cache/semantic_{pythia,gemma}.pt`; k-sparse probing uses L1 batch 512 instead of 4096 on this smaller dataset (see the docstring of `experiments/v3_semantic_hierarchy.py`).
- The Gemma weights come from an unofficial mirror, and bit-identity with google/gemma-2-2b was not verified (HTTP 401 without an accepted licence token). L0 matches the official eval_results within 0.55 on average; FVE is 0.038–0.055 lower.
- Gemma uses an 8,000/3,000 word subsample of the vocabulary for CPU feasibility, so its absolute rates are not directly comparable to official Gemma absorption scores.
- Absorption is computed in float32 on CPU. The Pythia port reproduces official full-absorption scores with r = 0.997 and a mean absolute difference of 0.014.
- Re-alignment FVE is measured on the re-alignment script's own held-out tokens, while pursuit FVE uses 2,048 held-out tokens of the pursuit script, so FVE deltas are compared across methods only qualitatively (stated in the Fig. 6 caption).
- The NNLS refit keeps the re-aligned support but can drop latents, so refit L0 is 1.8–6.3 below the baseline. Claims are "at equal or lower L0"; the raw (no-refit) runs match L0 exactly and are reported in Appendix Table 14.
- Standard (ReLU) SAEs are excluded from matched re-alignment claims because their L0 cannot be matched; their rows are shown and flagged.
- The depth replication uses JumpReLU Gemma Scope SAEs only. Each re-alignment or pursuit configuration is one deterministic run per SAE; there is no seed-level uncertainty.

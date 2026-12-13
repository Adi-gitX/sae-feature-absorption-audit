# Literature & Originality Audit — SAE Feature Absorption (2024 – Dec 2026)

Compiled: 2026-12-12 (IST). Method: WebSearch + direct WebFetch of arXiv abstract/HTML pages and the SAEBench GitHub README.
Verification legend: **[V]** = abstract/full text fetched and read this session; **[S]** = only seen via search-engine listing (title/venue/URL confirmed, contents NOT read — verify before citing).
Dates: arXiv first-submission month is encoded in the ID (YYMM); exact days given only where verified.
Caveat: search-engine "synthesis" snippets were found to hallucinate at least once (it attributed a phi-weighted cosine penalty to MetaSAEs; the paper contains no such loss). Only [V] content below is relied on for originality verdicts.

---

## 0. Bottom line (brutally honest)

1. **The CoDI paper's related-work section is materially out of date.** Of ~15 directly relevant 2025–2026 works, the current `paper/references.bib` cites only Feature Hedging and Leask et al. Missing: HiPACE (closed-form absorption phase boundary, tested on **Pythia-160M** — the same model we use), Dorrell 2026 (optimality conditions that *explain* absorption as objective-imposed), SynthSAEBench (standard synthetic benchmark with hierarchy+correlation — directly answers our "bespoke synthetic generator" weakness), Chanin 2026 "Are SAE Benchmarks Reliable?", Tree SAE, HSAE, AG-SAE, MP-SAE, Muchane et al., Grandien et al., masked regularization, SASA, LocA-SAE. A TMLR reviewer in this area will notice immediately.
2. **SAEBench's own absorption README says the eval is "not recommended" for LLMs < 1B params and SAEs < 16k latents, and that undertrained SAEs score deceptively low.** Our Pythia-160M, m = 2048 experiment violates *both* recommendations. This alone invalidates using that run as evidence either for or against CoDI on real models.
3. **"Decoder surgery" is not new**: Chanin et al. (2024) already projected the probe direction out of an absorbing latent (latent 1085, "_short") and showed its causal ablation effect vanished. HiPACE (2026) does signed family-direction residual-stream interventions with sign-flip/random/orthogonal controls on Pythia-160M. Worse: projecting the parent/probe direction out of child decoders and then measuring SAEBench absorption is **near-tautological**, because the metric is literally defined by the probe projection of the reconstruction.
4. **"Self-blinding of co-firing penalties under full absorption" has not been stated explicitly in any paper found** — but it is a one-line corollary of Chanin et al.'s definition of full absorption (parent latent does not fire when child is present ⇒ any co-firing estimate → 0). Expect reviewers to call it obvious. **And there is a direct counterexample to promoting it into a "fundamental limit":** C²R (ICML 2026) is also co-activation-gated, yet reports the lowest absorption on Gemma-2-2B, Qwen3-8B and Llama-3-8B. A penalty that is blind at the *fixed point* can still work by steering the *training trajectory* before full absorption forms. "In principle cannot solve absorption" is therefore NOT supported; only "cannot repair an already fully-absorbed pair" is.
5. **Asymmetric conditional co-firing P(parent|child) is already standard** for post-hoc hierarchy recovery (Krampis blog [S]; Grandien et al. 2026; "activation coverage" in Tree SAE). Crucially, **Tree SAE (2026) shows that the activation-coverage (child ⇒ parent) condition alone produces false-positive hierarchies between semantically unrelated features.** So "asymmetric statistics distinguish hierarchy from symmetric correlation" is both non-novel and partly refuted.
6. **Dictionary-collapse gaming of the absorption metric is known qualitatively** (SAEBench README: undertrained/random SAEs score very low "but this does not mean your SAE architecture has solved absorption"). A *quantitative* demonstration (iso-FVU / iso-CE requirement; dead-latent-driven low scores) has not been published as far as found; Chanin 2026 explicitly *excluded* absorption from his benchmark-reliability audit. This is a modest but genuine methodological gap — appendix-level, not a headline.
7. **Theory of absorption is now crowded:** Chanin 2024 (δ-absorption L1 argument), C²R 2026 (Lemma 4.1: L1 and TopK strictly favour splitting/absorption), HiPACE 2026 (closed-form λ_c(k,α)=α²k/(k−1)), Dorrell 2026 (identifiability-based optimality conditions: "an optimal feature will never turn on only while another is active"), Tang et al. 2025/26 (piecewise-biconvex SDL theory; hierarchical concepts produce partial minima manifesting as absorption). A "1-family toy-model critical λ*" derivation would largely **duplicate HiPACE**.

---

## 1. Verified literature map

### 1.1 Core papers named in the brief
| # | Title | Authors | Date / venue | URL | Status | Relevance |
|---|---|---|---|---|---|---|
| 1 | A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders | David Chanin, James Wilken-Smith, Tomáš Dulka, Hardik Bhatnagar, Satvik Golechha, Joseph Bloom | arXiv 2024-09-22 (v6 2025-11-17); NeurIPS 2025 (Oral) | https://arxiv.org/abs/2409.14507 | [V] | Defines absorption & first-letter metric; L1 δ-absorption argument; **already does probe-direction projection-out before ablation (Fig. 7b)**; says varying size/sparsity is insufficient. |
| 2 | Learning Multi-Level Features with Matryoshka Sparse Autoencoders | Bart Bussmann, Noa Nabeshima, Adam Karvonen, Neel Nanda | arXiv 2025-03-21; ICML 2025 (PMLR v267) | https://arxiv.org/abs/2503.17547 | [V] | Changes the *objective* (nested prefixes reconstruct alone) → removes incentive to absorb; strongest absorption reduction; minor reconstruction cost. |
| 3 | OrtSAE: Orthogonal Sparse Autoencoders Uncover Atomic Features | Anton Korznikov, Andrey Galichin, Alexey Dontsov, Oleg Y. Rogov, Elena Tutubalina, Ivan Oseledets | arXiv 2025-09-26 | https://arxiv.org/abs/2509.22033 | [V] | Uniform chunked pairwise decoder-cosine penalty; −65% absorption, +9% distinct features. |
| 4 | C²R: Cross-sample Consistency Regularization Mitigates Feature Splitting and Absorption in Sparse Autoencoders | Haoran Jin, Xiting Wang, Shijie Ren, et al. | arXiv 2606.30609 (Jun 2026); ICML 2026 poster; PMLR v306 | https://arxiv.org/abs/2606.30609 | [V] | Penalises **co-activation** of each latent with its nearest-cosine decoder neighbour (ReLU(cos)² gate). Gemma-2-2B L12, 65k latents, 500M tokens, 5 seeds; Qwen3-8B, Llama-3-8B. Lemma 4.1: L1/TopK strictly favour splitting/absorption. Limitation: guarantee holds in 88.1% of absorption pairs. **Closest prior art to CoDI and a counterexample to any "co-firing penalties can't work" thesis.** |
| 5 | SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability | Adam Karvonen, Can Rager, Johnny Lin, Curt Tigges, Joseph Bloom, David Chanin, et al. | arXiv 2025-03-12; ICML 2025 | https://arxiv.org/abs/2503.09532 | [V] | 8 metrics; absorption is labelled "diagnostic". |
| 5b | SAEBench absorption eval README | Karvonen et al.; metric by Chanin, absorption-fraction by Demian Till | GitHub | https://github.com/adamkarvonen/SAEBench/tree/main/sae_bench/evals/absorption | [V] | **"Not recommended … LLMs with less than 1B parameters"; "not recommend … SAEs with less than 16k latents"; "very low score for a randomly initialized SAE … if you severely undertrain … low absorption score, but this does not mean your SAE architecture has solved absorption."** |

### 1.2 (a) Absorption mechanisms & theory
| Title | Authors | Date | URL | Status | Key point |
|---|---|---|---|---|---|
| HiPACE: Hierarchical Phase-Boundary Analysis and Controlled Evaluation of Feature Absorption in Sparse Autoencoders | Jinyuan Zhang, Peng He, Yin Yuan, He Hu, ShengShuo Jiao (Hubei Univ.) | arXiv 2609.29551 (Sep 2026) | https://arxiv.org/abs/2609.29551 | [V] | Closed-form L0 phase boundary λ_c(k,α)=α²k/(k−1); matches 30/30 synthetic cells within ±15%; **Pythia-160M** SAEs: parent–child decoder gap partial ρ = −0.68 (L6), −0.93 (L11), frozen WordNet holdout; residual-stream interventions with sign-flip/random controls; states conditional shifts for Matryoshka/Archetypal SAEs; admits causal effect localises to family subspace, not parent atom. |
| How Optimality Structures Sparse Dictionaries: A Theory for Interpreting SAE Representations | William Dorrell (Kempner, Harvard) | arXiv 2606.02385 (Jun 2026; ICLR-format) | https://arxiv.org/abs/2606.02385 | [V] | Identifiability-derived necessary conditions for optimal dictionaries (e.g. "an optimal feature will never turn on only while another is active"); explains hierarchical splitting & absorption as **imposed by the objective**; conditions diagnostic — real SAEs pass in-distribution, fail OOD. |
| A Unified Theory of Sparse Dictionary Learning in Mechanistic Interpretability: Piecewise Biconvexity and Spurious Minima | Yiming Tang, Harshvardhan Saini, Zhaoqian Yao, Zheng Lin, et al. | arXiv 2512.05534 (Dec 2025; v6) | https://arxiv.org/abs/2512.05534 | [V] | SAEs/transcoders/crosscoders as piecewise biconvex problem; spurious partial minima; hierarchical concepts → absorption-like minima. |
| On the Limits of Sparse Autoencoders: A Theoretical Framework and Reweighted Remedy | Jingyi Cui, Qi Zhang, Yifei Wang, et al. | arXiv 2506.15963 (Jun 2025) | https://arxiv.org/abs/2506.15963 | [V] | Closed-form SAE analysis: full recovery only under extreme sparsity; reweighted WSAE. |
| Feature Hedging: Correlated Features Break Narrow Sparse Autoencoders | David Chanin, Tomáš Dulka, Adrià Garriga-Alonso | arXiv 2505.11756 (May 2025) | https://arxiv.org/abs/2505.11756 | [V] | Correlated features + narrow SAE → merged directions (reconstruction-driven, opposite of absorption); Balance Matryoshka trades hedging vs absorption. **Relevant to our correlated-pair geometry cost.** |
| The Price of Amortized Inference in Sparse Autoencoders (LocA-SAE) | Wenjie Sun, Lijie Hu, et al. | ICLR 2026 | https://proceedings.iclr.cc/paper_files/paper/2026/hash/76358e88c3ebd38ba58af9d0d84b71e4-Abstract-Conference.html | [S] | Attributes absorption/splitting to the shared (amortized) encoder. |
| Toy Models of Feature Absorption in SAEs | (LASR/Chanin et al.) | LessWrong 2024 | https://www.lesswrong.com/posts/kcg58WhRxFA9hv9vN/toy-models-of-feature-absorption-in-saes | [S] | Encoder "hole" + decoder absorbs parent; **tying encoder/decoder removes absorption** (an existing causal intervention on the encoder–decoder asymmetry). |
| Broken Latents: Studying SAEs and Feature Co-occurrence in Toy Models | (LessWrong authors) | LessWrong 2025 | https://www.lesswrong.com/posts/XHpta8X85TzugNNn2/broken-latents-studying-saes-and-feature-co-occurrence-in | [S] | Tied SAEs fail when narrower than true features. |
| Sparsity is the enemy of feature extraction (ft. absorption) | (LessWrong) | LessWrong | https://www.lesswrong.com/posts/RxtaNrynuzPf4JePE/sparsity-is-the-enemy-of-feature-extraction-ft-absorption | [S] | — |
| Looking for feature absorption automatically | (LessWrong) | LessWrong | https://www.lesswrong.com/posts/z7iyek97dAeQMxdSd/looking-for-feature-absorption-automatically | [S] | Automatic absorption detection beyond first letters. |
| Sparse Autoencoders Do Not Find Canonical Units of Analysis | Patrick Leask et al. | arXiv 2502.04878; ICLR 2025 | https://arxiv.org/abs/2502.04878 | [S] (already cited) | Non-uniqueness of SAE dictionaries. |
| Transcoders Beat Sparse Autoencoders for Interpretability | Gonçalo Paulo, Stepan Shabalin, Nora Belrose | arXiv 2501.18823 | https://arxiv.org/abs/2501.18823 | [V] | — |
| Matryoshka Transcoders and Hierarchy Misalignment: When SAE Absorption Protection Does Not Transfer | Quoc Dat Ngo, Hung Nguyen | NeurIPS 2026 | https://neurips.cc/virtual/2026/loc/sydney/poster/153497 | [S] | Matryoshka absorption protection fails for MLP transcoders. |

### 1.3 (b) Decoder orthogonality / incoherence / co-activation penalties
| Title | Authors | Date | URL | Status | Key point |
|---|---|---|---|---|---|
| OrtSAE | see 1.1 | 2025-09 | https://arxiv.org/abs/2509.22033 | [V] | Uniform pairwise cosine. |
| C²R | see 1.1 | 2026-06 | https://arxiv.org/abs/2606.30609 | [V] | Co-activation × cosine gate. |
| MetaSAEs: Joint Training with a Decomposability Penalty Produces More Atomic SAE Latents | Matthew Levinson | arXiv 2604.03436 (Apr 2026) | https://arxiv.org/abs/2604.03436 | [V] | Penalises decoder columns that a meta-SAE can sparsely reconstruct; reports co-occurrence |φ| (as an evaluation metric, **not** a φ-weighted cosine loss). |
| Superposition Without Interference? Towards Isolated Interventions via Almost Orthogonal Features in Language Models | Moritz Miller, Florent Draye, Bernhard Schölkopf | arXiv 2602.04718 (Feb 2026) | https://arxiv.org/abs/2602.04718 | [V] | Bounds intervention interference by dictionary self-coherence; orthogonality regulariser. |
| Evaluating and Designing SAEs by Approximating Quasi-Orthogonality | Sewoong Lee, Adam Davies, Marc E. Canby, Julia Hockenmaier | arXiv 2503.24277 (Mar 2025) | https://arxiv.org/abs/2503.24277 | [V] | Top-AFA; not an absorption method. |
| Improving Robustness in SAEs via Masked Regularization | Vivek Narayanaswamy, Kowshik Thopalli, Bhavya Kailkhura, Wesam Sakla (LLNL) | arXiv 2604.06495 (Apr 2026) | https://arxiv.org/abs/2604.06495 | [V] | Token masking disrupts co-occurrence → less absorption. Data-side alternative to co-firing penalties. |
| Subspace-Aware Sparse Autoencoders (SASA) | Seyed Arshan Dalili, Mehrdad Mahdavi | arXiv 2606.06333 (Jun 2026) | https://arxiv.org/abs/2606.06333 | [V] | Subspace decoders; splitting theory. |
| Decompose Sparsely Where You Should, Absorb Densely Where You Should Not | Ruixuan Deng, Zehao Jin, Zekun Wang, et al. | arXiv 2606.14040 (Jun 2026) | https://arxiv.org/abs/2606.14040 | [V] | Low-rank dense bottleneck (different meaning of "absorb"). |

### 1.4 (c) Hierarchy-aware / asymmetric-conditional structure
| Title | Authors | Date | URL | Status | Key point |
|---|---|---|---|---|---|
| Incorporating Hierarchical Semantics in Sparse Autoencoder Architectures | Mark Muchane, Sean Richardson, Kiho Park, Victor Veitch | arXiv 2506.01197 (Jun 2025) | https://arxiv.org/abs/2506.01197 | [V] | Child experts active only under parent (architectural implication). |
| From Flat to Hierarchical: Extracting Sparse Representations with Matching Pursuit (MP-SAE) | Valérie Costa, Thomas Fel, Ekdeep Singh Lubana, Bahareh Tolooshams, Demba Ba | arXiv 2506.03093 (Jun 2025) | https://arxiv.org/abs/2506.03093 | [V] | Hierarchical concepts induce **conditionally orthogonal** features — relevant: true hierarchy ≠ orthogonal parent/child. |
| From Atoms to Trees: Building a Structured Feature Forest with Hierarchical SAEs (HSAE) | Yifan Luo, Yang Zhan, Jiedong Jiang, et al. | arXiv 2602.11881 (Feb 2026) | https://arxiv.org/abs/2602.11881 | [V] | Structural constraint loss between parent/child features. |
| Tree SAE: Learning Hierarchical Feature Structures in SAEs | Tue M. Cao, Hoang X. Nhat, Raed Alharbi, et al. | arXiv 2605.07922 (May 2026) | https://arxiv.org/abs/2605.07922 | [V] | **"Activation coverage" (child fires only when parent fires) is insufficient — produces false positives between unrelated concepts**; adds reconstruction condition. |
| When Trees Are Not Enough: Adaptive Graph SAEs (AG-SAE) | Xiaozuo Shen, Yifei Cai, Tian Tan, Rui Ning, Chunsheng Xin, et al. | arXiv 2609.36294 (Sep 2026) | https://arxiv.org/abs/2609.36294 | [V] | Multi-parent graphs; topology-guided refinement realigns child decoders, mitigates absorption. |
| Do Sparse Autoencoders Learn Meaningful Concept Hierarchies? | Nils Grandien, David Steinmann, Felix Friedrich, Kristian Kersting, et al. | arXiv 2606.22994 (Jun 2026); NeurIPS 2026 | https://arxiv.org/abs/2606.22994 | [V] | Evaluation protocol for hierarchies (vision); **hard and "soft" absorption systematically compromise hierarchy quality — "fundamental tension".** |
| Recovering Feature Hierarchies in SAEs via Co-firing Statistics and LLM AutoInterp | K. Krampis | Blog (2026?) | https://kkrampis.github.io/blog/interpretability/sae-hierarchy-recovery/index.html | [S] | Directed edge c→p when P(p|c) ≥ 0.9 — asymmetric conditional co-firing, post hoc. |

### 1.5 (d) Identifiability / impossibility
- Dorrell 2026 (2606.02385) [V], Tang et al. 2025 (2512.05534) [V], Cui et al. 2025 (2506.15963) [V], Leask et al. 2025 [S], HiPACE 2026 (cites the openness of whether a uniquely correct dictionary exists) [V].
- **No paper found proving that pairwise decoder-orthogonality (or co-firing-weighted) regularizers cannot eliminate absorption.** No impossibility result specific to regularizers.

### 1.6 (e) Metric validity / gaming
- SAEBench README [V] (warnings quoted above).
- Are Sparse Autoencoder Benchmarks Reliable? — David Chanin, arXiv 2605.18229 (May 2026) [V]: TPP and SCR fail at canonical settings ("should not be used"); other metrics noisier than assumed; sae-probes k-sparse probing most reliable. **Absorption explicitly excluded from the audit** ("meant to diagnose a specific failure").
- SynthSAEBench: Evaluating SAEs on Scalable Realistic Synthetic Data — David Chanin, Adrià Garriga-Alonso, arXiv 2602.14687 (Feb 2026) [V]: 16k features, hierarchy (children fire only with parent), correlation, Zipfian firing, superposition; LLM benchmarks "too noisy to differentiate architectural improvements". **Should replace or complement our bespoke generator.**

---

## 2. Originality verdicts for each candidate claim

| Candidate claim | Prior art found | Verdict |
|---|---|---|
| **A. Co-firing-weighted penalties self-blind under full absorption (r_ij → 0)** | Not stated explicitly anywhere found. But it follows immediately from Chanin's definition (parent latent silent whenever child present). C²R defines full absorption differently (α = 1, energy duplicated across latents), so it doesn't address it. Dorrell's "never turn on only while another is active" is adjacent. | **Probably original as a stated observation, low intrinsic novelty (definitional).** Only publishable value: (i) an empirical measurement of r_ij on real absorbing pairs, and (ii) a falsifiable *dynamics* prediction (see §3). **Must not be framed as a fundamental limit**: C²R's real-model success is a counterexample to "cannot work in principle". |
| **B. Asymmetric P(i|j) vs symmetric P(i∧j) separates hierarchy from correlation** | Used post hoc (Krampis [S]; Grandien 2026; Tree SAE "activation coverage"); architecturally enforced (Muchane 2025, HSAE, Tree SAE, AG-SAE). Tree SAE shows the asymmetric condition alone gives false positives. MP-SAE: hierarchies → conditionally orthogonal, not orthogonal, features. | **Not original.** Using it *as a training regularizer weight for decoder orthogonality* is a small delta and faces Tree SAE's false-positive evidence. Also the asymmetric statistic is subject to the same self-blinding under full absorption (P(parent|child) is exactly what goes to 0). |
| **C. Direct decoder surgery causally manipulates absorption** | Chanin et al. 2024 (probe projection-out of absorbing latent → ablation effect vanishes); HiPACE 2026 (family-direction interventions with controls on Pythia-160M); LW toy models (tying weights eliminates absorption). | **Not original as stated, and the metric-level version is circular** (SAEBench absorption is computed from probe projections, so removing the projection mechanically lowers it). A non-circular, potentially original variant: intervene on the decoder *during training* (e.g. constrain child decoders ⟂ parent) and measure whether the **encoder hole** (parent encoder ≈ f_p − δ f_c, parent recall on child tokens) still forms — i.e. is decoder contamination a cause or a consequence of the encoder hole? Not found in literature. |
| **D. Dictionary collapse games SAEBench mean absorption fraction** | SAEBench README warns about random/undertrained SAEs; SAEBench paper: absorption not applicable to random models; Chanin 2026 audits other metrics only. | **Qualitatively known; quantitative demonstration (low absorption with high dead-latent fraction / low CE recovered, at trained convergence) appears unpublished.** Appendix-grade contribution, plus a methodological recommendation (report absorption only on iso-FVU/iso-CE frontiers). |
| **E. 1-family toy model critical λ*** | HiPACE closed-form λ_c(k,α); Chanin 2024 L1 argument; C²R Lemma 4.1. | **Largely duplicates HiPACE.** Only new if it is the critical λ for a *decoder regularizer* (orthogonality strength needed to flip the optimum), which HiPACE does not derive. |
| **F. CoDI itself (co-firing-weighted decoder orthogonality)** | OrtSAE (uniform), C²R (co-activation × cosine). No exact match found for "decoder-cosine penalty weighted by estimated P(parent fires|child fires)". | **Incremental; a reviewer will call it an OrtSAE/C²R interpolation.** The distinguishing claim (pair identity matters) holds only on our synthetic benchmark; Pythia result is null and outside SAEBench's recommended regime. |

---

## 3. The single biggest unanswered question (my assessment, Dec 2026)

**Do absorption-reducing regularizers change *what is optimal*, or only *which optimum training reaches*?**

Why this is the open question:
- Theory now says absorption is *optimal* under the sparse objective for hierarchical data (Chanin 2024; C²R Lemma 4.1; HiPACE phase boundary; Dorrell 2026).
- Matryoshka changes the objective, so it can change the optimum. OrtSAE/C²R/CoDI add penalties whose gradient on a fully-absorbed pair is zero (C²R, CoDI: no co-activation) or weak (OrtSAE: cosine only). If they work, they must work **through the trajectory** (prevention), not by making the non-absorbed solution optimal.
- Nobody has tested this. All published comparisons use a single fixed training budget; none trains to much longer horizons, initialises from absorbed solutions, or turns the penalty off late.
- It is consequential: if the effect is trajectory-only, (i) gains should erode with longer training/larger token budgets (exactly the regime of production SAEs), (ii) benchmark wins at fixed budgets are not evidence of a better objective, and (iii) the field should focus on objective changes (Matryoshka-type) or on identifiability, not on more pairwise penalties.

Falsifiable predictions (clean, cheap, partly runnable on CPU synthetics, then SynthSAEBench-16k, then Gemma-2-2B):
1. *Absorbed-start test*: initialise from a converged fully-absorbed BatchTopK SAE; co-activation-gated penalties (CoDI, C²R) should **not** recover; OrtSAE partially; Matryoshka/UniDI-type should.
2. *Penalty-off test*: train with penalty, then remove it; if the non-absorbed solution is not a minimum of the base objective, absorption should re-emerge (rate = measure of "trajectory-only").
3. *Horizon test*: advantage vs. BatchTopK as a function of training tokens (e.g. 10M→200M on SynthSAEBench); trajectory-only effects predict a shrinking gap.
Each outcome is informative; none is guaranteed to favour CoDI. Our existing mid-training-switch result (0.188 → 0.049 on 30/30 seeds) actually shows CoDI *can* repair *partial* absorption, which is consistent with — not contradicting — this framing.

Second-tier open questions: a validated real-LLM ground truth for absorption beyond first letters (current metric is unreliable < 1B / < 16k and its noise is unaudited); and whether "parent + child" is even the right target given Dorrell's optimality conditions and Leask's non-canonicity.

---

## 4. Concrete actions implied for the CoDI paper
1. Cite and position against: HiPACE, Dorrell 2026, C²R (already), SynthSAEBench, Chanin 2026 benchmark audit, Tree SAE, HSAE, Muchane, MP-SAE, Grandien, AG-SAE, masked regularization, MetaSAEs, Miller et al.
2. State explicitly that the Pythia-160M / m = 2048 run is outside SAEBench's recommended regime (<1B, <16k) and treat it as a non-result, not a negative or positive result.
3. Drop/reframe "decoder surgery reduces absorption" (circular & prior art); replace with the train-time decoder-constraint vs encoder-hole test if pursued.
4. Do not claim an impossibility; claim at most "co-firing-gated penalties cannot repair fully absorbed pairs at the fixed point" and test the trajectory hypothesis.
5. Replace or complement the bespoke synthetic generator with SynthSAEBench-16k (standard, hierarchy + correlation + Zipf), which directly answers the benchmark-bias concern.

## 5. Not verified / limits of this audit
- [S] entries (LocA-SAE, Matryoshka Transcoders, LessWrong posts, Krampis blog) were not opened; exact authors/dates for LW posts not confirmed.
- arXiv API was rate-limited/timing out; exact submission days for most 2026 papers were not retrieved (month from ID only).
- Search coverage of Dec 2026 workshops/OpenReview submissions is incomplete; a paper stating "self-blinding" could exist in an unindexed venue.

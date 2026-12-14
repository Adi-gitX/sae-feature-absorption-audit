"""Build the single verified-numbers ledger for paper_v5 (= paper_v4 ledger + v5 semantic NNLS refit + paired bootstrap CIs); originally paper_v4 (v3 sections unchanged + v4_multilayer, v4_pursuit, v4_realign) from the raw result JSONs.
Every number quoted in main.tex must be traceable to a key in verified_numbers.json (see audit_paper_numbers.py)."""
import json, os, sys
import numpy as np
from scipy import stats
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
R = lambda p: json.load(open(os.path.join(ROOT, p)))
OUT = {}

# ---------------------------------------------------------------- Exp A
A = R("results/confirmatory_expA_controls.json")
s1, s2 = A["summary"]["surgery1_btk"], A["summary"]["surgery2_codi"]
MET = ["absorption@hungarian", "absorption@maxcos", "absorption@fixed", "child_f1@hungarian", "parent_f1@hungarian",
       "child_contamination@hungarian", "fvu"]
expA = dict(config=A["config"], n_seeds=A["summary"]["n_seeds"], surgery1={}, surgery1_contrasts={}, surgery2={}, surgery2_contrasts={})
for v in ["sham", "latent", "gt", "wrongparent", "randmatched"]:
    expA["surgery1"][v] = {st: {m: s1[v][st][m] for m in MET} for st in ["immediate", "adapted_enc", "adapted_joint"]}
for k, v in s1.items():
    if "_minus_" in k:
        expA["surgery1_contrasts"][k] = {m: v[m] for m in ["absorption@hungarian", "absorption@maxcos", "absorption@fixed", "child_f1@hungarian", "fvu"] if m in v}
expA["surgery1_control_cos_match"] = s1["control_cos_match"]
for v in ["latent", "wrongparent", "random"]:
    expA["surgery2"][v] = {a: {st: {m: s2[v][a][st][m] for m in MET} for st in s2[v][a]} for a in ["0.0", "0.1", "0.2", "0.3", "0.5", "0.7"]}
    for m in ["fixed", "maxcos", "hungarian"]:
        expA["surgery2"][v]["spearman_" + m] = s2[v]["spearman_alpha_absorption@" + m]
    a0 = s2[v]["0.0"]["adapted_enc"]["absorption@hungarian"]["mean"]; a7 = s2[v]["0.7"]["adapted_enc"]["absorption@hungarian"]["mean"]
    expA["surgery2"][v]["fold_0_to_0.7_adapted_enc_hungarian"] = a7 / a0
for k, v in s2.items():
    if "_minus_" in k:
        expA["surgery2_contrasts"][k] = v
runs = A["runs"]
expA["surgery2_edits_per_seed"] = [r["surgery2_codi"]["n_edits"] for r in runs]
expA["surgery2_skipped_collisions_per_seed"] = [r["surgery2_codi"]["n_skipped_collisions"] for r in runs]
expA["surgery2_skipped_collisions_mean"] = float(np.mean(expA["surgery2_skipped_collisions_per_seed"]))
expA["runtime_seconds"] = A["seconds"]
OUT["expA"] = expA

# ---------------------------------------------------------------- P1
P = R("results/confirmatory_p1_planted.json")
ps = P["summary"]
p1 = dict(config=P["config"], conditions={}, PASS_ALL_EVALUABLE=ps["PASS_ALL_EVALUABLE"], not_evaluable=ps["not_evaluable"],
          clean_control_full_prompts=ps["clean_control_full_prompts"], runtime_seconds=P["seconds"])
for k, v in ps.items():
    if isinstance(v, dict) and "n_full_total" in v:
        e = {kk: v[kk] for kk in ["n_full_per_seed", "n_full_total", "manip_silent_rate", "diag_share", "gt_vs_diag_pooled",
                                  "gt_accuracy_pooled", "recovery", "max_crosstalk", "pass"] if kk in v}
        if "channel_table_pooled" in v:
            ct = v["channel_table_pooled"]
            e["channel_table_pooled"] = {kk: ct.get(kk) for kk in ["n_prompts", "n_full", "n_silent", "share_C1", "share_C2", "share_C3",
                                                                    "rest_full", "rest_orth", "restR_full", "restR_orth", "probe_fires",
                                                                    "tied_fires", "C1_specific", "p_full_given_silent",
                                                                    "p_full_given_silent_null", "chance_explained", "chance_explained_capped"]}
        p1["conditions"][k] = e
ev = [v for k, v in p1["conditions"].items() if "recovery" in v]
p1["recovery_seedmean_min"] = min(v["recovery"]["mean"] for v in ev)
p1["recovery_seedmean_max"] = max(v["recovery"]["mean"] for v in ev)
p1["recovery_pooled_min"] = min(v["recovery"]["pooled"] for v in ev)
p1["max_crosstalk_max"] = max(v["max_crosstalk"] for v in ev)
p1["n_full_evaluable_total"] = int(sum(v["n_full_total"] for v in ev))
OUT["p1"] = p1

# ---------------------------------------------------------------- P2 (Pythia + Gemma)
def p2_block(path, official=None):
    C = R(path)["checkpoints"]
    rows = {}
    for key, c in C.items():
        ch, ci = c["channels"], c.get("channels_ci", {})
        r = dict(width=c["width"], arch=c["arch"], trainer=c["trainer"], l0=c["l0"], fve=c["frac_var_explained"], fvu=c["fvu"],
                 absorption=c["absorption"], full_absorption=c["full_absorption"], n_letters=c["n_letters"],
                 n_prompts=ch.get("n_prompts"), n_full=ch.get("n_full", 0), n_silent=ch.get("n_silent"),
                 mean_split=c["mean_split"], split_hist=c["split_hist"],
                 full_split1=c["full_by_split"]["split1"]["full_rate"], n_prompts_split1=c["full_by_split"]["split1"]["n_prompts"],
                 full_split_gt1=c["full_by_split"]["split_gt1"]["full_rate"], n_prompts_split_gt1=c["full_by_split"]["split_gt1"]["n_prompts"],
                 n_letters_split_gt1=c["full_by_split"]["split_gt1"]["n_letters"],
                 ksparse_f1_k1=c["ksparse_f1_k1"],
                 abs_cos_main_abs_median=c["geometry_full"]["abs_cos_main_abs"], cos_abs_p_median=c["geometry_full"]["cos_abs_p"],
                 cos_main_p_median=c["geometry_full"]["cos_main_p"],
                 rank_median_full=c["recall"]["rank_median_full"], rank_median_firing=c["recall"]["rank_median_firing"])
        for kk in ["share_C1", "share_C2", "share_C3", "rest_full", "rest_orth", "rest_pcomp", "rest5_full", "rest5_orth", "restR_full",
                   "restR_orth", "rest_orth2", "probe_fires", "tied_fires", "C1_specific", "p_full_given_silent", "p_full_given_silent_null",
                   "chance_explained", "chance_explained_capped", "excess_above_chance", "frac_abs_cos_p_ge_0p1", "frac_abs_inhibitory"]:
            r[kk] = ch.get(kk)
        r["ci"] = ci
        fr = np.array([v["full_rate"] for v in c["per_letter"].values()])
        rng = np.random.default_rng(0)
        bs = [fr[rng.integers(0, len(fr), len(fr))].mean() for _ in range(5000)]
        r["full_absorption_ci_letters"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        for i in (1, 2, 3):
            r[f"abs_rate_C{i}"] = r["full_absorption"] * r[f"share_C{i}"]
        if official and key in official:
            r["official_full_absorption"] = official[key]["metrics"]["mean_full_absorption_score"]
            r["official_absorption"] = official[key]["metrics"]["mean_absorption_fraction_score"]
        rows[key] = r
    archs = sorted(set(r["arch"] for r in rows.values()))
    trend = {}
    TR = ["full_absorption", "absorption", "share_C1", "share_C2", "share_C3", "rest_full", "rest_orth", "probe_fires",
          "chance_explained_capped", "abs_rate_C1", "abs_rate_C2", "abs_rate_C3", "mean_split", "abs_cos_main_abs_median"]
    for ar in archs:
        rr = sorted([r for r in rows.values() if r["arch"] == ar], key=lambda r: r["width"])
        trend[ar] = dict(widths=[r["width"] for r in rr])
        for k in TR:
            vals = [r[k] for r in rr]
            rho = stats.spearmanr(trend[ar]["widths"], vals)[0] if len(rr) > 2 else (float(np.sign(vals[-1] - vals[0])) if len(rr) == 2 else float("nan"))
            trend[ar][k] = dict(values=vals, spearman=float(rho) if np.isfinite(rho) else None)
        fa = [r["full_absorption"] for r in rr]
        trend[ar]["full_fold_smallest_to_largest"] = fa[-1] / fa[0]
    blk = dict(rows=rows, archs=archs, trend=trend, n_checkpoints=len(rows))
    blk["runtime_seconds_total"] = float(sum(c["seconds"] for c in C.values()))
    allr = list(rows.values())
    blk["max_rest_full"] = max(r["rest_full"] for r in allr)
    blk["max_rest_orth"] = max(r["rest_orth"] for r in allr)
    blk["max_share_C1"] = max(r["share_C1"] for r in allr)
    blk["min_share_C1"] = min(r["share_C1"] for r in allr)
    blk["total_full_prompts"] = int(sum(r["n_full"] for r in allr))
    # pooled event-weighted shares
    nf = np.array([r["n_full"] for r in allr], float)
    for i in (1, 2, 3):
        blk[f"pooled_share_C{i}"] = float(np.sum(nf * np.array([r[f"share_C{i}"] for r in allr])) / nf.sum())
    blk["pooled_rest_full"] = float(np.sum(nf * np.array([r["rest_full"] for r in allr])) / nf.sum())
    if official:
        a = np.array([r["full_absorption"] for r in allr if "official_full_absorption" in r])
        b = np.array([r["official_full_absorption"] for r in allr if "official_full_absorption" in r])
        a2 = np.array([r["absorption"] for r in allr if "official_absorption" in r])
        b2 = np.array([r["official_absorption"] for r in allr if "official_absorption" in r])
        if len(a) > 2:
            blk["agreement_official"] = dict(n=len(a), full_pearson=float(stats.pearsonr(a, b)[0]), full_spearman=float(stats.spearmanr(a, b)[0]),
                                             full_mean_abs_diff=float(np.mean(np.abs(a - b))),
                                             frac_pearson=float(stats.pearsonr(a2, b2)[0]), frac_spearman=float(stats.spearmanr(a2, b2)[0]),
                                             frac_mean_abs_diff=float(np.mean(np.abs(a2 - b2))))
    # pooled within-architecture permutation test of width trend
    def strat_perm(k, n_perm=20000, seed=0):
        rng = np.random.default_rng(seed)
        W = np.array([np.log2(r["width"]) for r in allr]); Y = np.array([r[k] for r in allr]); Aa = np.array([r["arch"] for r in allr])
        obs = stats.spearmanr(W, Y)[0]; null = np.empty(n_perm)
        for t in range(n_perm):
            Wp = W.copy()
            for ar in archs:
                idx = np.where(Aa == ar)[0]; Wp[idx] = rng.permutation(W[idx])
            null[t] = stats.spearmanr(Wp, Y)[0]
        return dict(rho=float(obs), p_two_sided=float(np.mean(np.abs(null) >= abs(obs) - 1e-12)))
    blk["pooled_trend"] = {k: strat_perm(k) for k in ["full_absorption", "share_C1", "share_C2", "share_C3", "rest_full",
                                                      "chance_explained_capped", "abs_rate_C2", "abs_rate_C3", "probe_fires"]}
    # split stratification: pooled over checkpoints, letters with >1 main vs 1
    s1r = [(r["full_split1"], r["n_prompts_split1"]) for r in allr if r["n_prompts_split1"]]
    sgr = [(r["full_split_gt1"], r["n_prompts_split_gt1"]) for r in allr if r["n_prompts_split_gt1"]]
    blk["split_strat_pooled"] = dict(full_split1=float(sum(a * n for a, n in s1r) / sum(n for _, n in s1r)),
                                     full_split_gt1=float(sum(a * n for a, n in sgr) / sum(n for _, n in sgr)) if sgr else None,
                                     n_ckpt_with_split_gt1=len(sgr),
                                     n_ckpt_split_gt1_lower=int(sum(1 for r in allr if r["n_prompts_split_gt1"] and r["full_split_gt1"] < r["full_split1"])))
    return blk

OFF = R("confirm_cache/saebench_official_absorption.json")
OUT["p2_pythia"] = p2_block("results/confirmatory_p2_saebench.json", OFF)
OUT["p2_pythia"]["setup"] = dict(model="EleutherAI/pythia-160m-deduped", layer=8, hook="resid_post", release="adamkarvonen/saebench_pythia-160m-deduped_*_date-0108")
gp = os.path.join(ROOT, "results/confirmatory_p2_saebench_gemma.json")
if os.path.exists(gp):
    import glob
    OUT["p2_gemma"] = p2_block("results/confirmatory_p2_saebench_gemma.json")
    GN = {"BatchTopK": "batch_top_k", "TopK": "top_k", "JumpRelu": "jump_relu", "MatryoshkaBatchTopK": "matryoshka_batch_top_k"}
    for key, r in OUT["p2_gemma"]["rows"].items():
        w = int(np.log2(r["width"]))
        f = glob.glob(os.path.join(ROOT, f"phase4_cache/hf/hub/models--canrager--saebench_gemma-2-2b_width-2pow{w}_date-0107/snapshots/*/gemma-2-2b_{GN[r['arch']]}_width-2pow{w}_date-0107/resid_post_layer_12/{r['trainer'].split('/')[-2]}/eval_results.json"))
        if f:
            e = json.load(open(f[0]))
            r["official_l0"] = e["l0"]; r["official_fve"] = e["frac_variance_explained"]; r["official_frac_recovered"] = e.get("frac_recovered")
    OUT["p2_gemma"]["setup"] = dict(model="gemma-2-2b (ungated mirror unsloth/gemma-2-2b; weights identical in architecture/config)", layer=12,
                                    hook="resid_post", release="canrager/saebench_gemma-2-2b_width-2pow{14,16}_date-0107",
                                    meta=R("confirm_cache/gemma/meta.json"))
    OUT["p2_gemma"]["setup"]["meta"].pop("f1_probe", None)

# ---------------------------------------------------------------- Pythia CoDI vs BatchTopK autopsy (5 seeds each)
import pandas as pd
D1 = R("results/evergreen_autopsy.json")
aut = {}
for m in ["BatchTopK", "CoDI"]:
    dd = [d for d in D1 if d["method"] == m]
    rows = [r for d in dd for r in d["rows"]]
    full = [r for r in rows if r["kind"] == "full"]; sil = [r for r in rows if r["silent"]]
    per_seed = [float(np.mean([r["kind"] == "full" for r in d["rows"]])) for d in sorted(dd, key=lambda d: d["seed"])]
    aut[m] = dict(n_saes=len(dd), n_prompts_per_sae=len(dd[0]["rows"]), n_prompts_total=len(rows), n_full=len(full),
                  full_rate=len(full) / len(rows), full_rate_per_seed=per_seed,
                  abs_cos_wmain_wabs_full_mean=float(np.mean([np.mean(np.abs(r["cos_w_mm"])) for r in full])),
                  abs_cos_wmain_wabs_partial_mean=float(np.mean([np.mean(np.abs(r["cos_w_mm"])) for r in rows if r["kind"] == "partial"])),
                  cos_wabs_probe_full_mean=float(np.mean([r["abs_cos_p"] for r in full])),
                  cos_wmain_probe_full_mean=float(np.mean([np.mean(r["main_cos_p"]) for r in full])),
                  abs_cos_emain_wabs_full_mean=float(np.mean([np.mean(np.abs(r["cos_e_main_w_abs"])) for r in full])),
                  chance_abs_cos_null=float(np.mean([d["g"]["null_abs_cos"] for d in dd])),
                  p_full_given_silent=sum(1 for r in sil if r["kind"] == "full") / len(sil),
                  p_full_given_silent_null=float(np.mean([r["perm_full"] for r in sil])),
                  main_pre_over_thr_full_median=float(np.median([max(r["main_pre"]) / r["thr"] for r in full])),
                  frac_main_subthreshold_positive_full=float(np.mean([0 < max(r["main_pre"]) < r["thr"] for r in full])),
                  main_rank_full_median=float(np.median([r["main_rank"] for r in full])),
                  multi_main_full_rate=float(np.mean([r["kind"] == "full" for r in rows if r["n_main"] > 1])) if any(r["n_main"] > 1 for r in rows) else None,
                  single_main_full_rate=float(np.mean([r["kind"] == "full" for r in rows if r["n_main"] == 1])))
    aut[m]["chance_explained"] = aut[m]["p_full_given_silent_null"] / aut[m]["p_full_given_silent"]
a, b = np.array(aut["BatchTopK"]["full_rate_per_seed"]), np.array(aut["CoDI"]["full_rate_per_seed"])
aut["paired_full_rate_diff_codi_minus_btk"] = dict(mean=float(np.mean(b - a)), per_seed=(b - a).tolist(),
                                                     p_wilcoxon=float(stats.wilcoxon(b, a).pvalue), p_ttest=float(stats.ttest_rel(b, a).pvalue))
aut["decoder_cos_ratio_btk_over_codi_full"] = aut["BatchTopK"]["abs_cos_wmain_wabs_full_mean"] / aut["CoDI"]["abs_cos_wmain_wabs_full_mean"]
df3 = pd.DataFrame(R("results/evergreen_autopsy3.json"))
df4 = pd.DataFrame(R("results/evergreen_autopsy4.json"))
for m in ["BatchTopK", "CoDI"]:
    f3 = df3[(df3.m == m) & (df3.kind == "full")]
    aut[m]["absorber_subtraction_restores_full"] = float(((f3.pre - f3.c_abs) > f3.thr).mean())
    aut[m]["absorber_contrib_negative_frac_full"] = float((f3.c_abs < 0).mean())
    f4 = df4[(df4.m == m) & (df4.kind == "full")]
    aut[m]["tied_encoder_fires_full"] = float((f4.tied > f4.thr).mean())
    aut[m]["probe_only_encoder_fires_full"] = float((f4.probe > f4.thr).mean())
    aut[m]["n_full_autopsy4"] = int(len(f4))
    aut[m]["per_seed"] = {}
    for sd in sorted(f3.sd.unique()):
        g3 = f3[f3.sd == sd]; g4 = f4[f4.sd == sd]
        d1 = [d for d in D1 if d["method"] == m and d["seed"] == sd][0]
        full1 = [r for r in d1["rows"] if r["kind"] == "full"]; sil1 = [r for r in d1["rows"] if r["silent"]]
        pfs = len(full1) / len(sil1); pnull = float(np.mean([r["perm_full"] for r in sil1]))
        aut[m]["per_seed"][int(sd)] = dict(absorber_subtraction_restores=float(((g3.pre - g3.c_abs) > g3.thr).mean()),
                                           probe_only_fires=float((g4.probe > g4.thr).mean()), tied_fires=float((g4.tied > g4.thr).mean()),
                                           chance_explained=pnull / pfs, full_rate=len(full1) / len(d1["rows"]),
                                           abs_cos_wmain_wabs_full=float(np.mean([np.mean(np.abs(r["cos_w_mm"])) for r in full1])))
for m in ["BatchTopK", "CoDI"]:
    dd = [d for d in D1 if d["method"] == m]
    rows = [r for d in dd for r in d["rows"]]
    full = [r for r in rows if r["kind"] == "full"]; none = [r for r in rows if r["kind"] == "none"]
    aut[m]["app_full_mean"] = float(np.mean([r["app"] for r in full])); aut[m]["app_none_mean"] = float(np.mean([r["app"] for r in none]))
    aut[m]["abs_act_full_median"] = float(np.median([r["abs_act"] for r in full]))
    aut[m]["probe_cos_sd_over_latents"] = float(np.mean([v[0] for d in dd for v in d["null_probe"].values()]))
    aut[m]["probe_cos_frac_ge_tau"] = float(np.mean([v[1] for d in dd for v in d["null_probe"].values()]))
    aut[m]["probe_cos_frac_ge_0p1"] = float(np.mean([v[2] for d in dd for v in d["null_probe"].values()]))
OUT["pythia_codi_autopsy"] = aut
# ---------------------------------------------------------------- protocol constants + Proposition 1 illustration
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "phase4"))
import experiments.confirm_channels as CC
from scipy.stats import norm
prot = dict(AF_COS=CC.AF_COS, FULL_COS=CC.FULL_COS, PROP=CC.PROP, MAXABS=CC.MAXABS, TOPK_FEATS=CC.TOPK_FEATS, N_PERM=CC.N_PERM)
try:
    import saebench_constants as SP
    prot.update(F1_JUMP_THRESHOLD=SP.F1_JUMP_THRESHOLD, MAX_K=SP.MAX_K, MIN_GT_PROBE_F1=SP.MIN_GT_PROBE_F1)
except Exception as e:
    prot["saebench_port_import_error"] = str(e)
OUT["protocol"] = prot
tau, rho = CC.FULL_COS, CC.PROP
ill = {}
for d_, k_ in [(768, 40), (2304, 40)]:
    ill[f"d{d_}_k{k_}_cosgate_pass_prob"] = 1 - norm.cdf(tau * np.sqrt(d_)) ** k_
f_med = aut["BatchTopK"]["abs_act_full_median"]
for lab, a_ in [("app_full_mean", aut["BatchTopK"]["app_full_mean"]), ("app_none_mean", aut["BatchTopK"]["app_none_mean"])]:
    z = np.sqrt(768) * rho * a_ / f_med
    ill[f"d768_k40_equal_f_{lab}"] = dict(a=a_, f=f_med, regime_ii=bool(a_ >= tau * f_med / rho), p_null_full=float(1 - norm.cdf(z) ** 40))
ill["isotropic_sd_d768"] = 1 / np.sqrt(768)
ill["isotropic_frac_ge_tau_d768"] = float(1 - norm.cdf(tau * np.sqrt(768)))
OUT["prop1_illustration"] = ill
RIJ = R("results/evergreen_pythia_rij.json")
OUT["pythia_rij"] = dict(description=RIJ["description"], pooled=RIJ["pooled"])
OUT["pythia_codi_training"] = dict(m=2048, k=32, steps=1600, approx_tokens="1.6M", seeds=5, source="experiments/evergreen_pythia_train.py; results/evergreen_autopsy_SUMMARY.md")

# ---------------------------------------------------------------- synthetic v2 (30 seeds)
V = R("results/v2_summary.json")
syn = {}
for m in ["BatchTopK", "CoDI", "OrtSAE", "C2R", "UniDI_matched", "CoDI_shuffled", "ExDI_matched"]:
    if m in V["summary"]:
        s = V["summary"][m]
        syn[m] = {k: s[k] for k in ["absorption", "fvu", "dead", "l0", "parent_child_cos", "abs_hungarian"] if k in s}
syn["n_seeds"] = V["n_seeds"]; syn["lambdas"] = V["lambdas"]
syn["codi_relative_reduction_vs_btk"] = 1 - syn["CoDI"]["absorption"]["mean"] / syn["BatchTopK"]["absorption"]["mean"]
OUT["synthetic_v2"] = syn

# ---------------------------------------------------------------- v3: C2 specificity, semantic hierarchy, frozen-decoder pursuit
C2J = R("results/v3_c2_specificity.json")
OUT["v3_c2"] = dict(aggregate=C2J["aggregate"], checkpoints={k: v["summary"] for k, v in C2J["checkpoints"].items()},
                    fpr_main_over_fpr_cal={m: C2J["aggregate"][m]["fpr_main"]["mean"] / C2J["aggregate"][m]["fpr_probe_cal"]["mean"] for m in ["pythia", "gemma"]})
SEMJ = R("results/v3_semantic_hierarchy.json")
sem = dict(aggregate=SEMJ["aggregate"], data={}, checkpoints={}, folds={})
for m in ["pythia", "gemma"]:
    d = SEMJ["models"][m]["data"]
    sem["data"][m] = {k: d[k] for k in ["cats", "n_words", "n_test_words", "n_train_prompts", "n_test_prompts", "n_absorption_prompts",
                                         "mean_f1", "mean_auroc", "f1_probe", "auroc_probe", "templates"]}
    sem["data"][m]["n_cats"] = len(d["cats"])
    cks = {}
    for k, v in SEMJ["models"][m]["checkpoints"].items():
        cks[k] = {kk: vv for kk, vv in v.items() if kk not in ("per_category", "split", "channels_ci")}
    sem["checkpoints"][m] = cks
    ws = sorted({v["width"] for v in cks.values()})
    for a in sorted({v["arch"] for v in cks.values()}):
        lo, hi = cks[f"{ws[0]}/{a}"]["full_absorption"], cks[f"{ws[-1]}/{a}"]["full_absorption"]
        sem["folds"][f"{m}/{a}"] = dict(lo=lo, hi=hi, fold=hi / lo, w_lo=ws[0], w_hi=ws[-1])
    sem["data"][m]["max_rest_full"] = max(v["channels"]["rest_full"] for v in cks.values())
    sem["data"][m]["max_rest_orth"] = max(v["channels"]["rest_orth"] for v in cks.values())
    sem["data"][m]["max_restR_full"] = max(v["channels"]["restR_full"] for v in cks.values())
    sem["data"][m]["min_fprm_recall"] = min(v["C2_fprm_recall_full"] for v in cks.values())
    sem["data"][m]["n_full_min"] = min(v["channels"]["n_full"] for v in cks.values())
    sem["data"][m]["n_full_max"] = max(v["channels"]["n_full"] for v in cks.values())
OUT["v3_semantic"] = sem

import experiments.v3_pursuit as VP
import hashlib


def pursuit_block(source_files, widths_fz):
    """Frozen-decoder pursuit summary. source_files: {model: [json paths]} (later files add checkpoints, never override)."""
    pur = dict(config=dict(T_STEPS=VP.T_STEPS, L0_TOL=VP.L0_TOL, N_CAL=VP.N_CAL, N_FVE=VP.N_FVE, N_TR_RED=VP.N_TR_RED["pythia"], N_TE_RED=VP.N_TE_RED,
                           modes_by_model=VP.MODES_BY_MODEL),
               source_files={}, rows={}, summary={})
    for m, fns in source_files.items():
        seen = set()
        for fn in fns:
            pur["source_files"][fn] = hashlib.sha256(open(os.path.join(ROOT, fn), "rb").read()).hexdigest()
            J = R(fn)
            for k, v in J.items():
                if k in seen:
                    continue
                seen.add(k)
                b = v["modes"]["baseline"]
                for mode, d in v["modes"].items():
                    fx, rd = d["fixed"], d["rediscovered"]
                    pur["rows"][f"{m}/{k}/{mode}"] = dict(
                        model=m, width=v["width"], arch=v["arch"], mode=mode, l0=d["l0"], fve=d["fve"], l0_rel_err_cal=d["l0_rel_err"],
                        l0_rel_vs_base=abs(d["l0"] - b["l0"]) / b["l0"], l0_abs_prompts=d["l0_absorption_prompts"],
                        l0_abs_prompts_ratio=d["l0_absorption_prompts"] / b["l0_absorption_prompts"],
                        full=fx["full_absorption"], absorption=fx["absorption"], full_ratio=fx["full_absorption"] / b["fixed"]["full_absorption"],
                        abs_ratio=fx["absorption"] / b["fixed"]["absorption"], dfve=d["fve"] - b["fve"],
                        restore=fx.get("restore_main_on_base_full"), still_full=fx.get("still_full_on_base_full"),
                        red_full=rd["full_absorption"], red_full_ratio=rd["full_absorption"] / b["rediscovered"]["full_absorption"],
                        split_jaccard=d["split_jaccard_vs_fixed"], lam=d["calibration"].get("lam"), n_base_full=v["p2_channels"]["n_full"],
                        p2_share_C2=v["p2_channels"]["share_C2"], p2_share_C1=v["p2_channels"]["share_C1"])
    rows = pur["rows"]
    def sel(**kw): return [r for r in rows.values() if all(r[a] == b for a, b in kw.items())]
    def rng(rs, key): return dict(min=min(r[key] for r in rs), max=max(r[key] for r in rs), median=float(np.median([r[key] for r in rs])), n=len(rs))
    S_ = {}
    S_["n_ckpt"] = {m: len(sel(model=m, mode="baseline")) for m in ["pythia", "gemma"]}
    S_["n_ckpt_total"] = sum(S_["n_ckpt"].values())
    S_["n_ckpt_by_width"] = {str(w): len(sel(width=w, mode="baseline")) for w in sorted({r["width"] for r in rows.values()})}
    for mode in ["semi_fista", "mp_zero", "fista_zero"]:
        for m in ["pythia", "gemma", "all"]:
            rs = sel(mode=mode) if m == "all" else sel(model=m, mode=mode)
            if not rs: continue
            e = {key: rng(rs, key) for key in ["full_ratio", "abs_ratio", "dfve", "restore", "l0_rel_vs_base", "red_full_ratio", "l0_abs_prompts_ratio", "still_full"]
                 if all(r[key] is not None for r in rs)}
            e["n_full_up"] = sum(r["full_ratio"] > 1 for r in rs); e["n_red_full_up"] = sum(r["red_full_ratio"] > 1 for r in rs)
            e["n_abs_up"] = sum(r["abs_ratio"] > 1 for r in rs)
            S_[f"{mode}/{m}"] = e
            # per-width breakdown (used for the 65k rows in v4)
            for w in sorted({r["width"] for r in rs}):
                rw = [r for r in rs if r["width"] == w]
                ew = {key: rng(rw, key) for key in ["full_ratio", "dfve", "restore", "red_full_ratio"]}
                ew["n_full_up"] = sum(r["full_ratio"] > 1 for r in rw)
                S_[f"{mode}/{m}/{w}"] = ew
    fz = sel(mode="fista_zero")
    fz_ok = [r for r in fz if r["l0_rel_vs_base"] <= VP.L0_TOL]
    S_["fista_zero_l0_failed"] = [f"{r['model']}/{r['width']}/{r['arch']}" for r in fz if r["l0_rel_vs_base"] > VP.L0_TOL]
    S_["fista_zero_l0_failed_rel"] = [r["l0_rel_vs_base"] for r in fz if r["l0_rel_vs_base"] > VP.L0_TOL]
    for w in widths_fz:
        rs = [r for r in fz_ok if r["width"] == w]
        S_[f"fista_zero_ok/{w}"] = {key: rng(rs, key) for key in ["full_ratio", "dfve", "restore", "l0_abs_prompts_ratio", "red_full_ratio"]}
    S_["fista_zero_ok/all"] = {key: rng(fz_ok, key) for key in ["full_ratio", "dfve", "restore", "l0_abs_prompts_ratio"]}
    pm = [r for r in rows.values() if r["mode"] != "baseline" and not (r["mode"] == "fista_zero" and r["l0_rel_vs_base"] > VP.L0_TOL)]
    S_["max_l0_rel_vs_base_matched"] = max(r["l0_rel_vs_base"] for r in pm)
    S_["max_restore_all_modes"] = max(r["restore"] for r in pm)
    S_["max_restore_pythia_all_modes"] = max(r["restore"] for r in pm if r["model"] == "pythia")
    S_["base_full_by_ckpt"] = {f"{r['model']}/{r['width']}/{r['arch']}": r["full"] for r in sel(mode="baseline")}
    sm = max(sel(mode="semi_fista"), key=lambda r: r["restore"])
    S_["semi_fista_max_restore_ckpt"] = dict(model=sm["model"], width=sm["width"], arch=sm["arch"], restore=sm["restore"], n_base_full=sm["n_base_full"])
    pur["summary"] = S_
    return pur


# v3 (frozen snapshot, 11 SAEs) -- unchanged so every v3 number regenerates identically
OUT["v3_pursuit"] = pursuit_block({"pythia": ["results/v3_pursuit_pythia_frozen.json"], "gemma": ["results/v3_pursuit_gemma_frozen.json"]}, [4096, 16384])
# v4: complete pursuit (the finished V3-2 worker files add the 65k checkpoints; the ≤16k entries are byte-identical to the frozen
# snapshot, checked in audit_paper_numbers.py; Pythia 65k Matryoshka comes from the V4-2 completion run of the same code)
OUT["v4_pursuit"] = pursuit_block({"pythia": ["results/v3_pursuit_pythia.json", "results/v4_pursuit_pythia_65k_matryoshka.json"],
                                   "gemma": ["results/v3_pursuit_gemma.json"]}, [4096, 16384, 65536])

# ---------------------------------------------------------------- v4: multi-layer Gemma Scope replication (L5/L12/L20 x 16k/65k JumpReLU)
MLJ = R("results/v4_multilayer.json")
ml = dict(source_sha256=hashlib.sha256(open(os.path.join(ROOT, "results/v4_multilayer.json"), "rb").read()).hexdigest(),
          pooled=MLJ["pooled"], rows={}, data={})
for s in MLJ["summary"]:
    ck = MLJ["layers"][str(s["layer"])]["checkpoints"][s["key"]]
    ml["rows"][f"L{s['layer']}/{s['key']}"] = dict({k: v for k, v in s.items() if k != "share_ci"}, width=ck["width"], share_ci=s["share_ci"],
                                                    n_prompts=ck["channels"].get("n_prompts"), mean_split=ck["mean_split"], trainer=ck["trainer"],
                                                    chance_explained_capped=min(1.0, s["chance_explained"]))
for L, d in MLJ["layers"].items():
    dd = d["data"]
    ml["data"][L] = dict(n_train=dd["n_train"], n_test=dd["n_test"], n_absorption_prompts=dd["n_absorption_prompts"],
                         n_letters_f1_gt_0p6=dd["n_letters_f1_gt_0p6"], d=dd["d"])
mr = list(ml["rows"].values())
ml["pooled"]["selectivity_C2_over_wrong"] = MLJ["pooled"]["C2_fprm_recall_full"] / MLJ["pooled"]["wrong_recall_full"]
ml["range"] = {k: dict(min=min(r[k] for r in mr), max=max(r[k] for r in mr)) for k in
               ["full_absorption", "absorption", "rest_full", "rest_orth", "share_C1", "share_C2", "share_C3", "C2_fprm_recall_full", "wrong_recall_full",
                "chance_explained", "l0", "fve", "probe_fires", "f1_main", "n_full", "fpr_main"]}
ml["fold_16k_to_65k"] = {L: ml["rows"][f"L{L}/65536/JumpRelu"]["full_absorption"] / ml["rows"][f"L{L}/16384/JumpRelu"]["full_absorption"] for L in ["5", "12", "20"]}
ml["min_C2_over_wrong_per_sae"] = min(r["C2_fprm_recall_full"] / max(r["wrong_recall_full"], 1e-12) for r in mr)
ml["n_sae_C2_gt_wrong"] = sum(r["C2_fprm_recall_full"] > r["wrong_recall_full"] for r in mr)
ml["full_increases_with_depth"] = {w: all(ml["rows"][f"L{a}/{w}/JumpRelu"]["full_absorption"] < ml["rows"][f"L{b}/{w}/JumpRelu"]["full_absorption"]
                                          for a, b in [("5", "12"), ("12", "20")]) for w in ["16384", "65536"]}
OUT["v4_multilayer"] = ml

# ---------------------------------------------------------------- v4: unsupervised encoder-decoder re-alignment (+ NNLS support refit)
RAJ = R("results/v4_encoder_realignment_summary.json")
ra = dict(source_sha256={f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest() for f in
                         ["results/v4_encoder_realignment_summary.json", "results/v4_encoder_realignment_semantic_pythia.json",
                          "results/v4_encoder_realignment_semantic_gemma.json"]},
          notes=RAJ["notes"], rows={}, geometry={}, base_cal_l0={})
for r in RAJ["rows"]:
    w, a = r["ckpt"].split("/")
    ra["rows"][f"{r['model']}/{r['ckpt']}/{r['kind']}/{r['beta']}"] = dict(r, width=int(w), arch=a)
for k, v in RAJ["per_checkpoint"].items():
    ra["geometry"][k] = v["geometry"]; ra["base_cal_l0"][k] = v["base_cal_l0"]
rows4 = list(ra["rows"].values())
def rsel(**kw): return [r for r in rows4 if all(r[a] == b for a, b in kw.items())]
def rng2(rs, key, f=lambda x: x): return dict(min=min(f(r[key]) for r in rs), max=max(f(r[key]) for r in rs), median=float(np.median([f(r[key]) for r in rs])), n=len(rs))
NONMAT = ("BatchTopK", "JumpRelu")          # L0-matched non-Matryoshka; Standard is excluded (L0 not matched, see notes)
summ = {}
for beta in [0.5, 1.0]:
    for kind in ["refit", "raw"]:
        rs = [r for r in rsel(kind=kind, beta=beta) if r["arch"] in NONMAT]
        r65 = [r for r in rs if r["width"] == 65536]
        mt = [r for r in rsel(kind=kind, beta=beta) if r["arch"] == "MatryoshkaBatchTopK"]
        tg = f"{kind}/{beta}"
        summ[tg + "/nonmat"] = {k: rng2(rs, k) for k in ["restore_fixed", "restore_red", "d_fve_vs_orig", "d_fixed_full_vs_orig", "d_fixed_f1_vs_orig", "d_red_full_vs_orig", "l0", "fve"]}
        summ[tg + "/nonmat"]["persist"] = rng2(rs, "restore_fixed", lambda x: 1 - x)
        summ[tg + "/nonmat"]["rel_full_drop"] = dict(min=min(-r["d_fixed_full_vs_orig"] / (r["fixed_full"] - r["d_fixed_full_vs_orig"]) for r in rs),
                                                    max=max(-r["d_fixed_full_vs_orig"] / (r["fixed_full"] - r["d_fixed_full_vs_orig"]) for r in rs))
        summ[tg + "/nonmat"]["n_full_down"] = sum(r["d_fixed_full_vs_orig"] < 0 for r in rs)
        summ[tg + "/nonmat"]["n_red_full_down"] = sum(r["d_red_full_vs_orig"] < 0 for r in rs)
        summ[tg + "/nonmat"]["n_f1_up"] = sum(r["d_fixed_f1_vs_orig"] > 0 for r in rs)
        summ[tg + "/nonmat65"] = {k: rng2(r65, k) for k in ["restore_fixed", "d_fve_vs_orig", "d_fixed_full_vs_orig", "d_fixed_f1_vs_orig", "l0"]}
        summ[tg + "/nonmat65"]["n_f1_up"] = sum(r["d_fixed_f1_vs_orig"] > 0 for r in r65)
        summ[tg + "/mat"] = {k: rng2(mt, k) for k in ["restore_fixed", "d_fve_vs_orig", "d_fixed_full_vs_orig", "d_fixed_f1_vs_orig"]}
        summ[tg + "/mat"]["n_full_up"] = sum(r["d_fixed_full_vs_orig"] > 0 for r in mt)
# both refit betas pooled (non-Matryoshka, L0-matched)
rb = [r for r in rows4 if r["kind"] == "refit" and r["beta"] in (0.5, 1.0) and r["arch"] in NONMAT]
summ["refit/both/nonmat"] = {k: rng2(rb, k) for k in ["restore_fixed", "restore_red", "d_fve_vs_orig", "d_fixed_full_vs_orig", "l0"]}
summ["refit/both/nonmat"]["l0_drop"] = dict(min=min(ra["rows"][f"{r['model']}/{r['ckpt']}/raw/0.0"]["l0"] - r["l0"] for r in rb),
                                            max=max(ra["rows"][f"{r['model']}/{r['ckpt']}/raw/0.0"]["l0"] - r["l0"] for r in rb))
r65b = [r for r in rb if r["width"] == 65536]
summ["refit/both/nonmat65"] = {k: rng2(r65b, k) for k in ["restore_fixed", "d_fixed_f1_vs_orig", "d_fve_vs_orig", "d_fixed_full_vs_orig"]}
# raw (no refit) FVE collapse
rawall = [r for r in rows4 if r["kind"] == "raw" and r["beta"] > 0]
mn = min(rawall, key=lambda r: r["fve"])
summ["raw_min_fve"] = dict(fve=mn["fve"], model=mn["model"], ckpt=mn["ckpt"], beta=mn["beta"])
summ["raw/nonmat/all_beta"] = {k: rng2([r for r in rawall if r["arch"] in NONMAT], k) for k in ["d_fve_vs_orig", "fve"]}
summ["refit0_dfve"] = rng2(rsel(kind="refit", beta=0.0), "d_fve_vs_orig")
# Standard (ReLU): L0 not matched under re-alignment -> reported, excluded from matched claims
st = [r for r in rows4 if r["arch"] == "Standard" and r["beta"] > 0]
summ["standard_l0"] = rng2(st, "l0"); summ["standard_base_l0"] = rng2(rsel(arch="Standard", kind="raw", beta=0.0), "l0")
# comparison with frozen-decoder pursuit on the same 65k non-Matryoshka checkpoints (same restoration definition, fixed split)
P4 = OUT["v4_pursuit"]["rows"]
cmp_ = []
for r in r65b:
    k = f"{r['model']}/{r['ckpt']}"
    sf, mp = P4[f"{k}/semi_fista"], P4[f"{k}/mp_zero"]
    cmp_.append(dict(ckpt=k, beta=r["beta"], refit_restore=r["restore_fixed"], semi_restore=sf["restore"], mp_restore=mp["restore"],
                     ratio_semi=r["restore_fixed"] / sf["restore"], ratio_mp=r["restore_fixed"] / mp["restore"],
                     refit_dfull=r["d_fixed_full_vs_orig"], semi_dfull=sf["full"] - P4[f"{k}/baseline"]["full"], mp_dfull=mp["full"] - P4[f"{k}/baseline"]["full"]))
summ["vs_pursuit65"] = dict(rows=cmp_, ratio_semi=dict(min=min(c["ratio_semi"] for c in cmp_), max=max(c["ratio_semi"] for c in cmp_)),
                            ratio_mp=dict(min=min(c["ratio_mp"] for c in cmp_), max=max(c["ratio_mp"] for c in cmp_)))
# geometry: encoder-decoder alignment of the original SAEs
summ["geometry"] = {k: dict(min=min(g[k] for g in ra["geometry"].values()), max=max(g[k] for g in ra["geometry"].values()))
                    for k in ["median_cos_e_w_all", "median_cos_e_w_mains"]}
summ["refit0_nonmat_dfull"] = rng2([r for r in rsel(kind="refit", beta=0.0) if r["arch"] in NONMAT], "d_fixed_full_vs_orig")
summ["refit0_nonmat_dfve"] = rng2([r for r in rsel(kind="refit", beta=0.0) if r["arch"] in NONMAT], "d_fve_vs_orig")
ra["summary"] = summ
import inspect
import experiments.v4_encoder_realignment as VR
ra["config"] = dict(BETAS=VR.BETAS, BETAS_SEM=VR.BETAS_SEM, REFIT_BETAS=VR.REFIT_BETAS, N_STAT=VR.N_STAT, N_CAL=VR.N_CAL, N_FVE=VR.N_FVE,
                    N_TR_RED=VR.N_TR_RED, N_TE_RED=VR.N_TE_RED, VARIANT_DEFAULT="moment",
                    NNLS_STEPS=inspect.signature(VR._nnls).parameters["steps"].default)
# semantic hierarchy (65k; raw re-alignment, beta in {0, .5, 1}; no NNLS refit was run on this task)
sem4 = {}
for m in ["pythia", "gemma"]:
    J = R(f"results/v4_encoder_realignment_semantic_{m}.json")
    for k, v in J.items():
        for be, d in v["betas"].items():
            fx = d["fixed"]
            sem4[f"{m}/{k}/{be}"] = dict(model=m, ckpt=k, arch=v["arch"], width=v["width"], beta=float(be), l0=d["l0"], fve=d["fve"], full=fx["full_absorption"],
                                         absorption=fx["absorption"], f1=fx["main_f1"], restore=fx.get("restore_main_on_base_full"),
                                         red_full=d["rediscovered"]["full_absorption"])
for r in sem4.values():
    b0 = sem4[f"{r['model']}/{r['ckpt']}/0.0"]
    r["d_full"] = r["full"] - b0["full"]; r["d_fve"] = r["fve"] - b0["fve"]; r["d_f1"] = r["f1"] - b0["f1"]
ssum = {}
for m in ["pythia", "gemma"]:
    rs = [r for r in sem4.values() if r["model"] == m and r["beta"] > 0]
    ssum[m] = dict(restore=rng2(rs, "restore"), persist=rng2(rs, "restore", lambda x: 1 - x), d_full=rng2(rs, "d_full"),
                   n=len(rs), n_full_up=sum(r["d_full"] > 0 for r in rs), n_full_down=sum(r["d_full"] < 0 for r in rs))
    nm = [r for r in rs if r["arch"] != "MatryoshkaBatchTopK"]
    ssum[m]["nonmat"] = dict(d_full=rng2(nm, "d_full"), n=len(nm), n_full_up=sum(r["d_full"] > 0 for r in nm), fve=rng2(nm, "fve"))
    mt = [r for r in rs if r["arch"] == "MatryoshkaBatchTopK"]
    ssum[m]["mat"] = dict(d_full=rng2(mt, "d_full"))
ssum["n_ckpt"] = len({(r["model"], r["ckpt"]) for r in sem4.values()})
ra["semantic"] = dict(rows=sem4, summary=ssum)
OUT["v4_realign"] = ra

# ---------------------------------------------------------------- v5: semantic NNLS refit + paired bootstrap CIs
import hashlib as _hl
S5 = R("results/v5_semantic_refit.json")
sem5 = {}
for key, v in S5["checkpoints"].items():
    m, w, a = key.split("/")
    for be, d in v["betas"].items():
        for mode in ("raw", "refit"):
            e = d[mode]; fx = e["fixed"]
            sem5[f"{key}/{mode}/{be}"] = dict(model=m, ckpt=f"{w}/{a}", arch=a, width=int(w), beta=float(be), mode=mode, l0=e["l0"], fve=e["fve"],
                                              full=fx["full_absorption"], absorption=fx["absorption"], f1=fx["main_f1"],
                                              restore=fx.get("restore_main_on_base_full"), n_base_full=fx.get("n_base_full"),
                                              red_full=e["rediscovered"]["full_absorption"], red_f1=e["rediscovered"]["main_f1"])
for r in sem5.values():
    b0 = sem5[f"{r['model']}/{r['ckpt']}/{r['mode']}/0.0"]; o0 = sem5[f"{r['model']}/{r['ckpt']}/raw/0.0"]
    r["d_full"] = r["full"] - b0["full"]; r["d_fve_vs_orig"] = r["fve"] - o0["fve"]; r["d_f1"] = r["f1"] - b0["f1"]; r["d_l0_vs_orig"] = r["l0"] - o0["l0"]
def _sel(**kw): return [r for r in sem5.values() if all((r[k] in v) if isinstance(v, (list, tuple, set)) else r[k] == v for k, v in kw.items())]
s5sum = dict(n_ckpt=len(S5["checkpoints"]), betas=S5["betas"])
for mode in ("raw", "refit"):
    rs = [r for r in _sel(mode=mode) if r["beta"] > 0]
    s5sum[mode] = dict(fve=rng2(rs, "fve"), n=len(rs), n_full_up=sum(r["d_full"] > 0 for r in rs), n_full_down=sum(r["d_full"] < 0 for r in rs))
    for m in ("pythia", "gemma"):
        nm = [r for r in rs if r["model"] == m and r["arch"] != "MatryoshkaBatchTopK"]
        s5sum[mode][m] = dict(restore=rng2(nm, "restore"), d_full=rng2(nm, "d_full"), d_fve=rng2(nm, "d_fve_vs_orig"), fve=rng2(nm, "fve"),
                              n_full_up=sum(r["d_full"] > 0 for r in nm), n=len(nm))
    mt = [r for r in rs if r["arch"] == "MatryoshkaBatchTopK"]
    s5sum[mode]["mat"] = dict(restore=rng2(mt, "restore"), d_full=rng2(mt, "d_full"))
    s5sum[mode]["refit_l0_drop"] = rng2(rs, "d_l0_vs_orig", lambda x: -x)
OUT["v5_semantic_refit"] = dict(source_sha256=_hl.sha256(open(os.path.join(ROOT, "results/v5_semantic_refit.json"), "rb").read()).hexdigest(), rows=sem5, summary=s5sum)
BS = R("results/v5_bootstrap_cis.json")
OUT["v5_bootstrap"] = dict(source_sha256=_hl.sha256(open(os.path.join(ROOT, "results/v5_bootstrap_cis.json"), "rb").read()).hexdigest(),
                           protocol=BS["protocol"], realign_letter=BS["realign_letter"], realign_letter_pooled=BS["realign_letter_pooled"],
                           pursuit_65k=BS["pursuit_65k"], pursuit_65k_pooled=BS["pursuit_65k_pooled"],
                           semantic_refit=BS["semantic_refit"], semantic_refit_pooled=BS["semantic_refit_pooled"])
EV5 = {}
for m in ("pythia", "gemma"):
    for k, v in R(f"results/v5_realign_letter_events_{m}.json").items():
        EV5[f"{m}/{k}"] = dict(repro=v["repro"], max_abs_repro_err=max(max(abs(x["full_abs_v4"] - x["full_abs_v5"]), abs((x["restore_v4"] or 0) - (x["restore_v5"] or 0))) for x in v["repro"].values()))
OUT["v5_letter_events"] = dict(checkpoints=EV5, max_abs_repro_err=max(x["max_abs_repro_err"] for x in EV5.values()), n_ckpt=len(EV5))

# ---------------------------------------------------------------- v5 final polish: probe-selection-bias validation + NNLS fairness
def _pb(model):
    d = R(f"results/v5_probe_bias_validation_{model}.json"); C = d["checkpoints"]
    rows = {}
    for k, v in C.items():
        o, h, fb = v["official"], v["heldout"], v["fpr_heldout"]
        rows[k] = dict(jaccard=v["split_mean_jaccard"], identical=v["split_identical_letters"], letters=v["split_letters"],
                       full_off=o["full_absorption"], full_ho=h["full_absorption"], d_full=h["full_absorption"] - o["full_absorption"],
                       rest_off=o["rest_full"], rest_ho=h["rest_full"], c1_off=o["share_C1"], c1_ho=h["share_C1"],
                       c2_off=o["share_C2"], c2_ho=h["share_C2"], n_full_off=o["n_full"], n_full_ho=h["n_full"],
                       recall_in=fb["fprm_recall_full_insample"], recall_ho=fb["fprm_recall_full_heldout_tau"], n_full_fpr=fb["n_full"],
                       fpr_main_B=fb["mean_fpr_main_B"], fpr_probe_B=fb["mean_fpr_probe_B"], max_fpr_excess_B=fb["max_fpr_excess_B"],
                       repro_err=abs(o["full_absorption"] - v["p2_reported"]["full_absorption"]))
    pool = lambda a, n: sum(r[a] * r[n] for r in rows.values()) / sum(r[n] for r in rows.values())
    rg = lambda a: dict(min=min(r[a] for r in rows.values()), max=max(r[a] for r in rows.values()), mean=float(np.mean([r[a] for r in rows.values()])))
    s = dict(n_ckpt=len(rows), jaccard=rg("jaccard"), d_full=rg("d_full"), abs_d_full_max=max(abs(r["d_full"]) for r in rows.values()),
             rest_off_max=rg("rest_off")["max"], rest_ho_max=rg("rest_ho")["max"], c1_off_max=rg("c1_off")["max"], c1_ho_max=rg("c1_ho")["max"],
             c1_off_pool=pool("c1_off", "n_full_off"), c1_ho_pool=pool("c1_ho", "n_full_ho"), c2_off=rg("c2_off"), c2_ho=rg("c2_ho"),
             recall_in_pool=pool("recall_in", "n_full_fpr"), recall_ho_pool=pool("recall_ho", "n_full_fpr"), recall_in_mean=rg("recall_in")["mean"], recall_ho_mean=rg("recall_ho")["mean"],
             recall_ho_min=rg("recall_ho")["min"], recall_in_min=rg("recall_in")["min"],
             max_fpr_excess_B=rg("max_fpr_excess_B")["max"], identical_frac=sum(r["identical"] for r in rows.values()) / sum(r["letters"] for r in rows.values()),
             max_repro_err=max(r["repro_err"] for r in rows.values()))
    return dict(protocol=dict(seed=d["seed"], n_train_words=d["n_train_words"], n_val_words=d["n_val_words"], n_test_words=d["n_test_words"],
                              n_absorption_prompts=d["n_absorption_prompts"], train_test_word_overlap=d["train_test_word_overlap"]),
                source_sha256=hashlib.sha256(open(os.path.join(ROOT, f"results/v5_probe_bias_validation_{model}.json"), "rb").read()).hexdigest(),
                rows=rows, summary=s)
PB = {m: _pb(m) for m in ("pythia", "gemma")}
_seedfull = {}
for sd in (0, 1, 2):
    fn = f"results/v5_probe_bias_validation_gemma{'' if sd == 0 else f'_seed{sd}'}.json"
    if os.path.exists(os.path.join(ROOT, fn)):
        for k, v in R(fn)["checkpoints"].items():
            _seedfull.setdefault(k, {})[sd] = v["heldout"]["full_absorption"]
_seedc2, _seedrest, _seedc1 = [], [], []
for sd in (0, 1, 2):
    fn = f"results/v5_probe_bias_validation_gemma{'' if sd == 0 else f'_seed{sd}'}.json"
    if os.path.exists(os.path.join(ROOT, fn)):
        for k, v in R(fn)["checkpoints"].items():
            _seedc2.append(v["heldout"]["share_C2"]); _seedrest.append(v["heldout"]["rest_full"]); _seedc1.append(v["heldout"]["share_C1"])
_shift = {k: float(np.mean(list(v.values()))) - PB["gemma"]["rows"][k]["full_off"] for k, v in _seedfull.items()}
PB["gemma_split_seeds_extra"] = dict(seedmean_shift=dict(min=min(_shift.values()), max=max(_shift.values()), mean=float(np.mean(list(_shift.values())))),
                                     per_ckpt_seedmean_shift=_shift, c2_ho_all=dict(min=min(_seedc2), max=max(_seedc2)), rest_ho_all_max=max(_seedrest), c1_ho_all_max=max(_seedc1))
PB["gemma_split_seeds"] = dict(per_ckpt=_seedfull, n_seeds=min(len(v) for v in _seedfull.values()),
                               max_range=max(max(v.values()) - min(v.values()) for v in _seedfull.values()),
                               max_abs_mean_shift=max(abs(float(np.mean(list(v.values()))) - PB["gemma"]["rows"][k]["full_off"]) for k, v in _seedfull.items()))
OUT["v5_probe_bias"] = PB
NF = R("results/v5_nnls_baseline_fairness.json")
OUT["v5_nnls_fairness"] = dict(source_sha256=hashlib.sha256(open(os.path.join(ROOT, "results/v5_nnls_baseline_fairness.json"), "rb").read()).hexdigest(),
                               summary=NF["summary"], rows=NF["rows"], pursuit_comparison_65k=NF["pursuit_comparison_65k"])


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating,)):
        x = float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x
json.dump(clean(OUT), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "verified_numbers.json"), "w"), indent=1)
print("wrote verified_numbers.json; sections:", list(OUT.keys()))

"""Analysis of P2 (results/confirmatory_p2_saebench[_gemma].json): per-checkpoint table, agreement with the official
SAEBench full-absorption numbers, Spearman trends across width per architecture, pooled trend with a
within-architecture permutation test, and the pre-registered predictions. Writes results/confirmatory_p2_summary.json."""
import json, os, sys, itertools
import numpy as np
from scipy import stats
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = json.load(open(os.path.join(ROOT, "results/confirmatory_p2_saebench.json")))["checkpoints"]
OFF = json.load(open(os.path.join(ROOT, "confirm_cache/saebench_official_absorption.json")))
G = None
gp = os.path.join(ROOT, "results/confirmatory_p2_saebench_gemma.json")
if os.path.exists(gp):
    G = json.load(open(gp))["checkpoints"]

KEYS = ["share_C1", "share_C2", "share_C3", "rest_full", "rest_orth", "rest_orth2", "rest5_full", "rest5_orth", "restR_full",
        "restR_orth", "C1_specific", "probe_fires", "tied_fires", "chance_explained_capped", "excess_above_chance",
        "median_abs_share_neg", "median_res_share_neg", "median_lat_share_neg", "frac_abs_inhibitory", "frac_abs_deficit_ge_0p5",
        "median_cos_abs_p", "frac_abs_cos_p_ge_0p1", "median_abs_deficit_frac"]


def row(key, c, official=None):
    ch = c["channels"]
    r = dict(key=key, model=c.get("model", "pythia"), width=c["width"], arch=c["arch"], l0=c["l0"], fve=c["frac_var_explained"],
             absorption=c["absorption"], full_absorption=c["full_absorption"], n_full=ch.get("n_full", 0), n_prompts=ch.get("n_prompts"),
             mean_split=c["mean_split"], full_split1=c["full_by_split"]["split1"]["full_rate"], full_split_gt1=c["full_by_split"]["split_gt1"]["full_rate"],
             n_letters_split_gt1=c["full_by_split"]["split_gt1"]["n_letters"],
             **{k: ch.get(k, float("nan")) for k in KEYS}, ci=c.get("channels_ci", {}), geometry=c["geometry_full"], recall=c["recall"])
    for i in (1, 2, 3):
        r[f"abs_rate_C{i}"] = r["full_absorption"] * r[f"share_C{i}"]
    if official:
        r["official_full_absorption"] = official["metrics"]["mean_full_absorption_score"]
        r["official_absorption"] = official["metrics"]["mean_absorption_fraction_score"]
    return r


rows = [row(k, c, OFF.get(k)) for k, c in R.items()]
archs = sorted(set(r["arch"] for r in rows))
out = dict(table=rows)
# agreement with official SAEBench
a = np.array([r["full_absorption"] for r in rows]); b = np.array([r["official_full_absorption"] for r in rows])
out["agreement_full_absorption_vs_official"] = dict(pearson=float(stats.pearsonr(a, b)[0]), spearman=float(stats.spearmanr(a, b)[0]),
                                                    mean_abs_diff=float(np.mean(np.abs(a - b))), max_abs_diff=float(np.max(np.abs(a - b))), n=len(a))
a2 = np.array([r["absorption"] for r in rows]); b2 = np.array([r["official_absorption"] for r in rows])
out["agreement_absorption_fraction_vs_official"] = dict(pearson=float(stats.pearsonr(a2, b2)[0]), spearman=float(stats.spearmanr(a2, b2)[0]),
                                                        mean_abs_diff=float(np.mean(np.abs(a2 - b2))))
TREND = ["full_absorption", "share_C1", "share_C2", "share_C3", "rest_full", "rest_orth", "rest_orth2", "chance_explained_capped",
         "excess_above_chance", "abs_rate_C1", "abs_rate_C2", "abs_rate_C3", "median_abs_share_neg", "probe_fires"]
per_arch = {}
for ar in archs:
    rr = sorted([r for r in rows if r["arch"] == ar], key=lambda r: r["width"])
    per_arch[ar] = {k: dict(values=[r[k] for r in rr], spearman=float(stats.spearmanr([r["width"] for r in rr], [r[k] for r in rr])[0])) for k in TREND}
out["per_arch_trend"] = per_arch


def strat_perm(k, n_perm=20000, seed=0):
    """Pooled Spearman(log width, metric) over all checkpoints; null permutes widths within architecture."""
    rng = np.random.default_rng(seed)
    W = np.array([np.log2(r["width"]) for r in rows]); Y = np.array([r[k] for r in rows]); A = np.array([r["arch"] for r in rows])
    obs = stats.spearmanr(W, Y)[0]
    null = []
    for _ in range(n_perm):
        Wp = W.copy()
        for ar in archs:
            idx = np.where(A == ar)[0]; Wp[idx] = rng.permutation(W[idx])
        null.append(stats.spearmanr(Wp, Y)[0])
    null = np.array(null)
    return dict(rho=float(obs), p_two_sided=float(np.mean(np.abs(null) >= abs(obs) - 1e-12)), p_increase=float(np.mean(null >= obs - 1e-12)))


out["pooled_trend"] = {k: strat_perm(k) for k in TREND}
# pre-registered predictions
pr = {}
pr["P2a_restoration_rises_with_width_rho_ge_0p7_each_arch"] = {
    m: {ar: per_arch[ar][m]["spearman"] >= 0.7 for ar in archs} for m in ["rest_full", "rest_orth"]}
pr["P2a_pooled"] = {m: out["pooled_trend"][m] for m in ["rest_full", "rest_orth"]}
w65 = [r for r in rows if r["width"] == 65536]
pr["P2b_restoration_ge_0p40_at_65k"] = {r["arch"]: dict(rest_full=r["rest_full"], rest_orth=r["rest_orth"], rest_orth2=r["rest_orth2"],
                                                       pass_=bool(max(r["rest_full"], r["rest_orth"]) >= 0.40)) for r in w65}
pr["P2c_chance_explained_vs_width"] = {ar: per_arch[ar]["chance_explained_capped"] for ar in archs}
pr["verdict"] = dict(
    P2a_rest_full_any_arch_pass=any(pr["P2a_restoration_rises_with_width_rho_ge_0p7_each_arch"]["rest_full"].values()),
    P2a_rest_orth_any_arch_pass=any(pr["P2a_restoration_rises_with_width_rho_ge_0p7_each_arch"]["rest_orth"].values()),
    P2b_any_arch_ge_0p40=any(v["pass_"] for v in pr["P2b_restoration_ge_0p40_at_65k"].values()))
out["preregistered"] = pr
if G:
    out["gemma_table"] = [row(k, c) for k, c in G.items()]
json.dump(out, open(os.path.join(ROOT, "results/confirmatory_p2_summary.json"), "w"), indent=1)

# ---------------- print compact tables
f = lambda x: f"{x:.3f}" if isinstance(x, float) and np.isfinite(x) else str(x)
print("agreement full:", out["agreement_full_absorption_vs_official"])
print("agreement absorption-fraction:", out["agreement_absorption_fraction_vs_official"])
hdr = ["key", "l0", "full_absorption", "official_full_absorption", "n_full", "share_C1", "share_C2", "share_C3", "rest_full", "rest_orth", "rest_orth2",
       "rest5_orth", "restR_orth", "probe_fires", "chance_explained_capped", "median_abs_share_neg", "median_res_share_neg", "frac_abs_inhibitory", "median_cos_abs_p", "full_split1", "full_split_gt1"]
print("\t".join(h[:10] for h in hdr))
for r in sorted(rows, key=lambda r: (r["arch"], r["width"])):
    print("\t".join(f(r.get(h)) if h != "key" else r["key"] for h in hdr))
if G:
    for r in out["gemma_table"]:
        print("gemma\t" + "\t".join(f(r.get(h)) if h != "key" else r["key"] for h in hdr if h != "official_full_absorption"))
for k in ["full_absorption", "share_C1", "rest_orth", "rest_full", "chance_explained_capped", "abs_rate_C1", "abs_rate_C2", "abs_rate_C3", "median_abs_share_neg"]:
    print(k, "per-arch rho", {ar: round(per_arch[ar][k]["spearman"], 2) for ar in archs}, "pooled", out["pooled_trend"][k])
print(json.dumps(pr["verdict"]))

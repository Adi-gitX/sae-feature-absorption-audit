"""Phase-4 (Pythia-160M-deduped, layer 8) figure, table and LaTeX macros, generated from
results/phase4_pythia_summary.json, results/phase4_pythia.json and results/phase4_tune.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.7, "savefig.pad_inches": 0.03,
                     "font.family": "serif", "font.serif": ["Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})
S = json.load(open("results/phase4_pythia_summary.json"))
D = json.load(open("results/phase4_pythia.json"))
T = json.load(open("results/phase4_tune.json"))
ARMS = ["BatchTopK", "CoDI", "UniDI_matched", "ExDI_matched", "CoDI_shuffled_gm", "CoDI_freq", "OrtSAE", "C2R"]
LAB = {"BatchTopK": "BatchTopK", "CoDI": "CoDI", "UniDI_matched": "UniDI-m", "ExDI_matched": "ExDI-m",
       "CoDI_shuffled_gm": "Shuffled-gm", "CoDI_freq": "Freq-only", "OrtSAE": "OrtSAE", "C2R": "C$^2$R"}
TAG = {"BatchTopK": "BTK", "CoDI": "CoDI", "UniDI_matched": "UniM", "ExDI_matched": "ExM", "CoDI_shuffled_gm": "ShufG",
       "CoDI_freq": "Freq", "OrtSAE": "Ort", "C2R": "Ctr"}
COL = {"BatchTopK": "0.35", "CoDI": "#c0392b", "UniDI_matched": "#7b3294", "ExDI_matched": "#2c7fb8",
       "CoDI_shuffled_gm": "#e08214", "CoDI_freq": "#4d9221", "OrtSAE": "#1b9e77", "C2R": "#d95f02"}
A, C = S["arms"], S["comparisons"]
os.makedirs("paper/figures", exist_ok=True); os.makedirs("paper/tables", exist_ok=True)

# Drawn at the 5.5in text width (no down-scaling in LaTeX), legend in one row below the panels.
fig, ax = plt.subplots(1, 4, figsize=(5.5, 2.45), gridspec_kw=dict(width_ratios=[1.05, 1.05, 1, 1]))
y = np.arange(len(ARMS))[::-1]
for yi, a in zip(y, ARMS):
    s = A[a]["absorption"]
    ax[0].errorbar(s["mean"], yi, xerr=[[s["mean"] - s["ci"][0]], [s["ci"][1] - s["mean"]]], fmt="o", ms=3,
                   color=COL[a], capsize=1.5, lw=0.9)
    xs = [r["absorption"] for r in D["runs"] if r["method"] == a]
    ax[0].scatter(xs, [yi] * len(xs), s=4, color=COL[a], alpha=0.35, lw=0)
ax[0].set_yticks(y); ax[0].set_yticklabels([LAB[a] for a in ARMS])
ax[0].set_xlabel("absorption"); ax[0].set_title("(a) absorption")
ax[0].xaxis.set_major_locator(MaxNLocator(3))
others = [a for a in ARMS if a != "CoDI"]
y2 = np.arange(len(others))[::-1]
for yi, b in zip(y2, others):
    st = C["absorption"][b]
    ax[1].errorbar(st["diff"], yi, xerr=[[st["diff"] - st["ci"][0]], [st["ci"][1] - st["diff"]]], fmt="s", ms=3,
                   color=COL[b], capsize=1.5, lw=0.9)
ax[1].axvline(0, color="k", lw=0.6)
ax[1].set_yticks(y2); ax[1].set_yticklabels([LAB[b] for b in others])
ax[1].set_xlabel(r"$\Delta$ (CoDI $-$ arm)"); ax[1].set_title("(b) paired $\Delta$")
ax[1].xaxis.set_major_locator(MaxNLocator(3))
for k, (met, xl) in enumerate([("fvu", "FVU"), ("ce_recovered", "CE recovered")]):
    axk = ax[2 + k]
    for a in ARMS:
        sx, sy = A[a][met], A[a]["absorption"]
        axk.errorbar(sx["mean"], sy["mean"], xerr=[[sx["mean"] - sx["ci"][0]], [sx["ci"][1] - sx["mean"]]],
                     yerr=[[sy["mean"] - sy["ci"][0]], [sy["ci"][1] - sy["mean"]]], fmt="o", ms=3.2, color=COL[a],
                     capsize=1.2, lw=0.8, label=LAB[a])
    axk.set_xlabel(xl); axk.xaxis.set_major_locator(MaxNLocator(3))
    axk.set_title("(c) vs. FVU" if k == 0 else "(d) vs. CE rec.")
ax[2].set_ylabel("absorption"); ax[3].sharey(ax[2]); ax[3].tick_params(labelleft=False)
h, l = ax[3].get_legend_handles_labels()
fig.tight_layout(pad=0.3, w_pad=0.5, rect=(0, 0.1, 1, 1))
fig.legend(h, l, loc="lower center", ncol=8, frameon=False, handletextpad=0.1, columnspacing=0.7, bbox_to_anchor=(0.5, -0.01))
for ext in ("pdf", "png"):
    fig.savefig(f"paper/figures/fig_phase4_pythia.{ext}", dpi=300, bbox_inches="tight")

def f(v, nd=3):
    return f"{v:.{nd}f}"
def sgn(v, nd=3):
    if abs(v) < 0.5 * 10 ** (-nd):  # rounds to zero: print unsigned, never "-0.000"
        return f"{0.0:.{nd}f}"
    return f"{v:+.{nd}f}".replace("-", "\\ensuremath{-}")
def pfmt(p):
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"
mac = {}
src = {}
meta = D["meta"]
mac["pNtrainTok"] = f"{meta['n_train_tok']:,}".replace(",", "{,}")
mac["pNletters"] = str(meta["n_letters_f1_gt_0p6"])
mac["pNabsPrompts"] = f"{meta['n_absorption_prompts']:,}".replace(",", "{,}")
mac["pSteps"] = f"{D['cfg']['steps']:,}".replace(",", "{,}")
mac["pCEclean"] = f(D["ce_ref"]["clean"], 2); mac["pCEzero"] = f(D["ce_ref"]["zero"], 2)
mac["pLamCoDI"] = f"{D['lambdas']['CoDI']:g}"; mac["pLamOrt"] = f"{D['lambdas']['OrtSAE']:g}"; mac["pLamCtr"] = f"{D['lambdas']['C2R']:g}"
mac["pGridCoDI"] = ", ".join(f"{v:g}" for v in T["grids"]["CoDI"])
mac["pGridOrt"] = ", ".join(f"{v:g}" for v in T["grids"]["OrtSAE"])
mac["pGridCtr"] = ", ".join(f"{v:g}" for v in T["grids"]["C2R"])
mac["pValFvuBTK"] = f(T["val_btk_fvu"], 3)
mac["pVerdict"] = S["gate2"]["verdict"]
_val = [r for r in T["runs"] if r["seed"] == 100]
mac["pValAbsBTK"] = f([r for r in _val if r["method"] == "BatchTopK"][0]["absorption"], 3)
mac["pValAbsCoDI"] = f([r for r in _val if r["method"] == "CoDI" and r["ortho"] == T["selected"]["CoDI"]][0]["absorption"], 3)
src["pValAbsBTK"] = "results/phase4_tune.json:runs[seed=100,BatchTopK].absorption"
src["pValAbsCoDI"] = "results/phase4_tune.json:runs[seed=100,CoDI,selected lambda].absorption"
mac["pNtestSAE"] = str(len(D["runs"])); src["pNtestSAE"] = "results/phase4_pythia.json:len(runs)"
for a in ARMS:
    t = TAG[a]
    for met, key, nd in [("absorption", "Abs", 3), ("full_absorption", "Full", 3), ("fvu", "Fvu", 4),
                         ("ce_recovered", "Ce", 3), ("l0", "Lzero", 1), ("dead", "Dead", 3)]:
        s = A[a][met]
        mac[f"p{key}{t}"] = f(s["mean"], nd)
        mac[f"p{key}{t}lo"] = f(s["ci"][0], nd); mac[f"p{key}{t}hi"] = f(s["ci"][1], nd)
        for suf, pth in (("", "mean"), ("lo", "ci[0]"), ("hi", "ci[1]")):
            src[f"p{key}{t}{suf}"] = f"results/phase4_pythia_summary.json:arms.{a}.{met}.{pth}"
    mac[f"pMaxcos{t}"] = f(A[a]["mean_max_abs_cos"]["mean"], 3)
    src[f"pMaxcos{t}"] = f"results/phase4_pythia_summary.json:arms.{a}.mean_max_abs_cos.mean"
    mac[f"pSd{t}"] = f(A[a]["absorption"]["sd"], 3)
    src[f"pSd{t}"] = f"results/phase4_pythia_summary.json:arms.{a}.absorption.sd"
for b in others:
    t = TAG[b]
    for met, key, nd in [("absorption", "dAbs", 3), ("full_absorption", "dFull", 3), ("fvu", "dFvu", 4), ("ce_recovered", "dCe", 3), ("dead", "dDead", 3)]:
        st = C[met][b]
        mac[f"p{key}{t}"] = sgn(st["diff"], nd)
        mac[f"p{key}{t}lo"] = sgn(st["ci"][0], nd); mac[f"p{key}{t}hi"] = sgn(st["ci"][1], nd)
        mac[f"p{key}{t}n"] = str(st["n_codi_lower"])
        mac[f"p{key}{t}holm"] = pfmt(st["holm_wilcoxon"])
        mac[f"p{key}{t}holmT"] = pfmt(st["holm_ttest"])
        for suf, pth in (("", "diff"), ("lo", "ci[0]"), ("hi", "ci[1]"), ("n", "n_codi_lower"), ("holm", "holm_wilcoxon"), ("holmT", "holm_ttest")):
            src[f"p{key}{t}{suf}"] = f"results/phase4_pythia_summary.json:comparisons.{met}.{b}.{pth}"
with open("paper/numbers_phase4.tex", "w") as fh:
    fh.write("% Generated by scripts/make_phase4.py from results/phase4_pythia_summary.json -- do not edit\n")
    for k, v in mac.items():
        fh.write("\\newcommand{\\" + k + "}{" + v + "}\n")
for k in mac:
    src.setdefault(k, "results/phase4_pythia.json / results/phase4_tune.json / phase4_pythia_summary.json:gate2 (cfg, meta, ce_ref, lambdas, grids)")
with open("paper/numbers_phase4.json", "w") as fh:
    json.dump({k: dict(value=v, src=src[k]) for k, v in mac.items()}, fh, indent=1)

rows = []
for a in ARMS:
    s = A[a]
    def cell(met, nd=3):
        return f"{s[met]['mean']:.{nd}f} " + "{\\scriptsize[" + f"{s[met]['ci'][0]:.{nd}f}, {s[met]['ci'][1]:.{nd}f}" + "]}"
    if a == "CoDI":
        dcell, n, ph = "--", "--", "--"
    else:
        st = C["absorption"][a]
        dcell = (f"{st['diff']:+.3f} " + "{\\scriptsize[" + f"{st['ci'][0]:+.3f}, {st['ci'][1]:+.3f}" + "]}").replace("-", "$-$")
        n = f"{st['n_codi_lower']}/5"; ph = pfmt(st["holm_wilcoxon"])
    lam = D["lambdas"][a]
    rows.append(f"{LAB[a]} & {lam:g} & {cell('absorption')} & {cell('fvu', 4)} & {cell('ce_recovered')} & "
                f"{s['l0']['mean']:.1f} & {s['dead']['mean']:.3f} & {dcell} & {n} & {ph} \\\\")

tab = r"""\begin{table}[t]
\centering
\caption{Pythia-160M-deduped, layer~8 residual stream, SAEBench first-letter absorption ($m=2048$, $k=32$, 5 test seeds; mean and 95\% bootstrap CI). $\Delta$: paired \codi{} minus arm with paired bootstrap 95\% CI; \emph{lower}: seeds on which \codi{} is lower; Holm $p$: two-sided Wilcoxon, Holm-adjusted within the four Gate-2 controls or within the three reference arms (with $n=5$ the smallest attainable unadjusted $p$ is 0.0625).}
\label{tab:phase4}
\setlength{\tabcolsep}{2.6pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrcccrrcrr}
\toprule
Arm & $\lambda$ & Absorption & FVU & CE rec. & $L_0$ & Dead & $\Delta$ abs.\ [95\% CI] & lower & Holm $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open("paper/tables/phase4.tex", "w").write(tab)
print("verdict", S["gate2"]["verdict"], "macros", len(mac))

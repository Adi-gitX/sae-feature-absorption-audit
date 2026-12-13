"""Generates paper/numbers.tex (LaTeX macros for every number quoted in the text), paper/tables/*.tex and
paper/claim_ledger.md (macro -> value -> JSON source path). Run after scripts/analyze_v2.py."""
import sys, json, os
sys.path.insert(0, ".")
import numpy as np
S = json.load(open("results/v2_summary.json"))
ROB = json.load(open("results/v2_robustness.json")) if os.path.exists("results/v2_robustness.json") else None
AUD = json.load(open("results/v2_audit.json")) if os.path.exists("results/v2_audit.json") else None
T = json.load(open("results/v2_tuning.json"))
os.makedirs("paper/tables", exist_ok=True)
macros, ledger = [], []
D = "$"


def fmt(v, d=3):
    return f"{v:.{d}f}"


def pfmt(p):
    if p < 1e-4:
        e = int(np.floor(np.log10(p))); m = p / 10 ** e
        return f"{m:.1f}\\times10^{{{e}}}"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.4f}"


def sgn(v, d=3):
    # Values that round to zero at d decimals are printed unsigned (avoids "-0.000"/"+0.000").
    if abs(v) < 0.5 * 10 ** (-d):
        return D + f"{0.0:.{d}f}" + D
    return D + f"{v:+.{d}f}" + D


def add(name, value, src, d=3, kind="num"):
    if kind == "p":
        s = pfmt(value)
    elif kind == "int":
        s = str(int(round(value)))
    elif kind == "pct":
        s = f"{100 * value:.0f}\\%"
    else:
        s = fmt(value, d)
    macros.append(f"\\newcommand{{\\{name}}}{{{s}}}")
    ledger.append((name, s, src))


def ci(name, c, src, d=3):
    add(name + "lo", c[0], src + ".ci[0]", d); add(name + "hi", c[1], src + ".ci[1]", d)


SHORT = {"BatchTopK": "BTK", "CoDI": "CoDI", "ExDI": "ExDI", "UniDI": "UniDI", "UniDI_matched": "UniM",
         "ExDI_matched": "ExM", "CoDI_shuffled": "Shuf", "CoDI_shuffled_gm": "ShufG", "CoDI_freq": "Freq",
         "CoDI_frozen": "Froz", "OrtSAE": "Ort", "C2R": "Ctr"}
F = "results/v2_summary.json"
add("nSeeds", S["n_seeds"], F + ":n_seeds", kind="int")
for m, sh in SHORT.items():
    for k, kk in [("absorption", "Abs"), ("fvu", "Fvu"), ("dead", "Dead"), ("child_contamination", "Cont"),
                  ("frac_partial", "Part"), ("abs_hungarian", "Hung"), ("abs_actcorr", "Corr"), ("pen_gradnorm", "Gn"),
                  ("indep_mmcs", "Ind")]:
        s = S["summary"][m][k]
        d = 4 if k in ("fvu", "pen_gradnorm") else 3
        add(f"{kk}{sh}", s["mean"], f"{F}:summary.{m}.{k}.mean", d)
    ci(f"Abs{sh}", S["summary"][m]["absorption"]["ci"], f"{F}:summary.{m}.absorption")
for g, sh in SHORT.items():
    if g == "CoDI":
        continue
    for k, kk in [("absorption", "dAbs"), ("fvu", "dFvu"), ("dead", "dDead")]:
        c = S["contrasts"][g][k]; d = 4 if k == "fvu" else 3
        add(f"{kk}{sh}", c["diff"], f"{F}:contrasts.{g}.{k}.diff", d)
        ci(f"{kk}{sh}", c["ci"], f"{F}:contrasts.{g}.{k}", d)
        add(f"{kk}{sh}p", c["p_wilcoxon"], f"{F}:contrasts.{g}.{k}.p_wilcoxon", kind="p")
for g, v in S["gate1"]["controls"].items():
    add(f"holm{SHORT[g]}", v["p_holm"], f"{F}:gate1.controls.{g}.p_holm", kind="p")
add("gateNpass", S["gate1"]["n_pass"], F + ":gate1.n_pass", kind="int")
add("relRedBTK", 1 - S["summary"]["CoDI"]["absorption"]["mean"] / S["summary"]["BatchTopK"]["absorption"]["mean"],
    F + ":1-summary.CoDI.absorption.mean/summary.BatchTopK.absorption.mean", kind="pct")
add("maxHolm", max(v["p_holm"] for v in S["gate1"]["controls"].values()), F + ":max(gate1.controls.*.p_holm)", kind="p")
for m, sh in SHORT.items():
    add(f"PartPct{sh}", S["summary"][m]["frac_partial"]["mean"], f"{F}:summary.{m}.frac_partial.mean", kind="pct")
    add(f"Coll{sh}", S["summary"][m]["parent_child_collision"]["mean"], f"{F}:summary.{m}.parent_child_collision.mean", d=1)
    add(f"AgrH{sh}", S["summary"][m]["agree_maxcos_hungarian"]["mean"], f"{F}:summary.{m}.agree_maxcos_hungarian.mean", kind="pct")
    add(f"AgrC{sh}", S["summary"][m]["agree_maxcos_actcorr"]["mean"], f"{F}:summary.{m}.agree_maxcos_actcorr.mean", kind="pct")
for mt, mm in [("abs_hungarian", "H"), ("abs_actcorr", "C")]:
    for g in ["BatchTopK", "UniDI_matched", "ExDI_matched", "CoDI_shuffled", "CoDI_shuffled_gm", "CoDI_freq", "OrtSAE", "C2R"]:
        c = S["matching"][mt][g]
        add(f"m{mm}d{SHORT[g]}", c["diff"], f"{F}:matching.{mt}.{g}.diff")
        ci(f"m{mm}d{SHORT[g]}", c["ci"], f"{F}:matching.{mt}.{g}")
for m in ["BatchTopK", "CoDI"]:
    t = S["traj"][m]
    add(f"trajMin{SHORT[m]}", min(t["absorption"]["mean"][1:]), f"{F}:min(traj.{m}.absorption.mean[1:])")
    i = int(np.argmin(t["absorption"]["mean"][1:])) + 1
    add(f"trajMinStep{SHORT[m]}", t["absorption"]["step"][i], f"{F}:traj.{m}.absorption.step[argmin]", kind="int")
    add(f"rpc{SHORT[m]}", t["r_pc"]["mean"][-1], f"{F}:traj.{m}.r_pc.mean[-1]", d=2)
    add(f"pccos{SHORT[m]}", t["parent_child_cos"]["mean"][-1], f"{F}:traj.{m}.parent_child_cos.mean[-1]", d=2)
add("trajInit", S["traj"]["BatchTopK"]["absorption"]["mean"][0], F + ":traj.BatchTopK.absorption.mean[0] (after step 0, before the penalty warm-up; identical across arms)")
I = S["interventions"]; add("swStep", I["switch_step"], F + ":interventions.switch_step", kind="int")
for name, sh in [("BTK->CoDI", "On"), ("CoDI->BTK", "Off"), ("CoDI->Shuffled", "Sh"), ("UniDI_matched->CoDI", "Um")]:
    d = I["schedules"][name]; base = f"{F}:interventions.schedules.{name}"
    add(f"iv{sh}Pre", d["abs_at_switch"]["mean"], base + ".abs_at_switch.mean")
    add(f"iv{sh}End", d["final"]["mean"], base + ".final.mean"); ci(f"iv{sh}End", d["final"]["ci"], base + ".final")
    add(f"iv{sh}Fvu", d["fvu"]["mean"], base + ".fvu.mean", d=4)
    for k, kk in [("vs_CoDI", "VC"), ("vs_BatchTopK", "VB"), ("change_after_switch", "Ch")]:
        add(f"iv{sh}{kk}", d[k]["diff"], f"{base}.{k}.diff", d=4 if kk == "VC" else 3)
        ci(f"iv{sh}{kk}", d[k]["ci"], f"{base}.{k}", d=4 if kk == "VC" else 3)
        add(f"iv{sh}{kk}p", d[k]["p_wilcoxon"], f"{base}.{k}.p_wilcoxon", kind="p")
sel = T["selected"]
for k, v in sel.items():
    add(f"lam{SHORT.get(k, k)}", v, f"results/v2_tuning.json:selected.{k}", d=2)
add("valFvu", T["val_btk_fvu"], "results/v2_tuning.json:val_btk_fvu", d=4)
if "ortsae_selected_before_extension" in T:
    add("lamOrtBefore", T["ortsae_selected_before_extension"], "results/v2_tuning.json:ortsae_selected_before_extension", d=2)
sw = S.get("sweep", {})
if sw:
    cf = S["summary"]["CoDI"]["fvu"]["mean"]
    for meth in ["UniDI", "ExDI", "OrtSAE", "C2R", "CoDI"]:
        tags = [t for t in sw if t.startswith(meth + "@")]
        ok = [t for t in tags if sw[t]["fvu"]["mean"] <= 1.10 * cf]
        best = min(ok, key=lambda t: sw[t]["absorption"]["mean"]) if ok else None
        if best:
            add(f"fr{SHORT[meth]}", sw[best]["absorption"]["mean"], f"{F}:sweep.{best}.absorption.mean (best with FVU<=1.10*CoDI FVU)")
            add(f"frFvu{SHORT[meth]}", sw[best]["fvu"]["mean"], f"{F}:sweep.{best}.fvu.mean", d=4)
            add(f"frLam{SHORT[meth]}", float(best.split("@")[1]), f"{F}:sweep key {best}", d=2)
    for meth in ["UniDI", "ExDI", "OrtSAE", "C2R", "CoDI"]:
        tags = [t for t in sw if t.startswith(meth + "@")]
        best = min(tags, key=lambda t: sw[t]["absorption"]["mean"])
        add(f"swBest{SHORT[meth]}", sw[best]["absorption"]["mean"], f"{F}:sweep.{best}.absorption.mean (min over lambda)")
        add(f"swBestFvu{SHORT[meth]}", sw[best]["fvu"]["mean"], f"{F}:sweep.{best}.fvu.mean", d=3)
        add(f"swBestLam{SHORT[meth]}", float(best.split("@")[1]), f"{F}:sweep key {best}", d=2)
    if "Matryoshka" in sw:
        add("deadMat", sw["Matryoshka"]["dead"]["mean"], F + ":sweep.Matryoshka.dead.mean")
        add("absMat", sw["Matryoshka"]["absorption"]["mean"], F + ":sweep.Matryoshka.absorption.mean")
        add("fvuMat", sw["Matryoshka"]["fvu"]["mean"], F + ":sweep.Matryoshka.fvu.mean", d=4)
        add("indMat", sw["Matryoshka"]["indep_mmcs"]["mean"], F + ":sweep.Matryoshka.indep_mmcs.mean")
if AUD:
    add("audCorr", float(np.mean([a["ema_vs_100k"]["corr"] for a in AUD])), "results/v2_audit.json:mean(ema_vs_100k.corr)")
    add("audMae", float(np.mean([a["ema_vs_100k"]["mae"] for a in AUD])), "results/v2_audit.json:mean(ema_vs_100k.mae)")
    add("audBCorr", float(np.mean([a["batch1024_vs_100k"]["corr"] for a in AUD])), "results/v2_audit.json:mean(batch1024_vs_100k.corr)")
    add("audBMae", float(np.mean([a["batch1024_vs_100k"]["mae"] for a in AUD])), "results/v2_audit.json:mean(batch1024_vs_100k.mae)")
add("trainSec", S["summary"]["BatchTopK"]["train_seconds"]["mean"], F + ":summary.BatchTopK.train_seconds.mean", d=0)

NAME = {"BatchTopK": "BatchTopK (no penalty)", "CoDI": "\\textbf{CoDI} (" + D + "w=r" + D + ")", "ExDI": "ExDI (" + D + "w=1-r" + D + ")",
        "UniDI": "UniDI (" + D + "w=1" + D + ")", "UniDI_matched": "UniDI, grad.-matched", "ExDI_matched": "ExDI, grad.-matched",
        "CoDI_shuffled": "Shuffled pairs", "CoDI_shuffled_gm": "Shuffled pairs, grad.-matched",
        "CoDI_freq": "Frequency-only, grad.-matched", "CoDI_frozen": "CoDI, " + D + "r" + D + " frozen at step 200",
        "OrtSAE": "OrtSAE~\\citep{korznikov2025ortsae}", "C2R": "C" + D + "^2" + D + "R~\\citep{jin2026c2r}"}
GROUPS = [("Reference", ["BatchTopK", "CoDI"]),
          ("Decomposition (same " + D + "\\lambda" + D + ")", ["UniDI", "ExDI"]),
          ("Causal controls", ["UniDI_matched", "ExDI_matched", "CoDI_shuffled", "CoDI_shuffled_gm", "CoDI_freq", "CoDI_frozen"]),
          ("Published penalties (validation-tuned)", ["OrtSAE", "C2R"])]
rows = []
for gname, ms in GROUPS:
    rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{gname}}}}}\\\\")
    for m in ms:
        s = S["summary"][m]
        if m == "CoDI":
            dcol = "---"
        else:
            c = S["contrasts"][m]["absorption"]
            dcol = sgn(c["diff"]) + " [" + sgn(c["ci"][0]) + ", " + sgn(c["ci"][1]) + "]"
        a = s["absorption"]
        rows.append(f"{NAME[m]} & {a['mean']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] & {dcol} & {s['fvu']['mean']:.4f} & "
                    f"{s['dead']['mean']:.3f} & {100 * s['frac_partial']['mean']:.0f} & {s['pen_gradnorm']['mean']:.3f}\\\\")
tab = r"""\begin{table}[t]
\centering
\caption{Gate~1, 30 test seeds per arm. Absorption with 95\% bootstrap CI; $\Delta$: CoDI minus arm (paired 95\% bootstrap CI; negative favours CoDI). Partial: \% of parents with absorption in $(0.05,0.95)$. $\|\nabla\Omega\|$: mean decoder-gradient norm of the scaled penalty after warm-up. All penalised arms use CoDI's $\lambda$ except OrtSAE and C$^2$R (validation-tuned).}
\label{tab:gate1}
\small
\setlength{\tabcolsep}{3.5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Arm & Absorption [95\% CI] & $\Delta$ vs.\ CoDI [95\% CI] & FVU & Dead & Partial (\%) & $\|\nabla\Omega\|$\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open("paper/tables/gate1.tex", "w").write(tab)

rows = []
for m in ["BatchTopK", "CoDI", "UniDI_matched", "CoDI_shuffled_gm", "CoDI_freq", "ExDI_matched", "OrtSAE", "C2R"]:
    s = S["summary"][m]
    rows.append(f"{NAME[m]} & {s['abs_maxcos']['mean']:.3f} & {s['abs_hungarian']['mean']:.3f} & {s['abs_actcorr']['mean']:.3f} & "
                f"{s['parent_child_collision']['mean']:.1f} & {100 * s['agree_maxcos_hungarian']['mean']:.0f} & {100 * s['agree_maxcos_actcorr']['mean']:.0f}\\\\")
tab = r"""\begin{table}[t]
\centering
\caption{Feature-matching audit (30 seeds). Absorption when ground-truth features are matched to latents by maximal decoder cosine (default), a one-to-one Hungarian assignment on decoder cosine, or maximal activation correlation. P--C coll.: families (of 12) in which max-cosine matching assigns a parent and one of its children to the same latent. Agreement: \% of the 48 family features whose max-cosine match equals the Hungarian / correlation match.}
\label{tab:matching}
\small
\setlength{\tabcolsep}{4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
& \multicolumn{3}{c}{Absorption under matching} & & \multicolumn{2}{c}{Agreement (\%)}\\
\cmidrule(lr){2-4}\cmidrule(lr){6-7}
Arm & max-cos & Hungarian & act.-corr. & P--C coll. & Hung. & corr.\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open("paper/tables/matching.tex", "w").write(tab)

if ROB:
    from experiments.common import paired_stats
    rr = ROB["runs"]
    rows = []
    for c in ROB["conditions"]:
        bs = lambda a: {r["seed"]: r for r in rr if r["method"] == f"{c}|{a}"}
        co = bs("CoDI")
        mean = lambda a, k: np.mean([r[k] for r in bs(a).values()])
        label = c.replace("rho", D + "\\rho" + D).replace("p(child|parent)", D + "P(c\\mid p)" + D).replace("m=", D + "m" + D + "=")
        cells = [label, f"{mean('BatchTopK', 'absorption'):.3f}", f"{mean('CoDI', 'absorption'):.3f}"]
        for a in ["CoDI_shuffled_gm", "UniDI_matched"]:
            ps = paired_stats(co, bs(a), "absorption")
            cells.append(f"{mean(a, 'absorption'):.3f}")
            cells.append(sgn(ps["diff"]) + " [" + sgn(ps["ci"][0]) + ", " + sgn(ps["ci"][1]) + "]")
            ledger.append((f"(Table 3) {c} CoDI-{a}", f"{ps['diff']:+.4f} CI [{ps['ci'][0]:+.4f}, {ps['ci'][1]:+.4f}] p={ps['p_wilcoxon']:.2e}", f"results/v2_robustness.json: tag '{c}|CoDI' vs '{c}|{a}'"))
        cells.append(f"{mean('BatchTopK', 'fvu'):.3f} / {mean('CoDI', 'fvu'):.3f} / {mean('UniDI_matched', 'fvu'):.3f}")
        rows.append(" & ".join(cells) + "\\\\")
    tab = r"""\begin{table}[t]
\centering
\caption{Robustness of the Gate-1 contrasts (10 seeds per cell; controls gradient-norm matched to CoDI). Absorption means; $\Delta$: CoDI minus control with 95\% paired bootstrap CI.}
\label{tab:robust}
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Condition & BatchTopK & CoDI & Shuffled & $\Delta$ & UniDI & $\Delta$ & FVU (BTK / CoDI / UniDI)\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    open("paper/tables/robust.tex", "w").write(tab)

rows = []
means = T["means"]
for meth in ["CoDI", "UniDI", "ExDI", "OrtSAE", "C2R"]:
    ks = sorted([k for k in means if k.startswith(meth + "@")], key=lambda k: float(k.split("@")[1]))
    cells = "; ".join(f"{float(k.split('@')[1]):g}: {means[k]['absorption']:.3f}/{means[k]['fvu']:.3f}" + (D + "^\\star" + D if float(k.split('@')[1]) == sel[meth] else "") for k in ks)
    rows.append(meth.replace("C2R", "C" + D + "^2" + D + "R") + " & " + cells + "\\\\[2pt]")
tab = r"""\begin{table}[t]
\centering
\caption{Validation-seed (100--104) selection. Entries are $\lambda$: absorption / FVU (means over 5 seeds); $^\star$: selected (lowest absorption subject to FVU $\le 1.25\times$ the BatchTopK validation FVU, i.e.\ $\le """ + f"{1.25 * T['val_btk_fvu']:.4f}" + r"""$).}
\label{tab:tuning}
\small
\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{0.84\linewidth}@{}}
\toprule
Method & $\lambda$: absorption / FVU\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open("paper/tables/tuning.tex", "w").write(tab)

# Phase-4 (Pythia-160M) macros, generated by scripts/make_phase4.py from results/phase4_pythia_summary.json
if os.path.exists("paper/numbers_phase4.json"):
    for _k, _e in json.load(open("paper/numbers_phase4.json")).items():
        macros.append(f"\\newcommand{{\\{_k}}}{{{_e['value']}}}")
        ledger.append((_k, _e["value"], _e["src"]))
open("paper/numbers.tex", "w").write("% auto-generated by scripts/make_numbers.py -- do not edit\n" + "\n".join(macros) + "\n")
with open("paper/claim_ledger.md", "w") as f:
    f.write("# Claim ledger\n\nEvery number in paper/main.tex is either a LaTeX macro defined in paper/numbers.tex or a cell of a generated table in paper/tables/. "
            "Both are written by scripts/make_numbers.py from the raw result files; no number is typed by hand.\n\n"
            "Raw data: results/v2_gate1.json (12 arms x 30 seeds), results/v2_interventions.json (4 schedules x 30 seeds), results/v2_sweep.json (10 seeds per lambda), "
            "results/v2_robustness.json (4 conditions x 4 arms x 10 seeds), results/v2_tuning.json (validation seeds 100-104), results/v2_audit.json. "
            "Aggregation and statistics: scripts/analyze_v2.py -> results/v2_summary.json (paired bootstrap 10,000 resamples; Wilcoxon signed-rank; Holm over the 5 Gate-1 controls).\n\n"
            "Phase 4 (Pythia-160M-deduped, layer 8; macros prefixed p): raw runs results/phase4_pythia.json (7 arms x seeds 0-4) + results/phase4_tune.json:btk_test (BatchTopK seeds 0-4), validation selection results/phase4_tune.json (seed 100); statistics scripts/analyze_phase4.py -> results/phase4_pythia_summary.json; macros, Table phase4 (paper/tables/phase4.tex) and Fig. fig_phase4_pythia by scripts/make_phase4.py.\n\n"
            "Tables: Table 1 = paper/tables/gate1.tex (summary.* and contrasts.*.absorption); Table 2 = paper/tables/matching.tex (summary.*.abs_*); "
            "Table 3 = paper/tables/robust.tex (v2_robustness.json); Table 4 = paper/tables/phase4.tex (phase4_pythia_summary.json); Table 5 = paper/tables/tuning.tex (v2_tuning.json:means); Fig. 4 = paper/figures/fig_phase4_pythia.pdf. Figures: scripts/make_figures.py from v2_summary.json.\n\n"
            "| Macro | Value | Source (file:JSON path) |\n|---|---|---|\n")
    for n, v, s in ledger:
        f.write(f"| {n} | {v} | {s} |\n")
print(len(macros), "macros")

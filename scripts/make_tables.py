"""Generate LaTeX tables from results/metrics.json."""
import json, os

M = json.load(open("results/metrics.json"))
OUT = "paper/tables"; os.makedirs(OUT, exist_ok=True)
NAME = {"ReLU-L1": "ReLU + $L_1$", "TopK": "TopK", "BatchTopK": "BatchTopK", "Matryoshka": "Matryoshka (BatchTopK)",
        "OrthoUniform": "Uniform orthogonality", "C2R": "C$^2$R (our re-impl.)", "CoDI": "\\textbf{CoDI (ours)}", "ExDI": "ExDI (exclusivity-weighted)",
        "CoDI-TopK": "CoDI on per-sample TopK", "Matryoshka+CoDI": "Matryoshka + CoDI"}


def f(r, m, d=3, best=None):
    s = f"{r[m]['mean']:.{d}f} $\\pm$ {r[m]['sd']:.{d}f}"
    return f"\\textbf{{{s}}}" if best else s


def best_of(rows, m, lower=True):
    vals = {n: M["main"][n][m]["mean"] for n in rows}
    return (min if lower else max)(vals, key=vals.get)


COLS = [("fvu", "FVU $\\downarrow$", True), ("l0", "$L_0$", None), ("absorption", "Absorp. $\\downarrow$", True),
        ("child_contamination", "Contam. $\\downarrow$", True), ("mmcs", "MMCS $\\uparrow$", False),
        ("indep_mmcs", "Indep. MMCS $\\uparrow$", False), ("dead", "Dead $\\downarrow$", True)]


def table(rows, path, caption, label):
    bests = {m: best_of([r for r in rows if r != "ReLU-L1"], m, lo) for m, _, lo in COLS if lo is not None}
    L = ["\\begin{table}[t]", "\\centering", "\\caption{" + caption + "}", "\\label{" + label + "}",
         "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l" + "c" * len(COLS) + "}", "\\toprule",
         "Method & " + " & ".join(c[1] for c in COLS) + " \\\\", "\\midrule"]
    for n in rows:
        r = M["main"][n]
        cells = [f(r, m, 2 if m == "l0" else 3, best=(bests.get(m) == n)) for m, _, _ in COLS]
        L.append(NAME[n] + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    open(path, "w").write("\n".join(L) + "\n")


sel = M["selected_hparams"]
table(["ReLU-L1", "TopK", "BatchTopK", "Matryoshka", "OrthoUniform", "C2R", "CoDI"], f"{OUT}/main.tex",
      "Main results on test seeds 0--4 (mean $\\pm$ SD, 5 seeds, $m=128$ latents, $k=5$). "
      f"Selected on validation seeds: uniform orthogonality $\\lambda={sel['OrthoUniform']:g}$, CoDI $\\lambda={sel['CoDI']:g}$, "
      f"ReLU $L_1={sel['ReLU-L1']:g}$. Bold = best among $L_0$-matched (TopK-family) SAEs. "
      "Contam.\\ = mean $|\\cos|$ between a child's matched decoder and its parent's true direction.",
      "tab:main")
table(["BatchTopK", "CoDI", "ExDI", "CoDI-TopK", "Matryoshka", "Matryoshka+CoDI"], f"{OUT}/ablation.tex",
      f"Ablations (5 seeds). ExDI reverses CoDI's weighting ($w_{{ij}}=1-r_{{ij}}$; $\\lambda={sel['ExDI']:g}$); "
      f"Matryoshka + CoDI uses $\\lambda={sel['Matryoshka+CoDI']:g}$.", "tab:ablation")

# Pareto table
L = ["\\begin{table}[t]", "\\centering", "\\caption{Full $\\lambda$ sweep on test seeds (mean $\\pm$ SD, 5 seeds). "
     "$\\lambda$ grids differ for C$^2$R because its penalty scales with activation norms.}", "\\label{tab:pareto}",
     "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{llccccc}", "\\toprule",
     "Penalty & $\\lambda$ & FVU $\\downarrow$ & Absorp. $\\downarrow$ & MMCS $\\uparrow$ & Dead $\\downarrow$ & Pair $|\\Delta\\rho|$ $\\downarrow$ \\\\", "\\midrule"]
for meth, nm in [("OrthoUniform", "Uniform"), ("C2R", "C$^2$R"), ("CoDI", "CoDI (ours)"), ("ExDI", "ExDI")]:
    P = M["pareto"][meth]
    for l in sorted(P, key=float):
        r = P[l]
        L.append(f"{nm} & {float(l):g} & " + " & ".join(f(r, m) for m in ["fvu", "absorption", "mmcs", "dead", "pair_rho_err"]) + " \\\\")
    L.append("\\midrule" if meth != "ExDI" else "")
L = [x for x in L if x != ""]
L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
open(f"{OUT}/pareto.tex", "w").write("\n".join(L) + "\n")

# Robustness
conds = list(M["robust"])
L = ["\\begin{table}[t]", "\\centering", "\\caption{Robustness across data/width conditions (mean $\\pm$ SD, 3 seeds). "
     "Each cell: FVU / absorption.}", "\\label{tab:robust}", "\\resizebox{\\linewidth}{!}{%",
     "\\begin{tabular}{l" + "c" * len(conds) + "}", "\\toprule", "Method & " + " & ".join(c.replace("rho", "$\\rho$") for c in conds) + " \\\\", "\\midrule"]
for n in ["BatchTopK", "Matryoshka", "OrthoUniform", "C2R", "CoDI"]:
    cells = [f"{M['robust'][c][n]['fvu']['mean']:.3f} / {M['robust'][c][n]['absorption']['mean']:.3f}" for c in conds]
    L.append(NAME[n] + " & " + " & ".join(cells) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
open(f"{OUT}/robust.tex", "w").write("\n".join(L) + "\n")

# Stats
def pfmt(p):
    return "$<10^{-4}$" if p < 1e-4 else f"{p:.4f}"
L = ["\\begin{table}[t]", "\\centering", "\\caption{Paired $t$-tests (CoDI minus baseline, 5 paired seeds, two-sided). "
     "Negative $\\Delta$ is better for FVU and absorption, positive for MMCS.}", "\\label{tab:stats}",
     "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{lcccccc}", "\\toprule",
     "Baseline & $\\Delta$FVU & $p$ & $\\Delta$Absorp. & $p$ & $\\Delta$MMCS & $p$ \\\\", "\\midrule"]
for n in ["TopK", "BatchTopK", "Matryoshka", "OrthoUniform", "C2R", "ExDI"]:
    T = M["tests"][n]
    L.append(NAME[n] + " & " + " & ".join(f"{T[m]['diff_mean']:+.3f} & {pfmt(T[m]['p'])}" for m in ["fvu", "absorption", "mmcs"]) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
open(f"{OUT}/stats.tex", "w").write("\n".join(L) + "\n")
print("tables written")

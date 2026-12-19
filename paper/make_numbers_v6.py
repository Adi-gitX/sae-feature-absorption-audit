"""Builds numbers_v3.tex, tables/v6_omp.tex and tables/v6_gj.tex from results/v6_*.json and results/v4_pursuit_65k.json.
Writes them to paper_v5/ and paper/source/; with --check, writes to a temporary directory and compares byte for byte
with the copies in paper_v5/ and paper/source/."""
import json, os, statistics, sys, tempfile, filecmp
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); H = os.path.join(ROOT, "results")
GENS = [os.path.join(ROOT, "paper_v5"), os.path.join(ROOT, "paper", "source")]; GEN = GENS[0]; CHECK = "--check" in sys.argv
DRAFTS = [tempfile.mkdtemp()] if CHECK else GENS
ld = lambda p: json.load(open(p))
pct = lambda x, d=1: f"{100 * x:.{d}f}\\%"
def sgn(x, d=1):
    s = f"{x:+.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s
ARCH = {"BatchTopK": "BatchTopK", "JumpRelu": "JumpReLU", "MatryoshkaBatchTopK": "Matryoshka", "Standard": "ReLU", "TopK": "TopK", "GatedSAE": "Gated"}
def name(model, key):
    w, a = key.split("/"); return f"{model.capitalize()} {ARCH.get(a, a)}", {"4096": "4k", "16384": "16k", "65536": "65k"}[w]
M = {}
# (a) probe recall baselines
A = ld(os.path.join(H, "v6_nonabsorbed_recall.json"))
for tag, m in (("Py", "pythia"), ("Gm", "gemma")):
    s = A[m]["mean_over_saes"]; per = A[m]["per_sae"]
    M[f"Rv{tag}FireRecall"] = pct(s["fire"]["mean"])
    M[f"Rv{tag}FireRecallCI"] = f"[{100 * s['fire']['lo']:.1f}, {100 * s['fire']['hi']:.1f}]"
    M[f"Rv{tag}NonfullRecall"] = pct(s["nonfull"]["mean"])
    M[f"Rv{tag}Nle"] = str(sum(1 for v in per.values() if v["full"]["rate"] <= v["fire"]["rate"]))
    M[f"Rv{tag}NSae"] = str(len(per))
# stored pursuit R_main on the four 65k BatchTopK/JumpReLU SAEs
P65 = ld(os.path.join(ROOT, "results/v4_pursuit_65k.json"))["rows"]
sel = lambda mode: [r["restore"] for r in P65 if r["mode"] == mode and r["ckpt"].split("/")[1] in ("BatchTopK", "JumpRelu")]
for mode, tag in (("semi_fista", "Semi"), ("mp_zero", "Mp")):
    v = sel(mode); assert len(v) == 4
    M[f"Rv{tag}SixMin"], M[f"Rv{tag}SixMax"] = pct(min(v)), pct(max(v))
# (b) OMP
rows = []; PS65 = ld(os.path.join(ROOT, "results/v4_pursuit_65k.json"))["checkpoints"]
for m in ("pythia", "gemma"):
    p = os.path.join(H, f"v6_omp_{m}.json")
    if os.path.exists(p):
        # only the SAEs of the stored pursuit comparison (Table tab:pursuitfull / tab:pursuit65)
        for k, r in ld(p).items():
            if r["stored_baseline"]["full"] is not None or f"{m}/{k}" in PS65: rows.append((m, k, r))
dfve = [100 * (r["omp"]["fve"] - r["baseline"]["fve"]) for _, _, r in rows]
rest = [r["omp"]["R_main"] for _, _, r in rows]
fac = [r["omp"]["full"] / r["baseline"]["full"] for _, _, r in rows if r["baseline"]["full"] > 0]
M["OmpN"] = str(len(rows))
M["OmpNfveGe"] = str(sum(1 for _, _, r in rows if r["omp"]["fve"] >= r["baseline"]["fve"]))
M["OmpDfveMin"], M["OmpDfveMax"] = sgn(min(dfve)), sgn(max(dfve))
M["OmpRestMin"], M["OmpRestMax"], M["OmpRestMed"] = pct(min(rest)), pct(max(rest)), pct(statistics.median(rest))
M["OmpFullMin"], M["OmpFullMax"] = f"{min(fac):.1f}", f"{max(fac):.1f}"
M["OmpNup"] = str(sum(1 for _, _, r in rows if r["omp"]["full"] > r["baseline"]["full"]))
T = [r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
     r"SAE & $m$ & $L_0$ & FVE (enc.) & FVE (OMP) & $\Delta$FVE & full abs.\ (enc.) & full abs.\ (OMP) & $R_{\text{main}}$\,\% \\", r"\midrule"]
for m, k, r in rows:
    n, w = name(m, k); b, o = r["baseline"], r["omp"]
    T.append(f"{n} & {w} & {b['l0']:.1f} & {b['fve']:.3f} & {o['fve']:.3f} & {sgn(100 * (o['fve'] - b['fve']))} & {b['full']:.3f} & {o['full']:.3f} & {100 * o['R_main']:.1f} \\\\")
T += [r"\bottomrule", r"\end{tabular}"]
# (c) g_j
G = []
for m in ("pythia", "gemma"):
    for k, r in ld(os.path.join(H, f"v6_gj_{m}.json")).items(): G.append((m, k, r))
M["GjPosMin"], M["GjPosMax"] = pct(min(r["share_events_anypos"] for *_, r in G)), pct(max(r["share_events_anypos"] for *_, r in G))
M["GjNoPosRest"] = str(sum(r["betas"][b]["restored_with_no_positive_g"] for *_, r in G for b in ("0.5", "1.0")))
for b, tag in (("0.5", "Half"), ("1.0", "One")):
    au = [r["betas"][b]["auroc_gmax"] for *_, r in G]
    M[f"GjAuc{tag}Min"], M[f"GjAuc{tag}Max"] = f"{min(au):.2f}", f"{max(au):.2f}"
M["GjN"] = str(len(G))
U = [r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
     r" & & & & \multicolumn{3}{c}{$\beta=0.5$} & \multicolumn{3}{c}{$\beta=1$} \\ \cmidrule(lr){5-7}\cmidrule(lr){8-10}",
     r"SAE & $m$ & events & $g{>}0$ & restored & AUROC & med.\ $g_{\max}$ r/p & restored & AUROC & med.\ $g_{\max}$ r/p \\", r"\midrule"]
for m, k, r in G:
    n, w = name(m, k); c = [f"{n} & {w} & {r['n_events']} & {100 * r['share_events_anypos']:.1f}"]
    for b in ("0.5", "1.0"):
        x = r["betas"][b]
        c.append(f"{100 * x['restored_share']:.1f} & {x['auroc_gmax']:.2f} & {x['g_median_restored']:.2f}/{x['g_median_persist']:.2f}")
    U.append(" & ".join(c) + r" \\")
U += [r"\bottomrule", r"\end{tabular}"]
nums = "% Number macros of the review-round analyses (v6)\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items())
for d in DRAFTS:
    os.makedirs(os.path.join(d, "tables"), exist_ok=True)
    open(os.path.join(d, "numbers_v3.tex"), "w").write(nums)
    open(os.path.join(d, "tables/v6_omp.tex"), "w").write("\n".join(T) + "\n")
    open(os.path.join(d, "tables/v6_gj.tex"), "w").write("\n".join(U) + "\n")
if CHECK:
    bad = [os.path.relpath(os.path.join(g, f), ROOT) for g in GENS for f in ("numbers_v3.tex", "tables/v6_omp.tex", "tables/v6_gj.tex") if not filecmp.cmp(os.path.join(DRAFTS[0], f), os.path.join(g, f), shallow=False)]
    print("v6 macros and tables:", "identical" if not bad else "DIFFER: " + ", ".join(bad)); sys.exit(1 if bad else 0)
print(nums)

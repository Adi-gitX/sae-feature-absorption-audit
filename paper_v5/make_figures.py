"""Publication figures. Reads ONLY verified_numbers.json."""
import json, os, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
warnings.simplefilter("error", UserWarning)          # any layout/clipping warning aborts
HERE = os.path.dirname(os.path.abspath(__file__))
V = json.load(open(os.path.join(HERE, "verified_numbers.json")))
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2",
          verm="#D55E00", purple="#CC79A7", grey="#999999")
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "axes.linewidth": 0.7})
ARCH_C = {"Standard": OI["black"], "GatedSAE": OI["purple"], "TopK": OI["blue"], "BatchTopK": OI["sky"], "JumpRelu": OI["verm"],
          "MatryoshkaBatchTopK": OI["green"]}
ARCH_L = {"Standard": "ReLU (Standard)", "GatedSAE": "Gated", "TopK": "TopK", "BatchTopK": "BatchTopK", "JumpRelu": "JumpReLU",
          "MatryoshkaBatchTopK": "Matryoshka"}
CH_C = {1: OI["verm"], 2: OI["blue"], 3: OI["grey"]}
CH_L = {1: "C1 absorber crowding", 2: "C2 encoder/threshold recall", 3: "C3 residual"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300)
    w, h = fig.get_size_inches(); print(name, "size_in", round(w, 2), round(h, 2))
    plt.close(fig)


def err(stat):
    m = stat["mean"]; lo, hi = stat["ci"]
    return m, m - lo, hi - m


# ---------------------------------------------------------------- Fig 1: Exp A
A = V["expA"]
fig, ax = plt.subplots(1, 2, figsize=(6.75, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]), constrained_layout=True)
vars_ = [("sham", "sham (no edit)", OI["grey"]), ("wrongparent", "wrong-parent", OI["orange"]), ("randmatched", "random (cos-matched)", OI["yellow"]),
         ("latent", "matched parent latent", OI["blue"]), ("gt", "ground-truth parent", OI["green"])]
stages = [("immediate", "immediate"), ("adapted_enc", "encoder re-adapted"), ("adapted_joint", "joint re-adapted")]
bw = 0.16
for i, (v, lab, c) in enumerate(vars_):
    xs, ms, lo, hi = [], [], [], []
    for j, (st, _) in enumerate(stages):
        m, l, h = err(A["surgery1"][v][st]["absorption@hungarian"])
        xs.append(j + (i - 2) * bw); ms.append(m); lo.append(l); hi.append(h)
    ax[0].bar(xs, ms, bw, color=c, edgecolor="black", linewidth=0.4, label=lab, yerr=[lo, hi], capsize=1.5, error_kw=dict(lw=0.6))
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([s[1] for s in stages])
ax[0].set_ylabel("absorption (Hungarian matching)")
n = A["n_seeds"]
ax[0].set_title(f"(a) Surgery 1: project direction out of child decoders\n(BatchTopK, N={n} seeds)", loc="left")
ax[0].legend(ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02), handlelength=1.2, columnspacing=0.8)
ax[0].set_ylim(0, 0.56)
alphas = ["0.0", "0.1", "0.2", "0.3", "0.5", "0.7"]
for v, lab, c, mk in [("latent", "matched parent latent", OI["blue"], "o"), ("wrongparent", "wrong-parent latent", OI["orange"], "s"),
                      ("random", "random direction", OI["grey"], "^")]:
    m = np.array([A["surgery2"][v][a]["adapted_enc"]["absorption@hungarian"]["mean"] for a in alphas])
    lo = np.array([A["surgery2"][v][a]["adapted_enc"]["absorption@hungarian"]["ci"][0] for a in alphas])
    hi = np.array([A["surgery2"][v][a]["adapted_enc"]["absorption@hungarian"]["ci"][1] for a in alphas])
    x = [float(a) for a in alphas]
    ax[1].plot(x, m, marker=mk, ms=3, color=c, lw=1.2, label=lab); ax[1].fill_between(x, lo, hi, color=c, alpha=0.2, lw=0)
fold = A["surgery2"]["latent"]["fold_0_to_0.7_adapted_enc_hungarian"]
ax[1].annotate(f"{fold:.1f}x", xy=(0.7, A["surgery2"]["latent"]["0.7"]["adapted_enc"]["absorption@hungarian"]["mean"]), xytext=(0.47, 0.30),
               fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))
ax[1].set_xlabel(r"injection strength $\alpha$  ($w_c \leftarrow$ unit$(w_c + \alpha u)$)")
ax[1].set_ylabel("absorption (Hungarian matching)")
ax[1].set_title(f"(b) Surgery 2: inject direction\n(CoDI, N={n}, encoder re-adapted)", loc="left")
ax[1].legend(frameon=False, loc="upper left"); ax[1].set_ylim(0, 0.4)
save(fig, "fig1_expA_specificity")

# ---------------------------------------------------------------- Fig 2: P1 heatmaps
P1 = V["p1"]["conditions"]
cmap = LinearSegmentedColormap.from_list("oi", ["#FFFFFF", OI["blue"]])
fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.15), constrained_layout=True)
for a, kind, ttl in [(ax[0], "threshold", "(a) threshold firing (BatchTopK-style)"), (ax[1], "topk", "(b) TopK firing (k=10)")]:
    conds = ["C1", "C2", "C3"]
    M = np.array([[P1[f"{kind}/{c}"]["diag_share"][f"C{j}"]["pooled"] for j in (1, 2, 3)] for c in conds])
    im = a.imshow(M, cmap=cmap, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            a.text(j, i, f"{100 * M[i, j]:.1f}%", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 0.6 else "black")
    a.set_xticks(range(3)); a.set_xticklabels(["C1", "C2", "C3"]); a.set_xlabel("diagnosed channel")
    a.set_yticks(range(3)); a.set_yticklabels([f"planted {c}\n(n={P1[f'{kind}/{c}']['n_full_total']:,})" for c in conds])
    a.set_title(ttl, loc="left")
fig.colorbar(im, ax=ax, shrink=0.85, label="share of full-absorption prompts")
save(fig, "fig2_p1_validation")

# ---------------------------------------------------------------- Fig 3: P2 scale x architecture
P2 = V["p2_pythia"]; G2 = V.get("p2_gemma")
order = ["Standard", "GatedSAE", "TopK", "BatchTopK", "JumpRelu", "MatryoshkaBatchTopK"]
fig = plt.figure(figsize=(6.75, 4.6), constrained_layout=True)
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1.05])
a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[0, 1]); a2 = fig.add_subplot(gs[1, :])
for a, blk, ttl in [(a0, P2, "(a) Pythia-160M L8: 18 official SAEBench SAEs"), (a1, G2, "(b) Gemma-2-2B L12: 8 official SAEBench SAEs")]:
    if blk is None:
        a.axis("off"); continue
    for ar in order:
        rr = sorted([r for r in blk["rows"].values() if r["arch"] == ar], key=lambda r: r["width"])
        if not rr:
            continue
        x = [r["width"] for r in rr]; y = [100 * r["full_absorption"] for r in rr]
        lo = [100 * (r["full_absorption"] - r["full_absorption_ci_letters"][0]) for r in rr]; hi = [100 * (r["full_absorption_ci_letters"][1] - r["full_absorption"]) for r in rr]
        a.errorbar(x, y, yerr=[lo, hi], color=ARCH_C[ar], marker="o", ms=3, lw=1.3 if ar != "MatryoshkaBatchTopK" else 2.0, capsize=1.5, elinewidth=0.6, label=ARCH_L[ar])
    _w = sorted({r["width"] for r in blk["rows"].values()}); a.set_xscale("log", base=2); a.set_xticks(_w); a.set_xticklabels([{4096: "4k", 16384: "16k", 65536: "65k"}[w] for w in _w])
    a.set_xlim(_w[0] / 1.25, _w[-1] * 1.25); a.minorticks_off()
    a.set_xlabel("dictionary width"); a.set_ylabel("SAEBench full-absorption rate (%)"); a.set_ylim(0, 85)
    a.set_title(ttl, loc="left")
a0.legend(frameon=False, ncol=2, loc="upper left", handlelength=1.4, columnspacing=0.8)
# (c) stacked decomposition, Pythia then Gemma
labels, xs, x = [], [], 0
bars = []
for tag, blk in [("P", P2), ("G", G2)]:
    if blk is None:
        continue
    for ar in order:
        rr = sorted([r for r in blk["rows"].values() if r["arch"] == ar], key=lambda r: r["width"])
        for r in rr:
            bars.append((x, r)); labels.append({4096: "4k", 16384: "16k", 65536: "65k"}[r["width"]]); xs.append(x); x += 1
        if rr:
            x += 1.0
    x += 1.2
bot = np.zeros(len(bars))
for c in (1, 2, 3):
    h = 100 * np.array([r[f"abs_rate_C{c}"] for _, r in bars])
    a2.bar(xs, h, 0.8, bottom=bot, color=CH_C[c], edgecolor="black", linewidth=0.3, label=CH_L[c]); bot += h
ce = 100 * np.array([r["chance_explained_capped"] * r["full_absorption"] for _, r in bars])
a2.scatter(xs, ce, marker="D", s=9, color=OI["yellow"], edgecolor="black", linewidth=0.4, zorder=5, label="permuted-cosine null (chance-expected events)")
a2.set_xticks(xs); a2.set_xticklabels(labels, fontsize=6.0)
a2.set_ylabel("full-absorption rate by channel (%)"); a2.set_ylim(0, 100)
# architecture group labels
grp = {}
for (xx, r), tagblk in zip(bars, [("P" if i < (P2["n_checkpoints"]) else "G") for i in range(len(bars))]):
    grp.setdefault((tagblk, r["arch"]), []).append(xx)
for (tagblk, ar), xx in grp.items():
    a2.text(np.mean(xx), -0.16, ARCH_L[ar].replace(" (Standard)", "").replace("Matryoshka", "Matryo."), ha="center", va="top", fontsize=6.0, transform=a2.get_xaxis_transform(), color=ARCH_C[ar])
pp = [xx for (t, _), v in grp.items() if t == "P" for xx in v]; gg = [xx for (t, _), v in grp.items() if t == "G" for xx in v]
a2.text(np.mean(pp), 0.97, "Pythia-160M (L8)", ha="center", va="top", fontsize=7.5, transform=a2.get_xaxis_transform(), weight="bold")
if gg:
    a2.text(np.mean(gg), 0.97, "Gemma-2-2B (L12)", ha="center", va="top", fontsize=7.5, transform=a2.get_xaxis_transform(), weight="bold")
a2.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 0.92))
a2.set_title("(c) Intervention-based three-channel decomposition of every full-absorption event", loc="left")
save(fig, "fig3_p2_scale_architecture")

# ---------------------------------------------------------------- Fig 4: CoDI paradox + split stratification
AU = V["pythia_codi_autopsy"]
fig, ax = plt.subplots(1, 3, figsize=(6.75, 2.5), gridspec_kw=dict(width_ratios=[0.75, 1.75, 1.05]), constrained_layout=True)
meths = [("BatchTopK", OI["sky"]), ("CoDI", OI["orange"])]
rng = np.random.default_rng(0)
def seed_ci(vals, B=5000):
    v = np.array(vals); bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return v.mean(), v.mean() - np.percentile(bs, 2.5), np.percentile(bs, 97.5) - v.mean()
# (a) decoder cosine
for i, (m, c) in enumerate(meths):
    vals = [s["abs_cos_wmain_wabs_full"] for s in AU[m]["per_seed"].values()]
    mu, l, h = seed_ci(vals)
    ax[0].bar(i, mu, 0.6, color=c, edgecolor="black", linewidth=0.4, yerr=[[l], [h]], capsize=2)
    ax[0].scatter(np.full(len(vals), i) + rng.uniform(-0.12, 0.12, len(vals)), vals, s=5, color="black", zorder=3)
ax[0].axhline(AU["BatchTopK"]["chance_abs_cos_null"], color=OI["grey"], ls="--", lw=0.8)
ax[0].text(1.45, AU["BatchTopK"]["chance_abs_cos_null"], "random-pair\nmean", fontsize=6, va="center", ha="right", color="#555555")
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["BatchTopK", "CoDI"]); ax[0].set_ylabel(r"$|\cos(w_{main}, w_{abs})|$ on full events")
ax[0].set_title("(a) decoder overlap", loc="left")
# (b) grouped fractions
keys = [("full_rate", "full\nrate"), ("absorber_subtraction_restores", "C1: absorber\nsubtraction\nrestores"),
        ("probe_only_fires", "C2: probe-\nonly encoder\nfires"), ("chance_explained", "null: chance-\nexplained\nfraction")]
for i, (m, c) in enumerate(meths):
    for j, (k, _) in enumerate(keys):
        vals = [s[k] for s in AU[m]["per_seed"].values()]
        mu, l, h = seed_ci(vals)
        ax[1].bar(j + (i - 0.5) * 0.36, mu, 0.36, color=c, edgecolor="black", linewidth=0.4, yerr=[[l], [h]], capsize=1.5,
                  error_kw=dict(lw=0.6), label=m if j == 0 else None)
ax[1].set_xticks(range(len(keys))); ax[1].set_xticklabels([k[1] for k in keys], fontsize=6.3)
ax[1].set_ylabel("fraction"); ax[1].set_ylim(0, 1.12); ax[1].legend(frameon=False, loc="upper left")
ax[1].set_title("(b) Pythia-160M autopsy (5 seeds each)", loc="left")
# (c) split stratification across official checkpoints
for tag, blk, mk in [("Pythia", P2, "o"), ("Gemma", G2, "s")]:
    if blk is None:
        continue
    for r in blk["rows"].values():
        if r["n_prompts_split_gt1"]:
            ax[2].scatter(r["full_split1"], r["full_split_gt1"], marker=mk, s=14, color=ARCH_C[r["arch"]], edgecolor="black", linewidth=0.3)
ax[2].plot([0, 0.85], [0, 0.85], color=OI["grey"], ls="--", lw=0.8)
ax[2].set_xlim(0, 0.85); ax[2].set_ylim(0, 0.85)
ax[2].set_xlabel(r"full rate, $|$split$|=1$ letters"); ax[2].set_ylabel(r"full rate, $|$split$|>1$ letters")
ax[2].set_title("(c) main-latent count", loc="left")
from matplotlib.lines import Line2D
ax[2].legend(handles=[Line2D([], [], marker="o", ls="", color="w", markeredgecolor="black", markersize=4, label="Pythia"),
                      Line2D([], [], marker="s", ls="", color="w", markeredgecolor="black", markersize=4, label="Gemma")], frameon=False, loc="upper left")
save(fig, "fig4_codi_pythia_mechanism")
print("figures OK")


# ---------------------------------------------------------------- Figure 5 (v3): C2 specificity, semantic hierarchy, frozen-decoder pursuit
c2a = V["v3_c2"]["aggregate"]; sea = V["v3_semantic"]["aggregate"]
fig, ax = plt.subplots(1, 3, figsize=(6.75, 2.6), gridspec_kw=dict(width_ratios=[1.0, 1.05, 1.1]), constrained_layout=True)
grp = [("Pythia\nletters", c2a["pythia"]), ("Gemma\nletters", c2a["gemma"]), ("Pythia\nsem.", sea["pythia"]), ("Gemma\nsem.", sea["gemma"])]
x = np.arange(len(grp)); wdt = 0.36
for off, key, col, lab in [(-wdt / 2, "C2_fprm_recall_full", OI["blue"], "parent probe (FPR-matched)"),
                           (wdt / 2, "wrong_recall_full", OI["grey"], "wrong-concept probe (control)")]:
    mu = np.array([100 * g[key]["mean"] for _, g in grp])
    lo = mu - np.array([100 * g[key]["ci95"][0] for _, g in grp]); hi = np.array([100 * g[key]["ci95"][1] for _, g in grp]) - mu
    ax[0].bar(x + off, mu, wdt, color=col, label=lab, yerr=[lo, hi], capsize=2, error_kw=dict(lw=0.7))
    for xi, m_, h_ in zip(x + off, mu, hi):
        ax[0].text(xi, m_ + h_ + 1.5, f"{m_:.1f}", ha="center", va="bottom", fontsize=5.6)
ax[0].set_xticks(x); ax[0].set_xticklabels([g[0] for g in grp], fontsize=6.3)
ax[0].set_ylim(0, 122); ax[0].set_yticks([0, 25, 50, 75, 100]); ax[0].set_ylabel("recall on full-absorption events (%)")
ax[0].legend(loc="upper center", frameon=False, fontsize=5.6, ncol=1, bbox_to_anchor=(0.5, 1.02))
ax[0].set_title("(a) FPR-matched C2 specificity", loc="left")

sc = V["v3_semantic"]["checkpoints"]
WX = {4096: 0, 16384: 1, 65536: 2}
for mm, ls, mk in [("pythia", "-", "o"), ("gemma", "--", "s")]:
    for ar in ["Standard", "BatchTopK", "JumpRelu", "MatryoshkaBatchTopK"]:
        rs = sorted([v for v in sc[mm].values() if v["arch"] == ar], key=lambda v: v["width"])
        if not rs:
            continue
        ax[1].plot([WX[v["width"]] for v in rs], [100 * v["full_absorption"] for v in rs], ls=ls, marker=mk, ms=3, lw=1.1 if ar == "MatryoshkaBatchTopK" else 0.9,
                   color=ARCH_C[ar], label=f"{ARCH_L[ar].split(' ')[0]}" if mm == "pythia" else None)
ax[1].set_xticks([0, 1, 2]); ax[1].set_xticklabels(["4k", "16k", "65k"]); ax[1].set_xlabel("SAE width")
ax[1].set_ylabel("semantic full absorption (%)")
pm = V["v3_semantic"]["data"]
ax[1].text(0.03, 0.97, f"absorber subtraction restores parent:\nPythia {100 * pm['pythia']['max_rest_full']:.1f}% (max), Gemma {100 * pm['gemma']['max_rest_full']:.1f}% (max)",
           transform=ax[1].transAxes, va="top", ha="left", fontsize=5.6)
from matplotlib.lines import Line2D
h1, l1 = ax[1].get_legend_handles_labels()
h1 += [Line2D([], [], color=OI["grey"], ls="-", marker="o", ms=3, lw=0.8), Line2D([], [], color=OI["grey"], ls="--", marker="s", ms=3, lw=0.8)]
l1 += ["Pythia-160M", "Gemma-2-2B"]
ax[1].legend(h1, l1, loc="center left", frameon=False, fontsize=5.4, bbox_to_anchor=(0.0, 0.55))
ax[1].set_ylim(0, 60)
ax[1].set_title("(b) Semantic hierarchy", loc="left")

pr = V["v4_pursuit"]["rows"]; tol = V["v4_pursuit"]["config"]["L0_TOL"]
MC = {"semi_fista": OI["blue"], "fista_zero": OI["purple"], "mp_zero": OI["verm"]}
ML = {"semi_fista": "semi-amortized FISTA", "fista_zero": "zero-init FISTA (Pythia)", "mp_zero": "matching pursuit"}
SZ = {4096: 7, 16384: 13, 65536: 24}
for md in ["semi_fista", "fista_zero", "mp_zero"]:
    for mm, mk in [("pythia", "o"), ("gemma", "s")]:
        rs = [r for r in pr.values() if r["mode"] == md and r["model"] == mm and r["l0_rel_vs_base"] <= tol]
        if not rs:
            continue
        ax[2].scatter([100 * r["dfve"] for r in rs], [r["full_ratio"] for r in rs], s=[SZ[r["width"]] for r in rs],
                      marker=mk, color=MC[md], edgecolor="k", linewidth=0.3, label=ML[md] if mm == "pythia" else None, zorder=3, alpha=0.9)
ax[2].axhline(1, color="k", lw=0.6, ls=":"); ax[2].axvline(0, color="k", lw=0.6, ls=":")
ax[2].set_yscale("log"); ax[2].set_ylim(1.5e-4, 12); ax[2].set_yticks([1e-3, 1e-2, 0.1, 1, 10]); ax[2].set_yticklabels(["0.001", "0.01", "0.1", "1", "10"])
ax[2].set_xlim(-42, 5)
ax[2].set_xlabel("$\\Delta$FVE vs. amortized encoder (pts)"); ax[2].set_ylabel("full absorption / baseline")
ax[2].legend(loc="lower right", frameon=False, fontsize=5.4, markerscale=0.9)
ax[2].text(0.03, 0.97, "frozen decoder, matched $L_0$\no Pythia, s Gemma\nsize: 4k < 16k < 65k", transform=ax[2].transAxes, va="top", ha="left", fontsize=5.4)
ax[2].set_title("(c) Frozen-decoder pursuit", loc="left")
save(fig, "fig5_v3_specificity_semantic_pursuit")


# ---------------------------------------------------------------- Figure 6 (v4): multi-layer replication + encoder-decoder re-alignment
from matplotlib.ticker import FixedLocator, NullLocator
mlv = V["v4_multilayer"]["rows"]; plv = V["v4_multilayer"]["pooled"]
fig = plt.figure(figsize=(6.75, 3.75), constrained_layout=True)
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0])
axA = fig.add_subplot(gs[0]); axB1 = fig.add_subplot(gs[1]); axB2 = fig.add_subplot(gs[2])
LAY = ["5", "12", "20"]; xl = np.arange(3); bw = 0.36
for off, w, col, lab in [(-bw / 2, "16384", "#9ecae1", "full absorption, 16k"), (bw / 2, "65536", OI["blue"], "full absorption, 65k")]:
    vals = [100 * mlv[f"L{L}/{w}/JumpRelu"]["full_absorption"] for L in LAY]
    axA.bar(xl + off, vals, bw, color=col, label=lab, edgecolor="k", linewidth=0.3, zorder=2)
    for xi, v_ in zip(xl + off, vals):
        axA.text(xi, v_ + 1.5, f"{v_:.0f}", ha="center", va="bottom", fontsize=6.4, color="k", zorder=4)
    axA.scatter(xl + off, [100 * mlv[f"L{L}/{w}/JumpRelu"]["C2_fprm_recall_full"] for L in LAY], marker="D", s=13, color=OI["orange"], edgecolor="k",
                linewidth=0.3, zorder=5, label="parent probe recall (FPR-matched)" if w == "16384" else None)
    axA.scatter(xl + off, [100 * mlv[f"L{L}/{w}/JumpRelu"]["wrong_recall_full"] for L in LAY], marker="x", s=14, color=OI["black"], linewidth=0.8,
                zorder=5, label="wrong-letter probe recall" if w == "16384" else None)
    axA.scatter(xl + off, [100 * mlv[f"L{L}/{w}/JumpRelu"]["rest_full"] for L in LAY], marker="v", s=12, color=OI["verm"], edgecolor="k", linewidth=0.3,
                zorder=6, label="absorber subtraction restores ($R_{\\mathrm{abs}}$)" if w == "16384" else None)
axA.set_xticks(xl); axA.set_xticklabels(["L5", "L12", "L20"], fontsize=7.0); axA.set_xlabel("Gemma-2-2B layer (Gemma Scope)", fontsize=7.2); axA.set_ylim(0, 182); axA.set_yticks([0, 25, 50, 75, 100])
axA.set_ylabel("% of prompts (bars); % of events (markers)", fontsize=7.2)
axA.legend(loc="upper left", frameon=False, fontsize=6.3, ncol=1, handlelength=1.2, borderaxespad=0.1)
axA.text(0.02, 0.70, f"pooled over {plv['n_full_total']:,} events:\n$R_{{\\mathrm{{abs}}}}$ {100 * plv['rest_full']:.2f}%; parent probe {100 * plv['C2_fprm_recall_full']:.1f}%;\nwrong letter {100 * plv['wrong_recall_full']:.2f}%",
         transform=axA.transAxes, ha="left", va="top", fontsize=6.3)
axA.set_title("(a) Multi-layer replication", loc="left")

RR = V["v4_realign"]["rows"]; P4 = V["v4_pursuit"]["rows"]
CKS = [("pythia", "65536/BatchTopK", "Py BTK"), ("pythia", "65536/JumpRelu", "Py JR"), ("gemma", "65536/BatchTopK", "Gm BTK"), ("gemma", "65536/JumpRelu", "Gm JR")]
MK = {"pythia": "o", "gemma": "s"}
METH = [("semi", "semi-amort. FISTA", OI["blue"]), ("mp", "matching pursuit", OI["verm"]), ("raw", "re-align $\\beta$=.5, no refit", OI["grey"]),
        ("r05", "re-align $\\beta$=.5 + NNLS", OI["green"]), ("r10", "re-align $\\beta$=1 + NNLS", "#00553f")]
def pt(m, ck, meth):
    if meth in ("semi", "mp"):
        r = P4[f"{m}/{ck}/{'semi_fista' if meth == 'semi' else 'mp_zero'}"]; b = P4[f"{m}/{ck}/baseline"]
        return 100 * r["dfve"], 100 * r["restore"], 100 * (r["full"] - b["full"])
    kind, beta = {"raw": ("raw", "0.5"), "r05": ("refit", "0.5"), "r10": ("refit", "1.0")}[meth]
    r = RR[f"{m}/{ck}/{kind}/{beta}"]
    return 100 * r["d_fve_vs_orig"], 100 * r["restore_fixed"], 100 * r["d_fixed_full_vs_orig"]
for m, ck, lab in CKS:
    xr, yr, _ = pt(m, ck, "raw"); xf, yf, _ = pt(m, ck, "r05")
    axB1.annotate("", xy=(xf, yf), xytext=(xr, yr), arrowprops=dict(arrowstyle="->", color=OI["grey"], lw=0.6, shrinkA=2, shrinkB=2), zorder=2)
for key, lab, col in METH:
    for m, mk in [("pythia", "o"), ("gemma", "s")]:
        P = [pt(mm, ck, key) for mm, ck, _ in CKS if mm == m]
        axB1.scatter([p[0] for p in P], [p[1] for p in P], marker=mk, s=18, color=col if key != "raw" else "white", edgecolor=col if key == "raw" else "k",
                     linewidth=0.8 if key == "raw" else 0.3, zorder=4, label=lab if m == "pythia" else None)
axB1.set_xscale("symlog", linthresh=10, linscale=1.0); axB1.set_xlim(-250, 3)
axB1.xaxis.set_major_locator(FixedLocator([-100, -10, -3, 0])); axB1.set_xticklabels(["$-$100", "$-$10", "$-$3", "0"])
axB1.xaxis.set_minor_locator(NullLocator())
axB1.set_yscale("log"); axB1.set_ylim(0.004, 1500); axB1.set_yticks([0.1, 1, 10, 100]); axB1.set_yticklabels(["0.1", "1", "10", "100"])
axB1.set_xlabel("$\\Delta$FVE vs. original SAE (pts, symlog)"); axB1.set_ylabel("$R_{\\mathrm{main}}$: parent latent restored (%)")
axB1.legend(loc="lower left", frameon=False, fontsize=6.2, handletextpad=0.3, borderaxespad=0.1)
_rf = [pt(m, ck, k)[1] for m, ck, _ in CKS for k in ("r05", "r10")]; _sf = [pt(m, ck, "semi")[1] for m, ck, _ in CKS]
axB1.text(0.03, 0.99, f"65k BatchTopK/JumpReLU,\n$L_0$ matched or lower;\n$R_{{\\mathrm{{main}}}}$: NNLS refit {min(_rf):.1f}–{max(_rf):.1f}%,\nsemi-FISTA {min(_sf):.1f}–{max(_sf):.1f}%; arrows: rescue",
          transform=axB1.transAxes, va="top", ha="left", fontsize=6.2)
axB1.set_title("(b) Restoration vs. FVE", loc="left")

xb = np.arange(len(CKS)); bw2 = 0.2
for j, (key, lab, col) in enumerate([METH[0], METH[1], METH[3], METH[4]]):
    vals = [pt(m, ck, key)[2] for m, ck, _ in CKS]
    axB2.bar(xb + (j - 1.5) * bw2, vals, bw2, color=col, edgecolor="k", linewidth=0.3, label=lab, zorder=3)
axB2.axhline(0, color="k", lw=0.6)
for i, (m, ck, _) in enumerate(CKS):
    d1 = 100 * RR[f"{m}/{ck}/refit/0.5"]["d_fixed_f1_vs_orig"]
    axB2.text(xb[i] + 1.0 * bw2, 1.0, f"F1\n{d1:+.1f}", ha="center", va="bottom", fontsize=6.0, color=OI["green"])
axB2.set_xticks(xb); axB2.set_xticklabels([c[2].replace(" ", "\n") for c in CKS], fontsize=7.0)
axB2.set_ylabel("$\\Delta$ full absorption (pts)"); axB2.set_ylim(-22, 62)
axB2.legend(loc="upper right", frameon=False, fontsize=6.2, handlelength=1.0, borderaxespad=0.1)
axB2.set_title("(c) 65k change", loc="left")
save(fig, "fig6_v4_multilayer_realignment")


# ---------------------------------------------------------------- Fig 0 (v5): visual abstract
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
p2p, p2g, mlp = V["p2_pythia"], V["p2_gemma"], V["v4_multilayer"]["pooled"]
bsp = V["v5_bootstrap"]["realign_letter_pooled"]
RR4 = V["v4_realign"]["rows"]
fig = plt.figure(figsize=(6.75, 3.95))
ax = fig.add_axes([0.01, 0.55, 0.98, 0.40]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.0, 1.03, "(a) Three channels of a silent parent latent, and which remedy can reach each one", fontsize=8.4, fontweight="bold", va="bottom")
def box(x, y, w, h, txt, ec, fc="white", fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.02", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.2)
def arrow(x0, y0, x1, y1, c="#555555"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.7, color=c))
box(0.0, 0.22, 0.20, 0.56, "SAEBench\nfull-absorption event:\nall parent (main)\nlatents silent; an\nabsorber carries the\nprobe direction", OI["grey"], fc="#F2F2F2", fs=7.0)
ys = [0.69, 0.35, 0.01]; hh = 0.30
chan = [("C1  absorber crowding\nre-encoding\n$x - f_{j^*}w_{j^*}$ lets the parent fire", CH_C[1]),
        ("C2  encoder recall failure\nparent probe present;\na probe-only encoder fires", CH_C[2]),
        ("C3  residual\nweak or below-threshold\nparent evidence", CH_C[3])]
rem = [("decoder penalties (CoDI) and\nabsorber surgery act here only\n(Prop. 3a)", CH_C[1]),
       ("re-alignment + NNLS refit:\npartial, bounded gain (Prop. 3c);\npursuit restores few (3b)", CH_C[2]),
       ("no post-hoc fix;\nreport the chance floor\n(Prop. 1)", CH_C[3])]
for y, (t, c), (t2, c2) in zip(ys, chan, rem):
    box(0.255, y, 0.325, hh, t, c, fs=7.0)
    box(0.66, y, 0.34, hh, t2, c2, fc="#FAFAFA", fs=7.0)
    arrow(0.205, 0.50, 0.255, y + hh / 2); arrow(0.58, y + hh / 2, 0.66, y + hh / 2)
# (b) channel shares
ax = fig.add_axes([0.215, 0.13, 0.19, 0.30])
rows = [("Pythia-160M SAEBench\n(18 SAEs)", p2p["pooled_share_C1"], p2p["pooled_share_C2"], p2p["pooled_share_C3"]),
        ("Gemma-2-2B SAEBench\n(8 SAEs)", p2g["pooled_share_C1"], p2g["pooled_share_C2"], p2g["pooled_share_C3"]),
        ("Gemma Scope L5/12/20\n(6 SAEs)", mlp["share_C1"], mlp["share_C2"], mlp["share_C3"])]
for i, (lab, c1_, c2_, c3_) in enumerate(rows):
    y = len(rows) - 1 - i; left = 0
    for v, ch in ((c1_, 1), (c2_, 2), (c3_, 3)):
        ax.barh(y, 100 * v, left=left, color=CH_C[ch], height=0.6, label=("C%d" % ch) if i == 0 else None)
        left += 100 * v
    ax.text(101.5, y, "C1\n%.1f%%" % (100 * c1_), va="center", fontsize=7.0, color=CH_C[1], clip_on=False, linespacing=1.0)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7.2)
ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("share of full-absorption events (%)", fontsize=7.2)
fig.text(0.01, 0.50, "(b) Real LMs: C1 is negligible, C2 dominates", fontsize=8.4, fontweight="bold")
ax.legend(ncol=3, fontsize=7.0, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.98), handlelength=1.0, columnspacing=0.8, borderaxespad=0.1)
# (c) restoration by remedy
ax = fig.add_axes([0.725, 0.13, 0.255, 0.30])
rest_abs = [r_["rest_full"] for r_ in list(p2p["rows"].values()) + list(p2g["rows"].values())] + [r_["rest_full"] for r_ in V["v4_multilayer"]["rows"].values()]
mpv, semv = [], []
for r_ in V["v4_pursuit"]["rows"].values():
    if r_.get("restore") is not None and r_["mode"] in ("mp_zero", "semi_fista"):
        (mpv if r_["mode"] == "mp_zero" else semv).append(r_["restore"])
items = [("absorber subtraction (32)", rest_abs, None, OI["verm"]), ("matching pursuit (17)", mpv, None, OI["purple"]),
         ("semi-amortized FISTA (17)", semv, None, OI["orange"])]
for b, lab in (("0.5", "re-align $\\beta$=0.5 + NNLS (8)"), ("1.0", "re-align $\\beta$=1 + NNLS (8)")):
    vals = [RR4[k]["restore_fixed"] for k in RR4 if k.endswith("/refit/" + b) and RR4[k]["arch"] in ("BatchTopK", "JumpRelu")]
    items.append((lab, vals, bsp["matched/refit/beta%s/restore" % b], OI["blue"]))
for i, (lab, vals, bq, c) in enumerate(items):
    y = len(items) - 1 - i
    vals = [100 * v for v in vals]
    ax.plot([min(vals), max(vals)], [y, y], color=c, lw=3.0, alpha=0.35, solid_capstyle="round")
    ax.scatter(vals, [y] * len(vals), s=8, color=c, zorder=3, lw=0)
    if bq:
        ax.errorbar(100 * bq["point"], y + 0.32, xerr=[[100 * (bq["point"] - bq["ci95"][0])], [100 * (bq["ci95"][1] - bq["point"])]], fmt="D", ms=3, color="black", elinewidth=0.8, capsize=1.5)
ax.set_yticks(range(len(items))); ax.set_yticklabels([it[0] for it in items][::-1], fontsize=7.2)
ax.set_xlim(-1, 45); ax.set_ylim(-0.6, len(items) - 0.3)
ax.set_xlabel("parent latent restored (%)", fontsize=7.2)
fig.text(0.515, 0.50, "(c) Re-alignment restores the parent latent most often", fontsize=8.4, fontweight="bold")
ax.text(1.0, 1.02, "dots: SAEs (n); diamond: pooled, 95% CI", transform=ax.transAxes, fontsize=7.0, va="bottom", ha="right", color="#333333")
save(fig, "fig0_visual_abstract")

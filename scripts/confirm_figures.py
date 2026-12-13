"""Publication figures for the confirmatory study -> paper/figures/confirm_*.pdf/.png"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "paper", "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
S = json.load(open(os.path.join(ROOT, "results/confirmatory_p2_summary.json")))
rows = S["table"]
archs = ["BatchTopK", "TopK", "JumpRelu", "Standard", "GatedSAE", "MatryoshkaBatchTopK"]
lab = {"BatchTopK": "BatchTopK", "TopK": "TopK", "JumpRelu": "JumpReLU", "Standard": "ReLU (std.)", "GatedSAE": "Gated", "MatryoshkaBatchTopK": "Matryoshka"}
W = [4096, 16384, 65536]
get = lambda a, w, k: next(r[k] for r in rows if r["arch"] == a and r["width"] == w)

# ---- Fig 1: full absorption decomposed into channels
fig, axes = plt.subplots(1, len(archs), figsize=(7.2, 2.0), sharey=True)
cols = {"C1": "#d62728", "C2": "#1f77b4", "C3": "#bbbbbb"}
for ax, a in zip(axes, archs):
    x = np.arange(3); bottom = np.zeros(3)
    for c, name in [("C1", "absorber crowding"), ("C2", "encoder/threshold recall"), ("C3", "chance / weak signal")]:
        v = np.array([get(a, w, f"abs_rate_{c}") for w in W])
        ax.bar(x, v, bottom=bottom, color=cols[c], width=0.7, label=name); bottom += v
    ax.plot(x, [get(a, w, "official_full_absorption") for w in W], "k_", ms=14, mew=1.5, label="official SAEBench")
    ax.set_xticks(x, ["4k", "16k", "65k"]); ax.set_title(lab[a])
axes[0].set_ylabel("full-absorption rate")
axes[-1].legend(fontsize=6, frameon=False, loc="upper right", bbox_to_anchor=(1.05, 1.0))
fig.tight_layout(); fig.savefig(f"{OUT}/confirm_fig1_channels.pdf"); fig.savefig(f"{OUT}/confirm_fig1_channels.png")

# ---- Fig 2: restoration counterfactuals vs width
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.0), sharey=False)
for a in archs:
    axes[0].plot(W, [get(a, w, "rest_orth") for w in W], "o-", label=lab[a])
    axes[1].plot(W, [get(a, w, "probe_fires") for w in W], "o-")
    axes[2].plot(W, [get(a, w, "chance_explained_capped") for w in W], "o-")
for ax, t in zip(axes, ["absorber removal restores main\n(probe-orthogonal counterfactual)", "probe-only encoder would fire", "chance-explained fraction\n(permuted-cosine null / observed)"]):
    ax.set_xscale("log", base=2); ax.set_xticks(W, ["4k", "16k", "65k"]); ax.set_title(t, fontsize=7); ax.set_ylim(0, 1 if "restores" not in t else 0.2)
axes[0].axhline(0.40, ls="--", c="k", lw=0.7); axes[0].text(4300, 0.185, "pre-registered\nprediction: 0.40 at 65k", fontsize=5.5, va="top")
axes[0].legend(fontsize=5.5, frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/confirm_fig2_counterfactuals.pdf"); fig.savefig(f"{OUT}/confirm_fig2_counterfactuals.png")

# ---- Fig 3: P1 confusion + full vs orthogonal restoration
P1 = json.load(open(os.path.join(ROOT, "results/confirmatory_p1_planted.json")))["summary"]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.1))
for ax, kind in zip(axes[:2], ["threshold", "topk"]):
    M = np.array([[P1[f"{kind}/{c}"]["diag_share"][f"C{j}"]["pooled"] for j in (1, 2, 3)] for c in ["C1", "C2", "C3"]])
    ax.imshow(M, vmin=0, vmax=1, cmap="Greys")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color="w" if M[i, j] > 0.5 else "k", fontsize=7)
    ax.set_xticks(range(3), ["C1", "C2", "C3"]); ax.set_yticks(range(3), ["C1", "C2", "C3"])
    ax.set_xlabel("diagnosed"); ax.set_ylabel("planted"); ax.set_title(f"P1 ({'BatchTopK-threshold' if kind == 'threshold' else 'TopK'})")
for i, kind in enumerate(["threshold", "topk"]):
    ct = P1[f"{kind}/C1"]["channel_table_pooled"]
    axes[2].bar(np.arange(2) + 0.38 * i, [ct["rest_full"], ct["rest_orth"]], width=0.36, label=kind)
axes[2].set_xticks(np.arange(2) + 0.19, ["full subtraction\nx - f w", "probe-orthogonal\nx - f(w - (w.p)p)"]); axes[2].set_ylim(0, 1.05)
axes[2].set_title("planted C1: restoration rate"); axes[2].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/confirm_fig3_p1.pdf"); fig.savefig(f"{OUT}/confirm_fig3_p1.png")

# ---- Fig 4: Exp A specificity and joint-training stability
A = json.load(open(os.path.join(ROOT, "results/confirmatory_expA_controls.json")))["summary"]
s1 = A["surgery1_btk"]; V = ["sham", "latent", "gt", "wrongparent", "randmatched"]
names = ["sham", "true parent\n(latent)", "true parent\n(GT)", "wrong\nparent", "random\n(cos-matched)"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2))
for i, ph in enumerate(["adapted_enc", "adapted_joint"]):
    m = [s1[v][ph]["absorption@hungarian"]["mean"] for v in V]
    e = np.array([[m[k] - s1[v][ph]["absorption@hungarian"]["ci"][0], s1[v][ph]["absorption@hungarian"]["ci"][1] - m[k]] for k, v in enumerate(V)]).T
    axes[0].bar(np.arange(5) + 0.4 * i, m, 0.38, yerr=e, capsize=2, label="encoder-only adaptation" if i == 0 else "joint enc+dec adaptation")
axes[0].set_xticks(np.arange(5) + 0.2, names, fontsize=6); axes[0].set_ylabel("absorption (Hungarian, re-matched)")
axes[0].legend(fontsize=6, frameon=False); axes[0].set_title("Surgery 1 (BatchTopK): project direction out of child decoders")
s2 = A["surgery2_codi"]; al = ["0.0", "0.1", "0.2", "0.3", "0.5", "0.7"]
for n, lb in [("latent", "true parent"), ("wrongparent", "wrong parent"), ("random", "random")]:
    m = [s2[n][a]["adapted_enc"]["absorption@hungarian"]["mean"] for a in al]
    lo = [s2[n][a]["adapted_enc"]["absorption@hungarian"]["ci"][0] for a in al]; hi = [s2[n][a]["adapted_enc"]["absorption@hungarian"]["ci"][1] for a in al]
    axes[1].plot([float(a) for a in al], m, "o-", label=lb); axes[1].fill_between([float(a) for a in al], lo, hi, alpha=0.2)
axes[1].set_xlabel("injection strength alpha"); axes[1].set_ylabel("absorption (Hungarian)"); axes[1].legend(fontsize=6, frameon=False)
axes[1].set_title("Surgery 2 (CoDI): inject direction into child decoders")
fig.tight_layout(); fig.savefig(f"{OUT}/confirm_fig4_expA.pdf"); fig.savefig(f"{OUT}/confirm_fig4_expA.png")
print("figures written to", OUT)

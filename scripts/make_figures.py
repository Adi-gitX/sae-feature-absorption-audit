"""Vector figures for the paper from results/v2_summary.json."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                     "ytick.major.width": 0.7, "savefig.pad_inches": 0.03, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "serif", "font.serif": ["Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix"})
S = json.load(open("results/v2_summary.json"))
OUT = "paper/figures/"
LABEL = {"BatchTopK": "BatchTopK", "CoDI": "CoDI", "ExDI": "ExDI", "UniDI": "UniDI",
         "UniDI_matched": "UniDI (grad-matched)", "ExDI_matched": "ExDI (grad-matched)",
         "CoDI_shuffled": "Shuffled pairs", "CoDI_shuffled_gm": "Shuffled pairs (grad-matched)",
         "CoDI_freq": "Frequency-only (grad-matched)", "CoDI_frozen": "CoDI, frozen $r$",
         "OrtSAE": "OrtSAE", "C2R": "C$^2$R"}
COL = {"BatchTopK": "0.35", "CoDI": "#c0392b", "ExDI": "#2c7fb8", "UniDI": "#7b3294", "UniDI_matched": "#7b3294",
       "ExDI_matched": "#2c7fb8", "CoDI_shuffled": "#e08214", "CoDI_shuffled_gm": "#e08214", "CoDI_freq": "#1b9e77",
       "CoDI_frozen": "#d6604d", "OrtSAE": "#4d9221", "C2R": "#8c510a"}
TW = 5.5
# Compact arm names for figure axes (same abbreviations as the text and Fig. 4).
SHORT = dict(LABEL, UniDI_matched="UniDI-m", ExDI_matched="ExDI-m", CoDI_shuffled="Shuffled",
             CoDI_shuffled_gm="Shuffled-gm", CoDI_freq="Freq-only", CoDI_frozen="CoDI, frozen $r$")

# ---------------- Figure 1: Gate 1 ----------------
order = ["BatchTopK", "UniDI", "ExDI", "OrtSAE", "C2R", "UniDI_matched", "ExDI_matched", "CoDI_shuffled",
         "CoDI_shuffled_gm", "CoDI_freq", "CoDI_frozen", "CoDI"]
fig, ax = plt.subplots(1, 3, figsize=(TW, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.0]))
y = np.arange(len(order))[::-1]
for yi, m in zip(y, order):
    s = S["summary"][m]["absorption"]
    ax[0].errorbar(s["mean"], yi, xerr=[[s["mean"] - s["ci"][0]], [s["ci"][1] - s["mean"]]], fmt="o", ms=3.5,
                   color=COL[m], capsize=1.8, lw=1.0)
ax[0].set_yticks(y); ax[0].set_yticklabels([SHORT[m] for m in order])
ax[0].set_xlabel("absorption (95% CI)"); ax[0].set_title("(a) all arms, 30 seeds", loc="left")
ax[0].axvline(S["summary"]["CoDI"]["absorption"]["mean"], color=COL["CoDI"], lw=0.5, ls=":")
gate = ["UniDI_matched", "ExDI_matched", "CoDI_shuffled", "CoDI_shuffled_gm", "CoDI_freq"]
yg = np.arange(len(gate))[::-1]
for yi, g in zip(yg, gate):
    c = S["gate1"]["controls"][g]
    ax[1].errorbar(c["diff"], yi, xerr=[[c["diff"] - c["ci"][0]], [c["ci"][1] - c["diff"]]], fmt="s", ms=3.5,
                   color=COL[g], capsize=1.8, lw=1.0)
ax[1].axvline(0, color="k", lw=0.6)
ax[1].set_yticks(yg); ax[1].set_yticklabels([SHORT[g] for g in gate])
ax[1].set_xlabel(r"$\Delta$ abs. (CoDI $-$ control)"); ax[1].set_title("(b) Gate-1 controls", loc="left")
for m in order:
    a = S["summary"][m]["absorption"]; f = S["summary"][m]["fvu"]
    ax[2].errorbar(f["mean"], a["mean"], xerr=[[f["mean"] - f["ci"][0]], [f["ci"][1] - f["mean"]]],
                   yerr=[[a["mean"] - a["ci"][0]], [a["ci"][1] - a["mean"]]], fmt="o", ms=3.3, color=COL[m], lw=0.8,
                   mfc=COL[m] if m in ("CoDI", "BatchTopK", "OrtSAE", "C2R") else "white")
ax[2].set_xlabel("FVU"); ax[2].set_ylabel("absorption"); ax[2].set_title("(c) cost vs. benefit", loc="left")
fig.tight_layout(w_pad=0.8)
fig.savefig(OUT + "fig1_gate1.pdf", bbox_inches="tight"); fig.savefig(OUT + "fig1_gate1.png", dpi=200, bbox_inches="tight")

# ---------------- Figure 2: trajectories + interventions ----------------
plt.rcParams.update({"axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
fig, ax = plt.subplots(1, 3, figsize=(TW, 2.3))
def band(a, d, m, key, lab=None, ls="-", col=None):
    t = d[key]; st = np.array(t["step"])[1:]; mu = np.array(t["mean"])[1:]; sd = np.array(t["sd"])[1:]; n = S["n_seeds"]
    se = 1.96 * sd / np.sqrt(n)
    a.plot(st, mu, ls, color=col or COL.get(m, "k"), lw=1.0, label=lab or SHORT.get(m, m))
    a.fill_between(st, mu - se, mu + se, color=col or COL.get(m, "k"), alpha=0.15, lw=0)
for m in ["BatchTopK", "CoDI", "ExDI", "UniDI_matched", "CoDI_shuffled_gm"]:
    band(ax[0], S["traj"][m], m, "absorption")
    band(ax[1], S["traj"][m], m, "contamination")
ax[0].set_title("(a) absorption", loc="left"); ax[0].set_xlabel("step"); ax[0].set_ylabel("absorption")
ax[1].set_title("(b) child-latent contamination", loc="left"); ax[1].set_xlabel("step"); ax[1].set_ylabel(r"$|\cos(w_{\ell_c}, g_p)|$")
ax[0].legend(frameon=False, loc="upper center", fontsize=6.5, ncol=2, handlelength=1.0, columnspacing=0.5, handletextpad=0.4)
ax[0].set_ylim(0, 0.47); ax[0].set_yticks([0, 0.1, 0.2, 0.3]); ax[1].set_ylim(0.3, 0.58)
I = S.get("interventions")
if I:
    ICOL = {"BTK->CoDI": "#c0392b", "CoDI->BTK": "0.35", "CoDI->Shuffled": "#e08214", "UniDI_matched->CoDI": "#7b3294"}
    ILAB = {"BTK->CoDI": "BTK$\\to$CoDI", "CoDI->BTK": "CoDI$\\to$off", "CoDI->Shuffled": "CoDI$\\to$shuf.",
            "UniDI_matched->CoDI": "UniDI-m$\\to$CoDI"}
    for name, d in I["schedules"].items():
        band(ax[2], d["traj"], name, "absorption", lab=ILAB[name], col=ICOL[name])
    ax[2].axvline(I["switch_step"], ymax=0.72, color="k", lw=0.6, ls="--")  # stops below the legend
    ax[2].set_title("(c) mid-training switches", loc="left"); ax[2].set_xlabel("step"); ax[2].set_ylabel("absorption")
    ax[2].set_ylim(0, 0.47); ax[2].set_yticks([0, 0.1, 0.2, 0.3])
    ax[2].legend(frameon=False, fontsize=5.4, loc="upper center", ncol=2, handlelength=1.2, columnspacing=0.6)
fig.tight_layout(w_pad=0.7)
fig.savefig(OUT + "fig2_dynamics.pdf", bbox_inches="tight"); fig.savefig(OUT + "fig2_dynamics.png", dpi=200, bbox_inches="tight")

plt.rcParams.update({"axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
# ---------------- Figure 3: matching audit + Pareto ----------------
fig, ax = plt.subplots(1, 2, figsize=(TW, 2.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
arms = ["BatchTopK", "CoDI", "CoDI_shuffled_gm", "UniDI_matched", "ExDI_matched", "CoDI_freq", "OrtSAE", "C2R"]
MT = [("abs_maxcos", "max-cosine (default)"), ("abs_hungarian", "Hungarian 1-to-1"), ("abs_actcorr", "activation corr.")]
w = 0.26; x = np.arange(len(arms))
for i, (k, lab) in enumerate(MT):
    mu = [S["summary"][a][k]["mean"] for a in arms]
    lo = [S["summary"][a][k]["mean"] - S["summary"][a][k]["ci"][0] for a in arms]
    hi = [S["summary"][a][k]["ci"][1] - S["summary"][a][k]["mean"] for a in arms]
    ax[0].bar(x + (i - 1) * w, mu, w, yerr=[lo, hi], label=lab, color=["0.25", "0.55", "0.82"][i], capsize=1, error_kw=dict(lw=0.6))
ax[0].set_xticks(x); ax[0].set_xticklabels([SHORT[a] for a in arms], rotation=35, ha="right", rotation_mode="anchor")
ax[0].set_ylabel("absorption"); ax[0].set_ylim(0, 0.56); ax[0].set_yticks([0, 0.1, 0.2, 0.3]); ax[0].legend(frameon=False, ncol=1, loc="upper right", handlelength=1.0, borderaxespad=0.2); ax[0].set_title("(a) feature-matching audit", loc="left")
sw = S.get("sweep", {})
for meth in ["CoDI", "UniDI", "ExDI", "OrtSAE", "C2R"]:
    tags = sorted([t for t in sw if t.startswith(meth + "@")], key=lambda t: float(t.split("@")[1]))
    fv = [sw[t]["fvu"]["mean"] for t in tags]; ab = [sw[t]["absorption"]["mean"] for t in tags]
    ax[1].plot(fv, ab, "o-", ms=3, lw=1.0, color=COL[meth], label=LABEL[meth])
if "Matryoshka" in sw:
    ax[1].plot(sw["Matryoshka"]["fvu"]["mean"], sw["Matryoshka"]["absorption"]["mean"], "D", ms=4, color="k", label="Matryoshka")
b = S["summary"]["BatchTopK"]
ax[1].plot(b["fvu"]["mean"], b["absorption"]["mean"], "*", ms=8, color="0.35", label="BatchTopK")
ax[1].set_xscale("log"); ax[1].set_xlabel("FVU (log)"); ax[1].set_ylabel("absorption"); ax[1].set_title("(b) strength sweeps", loc="left")
ax[1].legend(frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=1.4)
fig.tight_layout(w_pad=0.6)
fig.savefig(OUT + "fig3_matching_pareto.pdf", bbox_inches="tight"); fig.savefig(OUT + "fig3_matching_pareto.png", dpi=200, bbox_inches="tight")
print("figures written")

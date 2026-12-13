"""Statistics for the v2 suite -> results/v2_summary.json (every number in the paper comes from here)."""
import sys, json
sys.path.insert(0, ".")
import numpy as np
from experiments.common import paired_stats, summarize, holm, by_seed

G = json.load(open("results/v2_gate1.json"))
runs = G["runs"]
METHODS = list(G["lambdas"])
MET = ["absorption", "fvu", "dead", "l0", "child_contamination", "parent_child_cos", "coact_parent_child",
       "frac_partial", "frac_full", "pen_gradnorm", "mmcs", "indep_mmcs", "family_mmcs", "pair_mmcs",
       "abs_maxcos", "abs_hungarian", "abs_actcorr", "collide_maxcos", "unique_maxcos", "parent_child_collision",
       "agree_maxcos_hungarian", "agree_maxcos_actcorr", "train_seconds"]
out = {"lambdas": G["lambdas"], "n_seeds": len({r["seed"] for r in runs})}
out["summary"] = {m: {k: summarize(runs, m, k) for k in MET} for m in METHODS}
co = by_seed(runs, "CoDI")
out["contrasts"] = {}
for m in METHODS:
    if m == "CoDI":
        continue
    b = by_seed(runs, m)
    out["contrasts"][m] = {k: paired_stats(co, b, k) for k in ["absorption", "fvu", "dead", "child_contamination",
                                                                 "abs_hungarian", "abs_actcorr", "pen_gradnorm", "frac_partial"]}
GATE = ["UniDI_matched", "ExDI_matched", "CoDI_shuffled", "CoDI_shuffled_gm", "CoDI_freq"]
ps = [out["contrasts"][g]["absorption"]["p_wilcoxon"] for g in GATE]
adj = holm(ps)
gate = {}
for g, pa in zip(GATE, adj):
    c = out["contrasts"][g]["absorption"]
    gate[g] = dict(diff=c["diff"], ci=c["ci"], p=c["p_wilcoxon"], p_holm=pa,
                   codi_lower=bool(c["ci"][1] < 0 and pa < 0.05),
                   fvu_diff=out["contrasts"][g]["fvu"]["diff"], fvu_ci=out["contrasts"][g]["fvu"]["ci"])
npass = sum(v["codi_lower"] for v in gate.values())
identity_ctrls = ["CoDI_shuffled", "CoDI_shuffled_gm", "CoDI_freq"]
id_pass = all(gate[g]["codi_lower"] for g in identity_ctrls)
mag_pass = all(gate[g]["codi_lower"] for g in ["UniDI_matched", "ExDI_matched"])
verdict = ("PASS" if npass == len(GATE) else ("PARTIAL" if npass > 0 else "FAIL"))
out["gate1"] = dict(controls=gate, n_pass=npass, n_controls=len(GATE), identity_controls_pass=id_pass,
                    magnitude_controls_pass=mag_pass, verdict=verdict)
# alternative matchings: does the CoDI-vs-control ordering survive?
out["matching"] = {}
for mt in ["abs_maxcos", "abs_hungarian", "abs_actcorr"]:
    out["matching"][mt] = {g: out["contrasts"][g].get(mt, paired_stats(co, by_seed(runs, g), mt))
                           for g in ["BatchTopK"] + GATE + ["OrtSAE", "C2R", "UniDI", "ExDI", "CoDI_frozen"]}
# trajectories (mean over seeds)
def traj_mean(rs, key):
    steps = [t["step"] for t in rs[0]["traj"]]
    arr = np.array([[t[key] for t in r["traj"]] for r in rs], dtype=float)
    return dict(step=steps, mean=arr.mean(0).tolist(), sd=arr.std(0, ddof=1).tolist())
TK = ["absorption", "parent_child_cos", "contamination", "coact", "r_pc", "frac_partial", "frac_full", "fvu", "dead"]
out["traj"] = {m: {k: traj_mean([r for r in runs if r["method"] == m], k) for k in TK} for m in METHODS}
try:
    I = json.load(open("results/v2_interventions.json"))
    ir = I["runs"]
    out["interventions"] = {"switch_step": I["switch_step"], "schedules": {}}
    refs = {"BatchTopK": by_seed(runs, "BatchTopK"), "CoDI": by_seed(runs, "CoDI")}
    for name in I["schedules"]:
        rs = [r for r in ir if r["method"] == name]
        bs = {r["seed"]: r for r in rs}
        # absorption at the switch (last log before switch) and at end
        def at(r, step):
            return [t for t in r["traj"] if t["step"] <= step][-1]["absorption"]
        pre = np.array([at(r, I["switch_step"] - 1) for r in rs]); end = np.array([r["absorption"] for r in rs])
        out["interventions"]["schedules"][name] = dict(
            final=summarize(rs, name, "absorption"), fvu=summarize(rs, name, "fvu"),
            abs_at_switch=dict(mean=float(pre.mean()), sd=float(pre.std(ddof=1))),
            change_after_switch=paired_stats({r["seed"]: dict(x=r["absorption"]) for r in rs},
                                             {r["seed"]: dict(x=at(r, I["switch_step"] - 1)) for r in rs}, "x"),
            vs_BatchTopK=paired_stats(bs, refs["BatchTopK"], "absorption"),
            vs_CoDI=paired_stats(bs, refs["CoDI"], "absorption"),
            traj={k: traj_mean(rs, k) for k in TK})
except FileNotFoundError:
    pass
try:
    S = json.load(open("results/v2_sweep.json"))["runs"]
    sw = {}
    for tag in sorted({r["method"] for r in S}):
        sw[tag] = {k: summarize(S, tag, k) for k in ["absorption", "fvu", "dead", "abs_hungarian", "abs_actcorr", "indep_mmcs"]}
    out["sweep"] = sw
except FileNotFoundError:
    pass
T = json.load(open("results/v2_tuning.json"))
out["tuning"] = dict(selected=T["selected"], val_btk_fvu=T["val_btk_fvu"], means=T["means"])
json.dump(out, open("results/v2_summary.json", "w"), indent=1)
print("GATE1", verdict, npass, "/", len(GATE))
for g, v in gate.items():
    print(f"  CoDI - {g:18s} dAbs={v['diff']:+.4f} CI[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] p={v['p']:.2e} holm={v['p_holm']:.2e} dFVU={v['fvu_diff']:+.4f}")
for m in METHODS:
    s = out["summary"][m]
    print(f"{m:18s} abs={s['absorption']['mean']:.3f}±{s['absorption']['sd']:.3f} fvu={s['fvu']['mean']:.4f} dead={s['dead']['mean']:.3f} gn={s['pen_gradnorm']['mean']:.4f} cont={s['child_contamination']['mean']:.3f} hung={s['abs_hungarian']['mean']:.3f} corr={s['abs_actcorr']['mean']:.3f} coll={s['collide_maxcos']['mean']:.2f}")

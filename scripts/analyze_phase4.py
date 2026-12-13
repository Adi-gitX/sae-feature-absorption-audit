"""Summary statistics for the Phase-4 Pythia study -> results/phase4_pythia_summary.json."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy import stats
from experiments.common import paired_stats, summarize, holm, by_seed

D = json.load(open("results/phase4_pythia.json"))
rs = D["runs"]
ARMS = ["BatchTopK", "CoDI", "UniDI_matched", "ExDI_matched", "CoDI_shuffled_gm", "CoDI_freq", "OrtSAE", "C2R"]
CONTROLS = ["UniDI_matched", "ExDI_matched", "CoDI_shuffled_gm", "CoDI_freq"]
REFS = ["BatchTopK", "OrtSAE", "C2R"]
METRICS = ["absorption", "full_absorption", "fvu", "ce_recovered", "l0", "dead", "mean_max_abs_cos", "mean_cos2",
           "pen_gradnorm", "mean_num_split_feats", "ksparse_f1_k1", "train_seconds", "total_seconds"]
out = dict(cfg=D["cfg"], meta=D["meta"], ce_ref=D["ce_ref"], lambdas=D["lambdas"], arms={}, comparisons={})
for a in ARMS:
    out["arms"][a] = {m: summarize(rs, a, m) for m in METRICS}
codi = by_seed(rs, "CoDI")
for m in ["absorption", "full_absorption", "fvu", "ce_recovered", "dead", "l0"]:
    comp = {}
    for b in CONTROLS + REFS:
        st = paired_stats(codi, by_seed(rs, b), m)
        d = np.array([codi[s][m] - by_seed(rs, b)[s][m] for s in sorted(codi)])
        st["p_ttest"] = float(stats.ttest_1samp(d, 0).pvalue) if np.std(d) > 0 else 1.0
        st["n_codi_lower"] = int((d < 0).sum())
        comp[b] = st
    for group in (CONTROLS, REFS):
        for key in ("p_wilcoxon", "p_ttest"):
            adj = holm([comp[b][key] for b in group])
            for b, p in zip(group, adj):
                comp[b][key.replace("p_", "holm_")] = p
    out["comparisons"][m] = comp
A = out["comparisons"]["absorption"]
ctrl_ok = {b: (A[b]["ci"][1] < 0 and A[b]["n_codi_lower"] >= 4) for b in CONTROLS}
btk_ok = A["BatchTopK"]["ci"][1] < 0
verdict = "PASS" if all(ctrl_ok.values()) else ("PARTIAL" if btk_ok else "FAIL")
out["gate2"] = dict(verdict=verdict, controls=ctrl_ok, codi_below_batchtopk=btk_ok,
                    rule="PASS: CoDI absorption < each control, paired bootstrap 95% CI excludes 0 and CoDI lower on >=4/5 seeds; "
                         "PARTIAL: only CoDI < BatchTopK (CI excludes 0); FAIL otherwise",
                    wilcoxon_floor_n5=0.0625)
json.dump(out, open("results/phase4_pythia_summary.json", "w"), indent=1)
print("GATE 2:", verdict, ctrl_ok, "btk", btk_ok)
for a in ARMS:
    s = out["arms"][a]
    print(f"{a:18s} abs {s['absorption']['mean']:.4f}±{s['absorption']['sd']:.4f} full {s['full_absorption']['mean']:.4f} "
          f"fvu {s['fvu']['mean']:.4f} ce {s['ce_recovered']['mean']:.4f} l0 {s['l0']['mean']:.1f} dead {s['dead']['mean']:.3f} "
          f"maxcos {s['mean_max_abs_cos']['mean']:.3f} gn {s['pen_gradnorm']['mean']:.3g}")
for m in ["absorption", "fvu", "ce_recovered", "dead"]:
    for b, st in out["comparisons"][m].items():
        print(f"  {m:13s} CoDI-{b:17s} d={st['diff']:+.4f} CI[{st['ci'][0]:+.4f},{st['ci'][1]:+.4f}] lower {st['n_codi_lower']}/5 "
              f"pW={st['p_wilcoxon']:.3g} holmW={st['holm_wilcoxon']:.3g} holmT={st['holm_ttest']:.3g}")

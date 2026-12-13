"""Full experiment suite on test seeds 0-4. Hyperparameters fixed from experiments/tune.py
(validation seeds 100-102) by the pre-declared rule in select_hparams()."""
import sys, json, time, collections, statistics as st
sys.path.insert(0, ".")
import numpy as np
from scipy import stats
from src.parallel import run_many

TEST = [0, 1, 2, 3, 4]
METRICS = ["fvu", "l0", "dead", "mmcs", "recovered", "absorption", "child_contamination",
           "parent_recall_nochild", "family_mmcs", "pair_mmcs", "pair_rho_err", "indep_mmcs"]


def select_hparams(tuning, fvu_slack=1.25):
    """For each regularised method pick the lambda with the lowest validation absorption
    subject to FVU <= fvu_slack * BatchTopK validation FVU. ReLU-L1: l1 whose L0 is closest to k=5."""
    g = collections.defaultdict(list)
    for r in tuning:
        g[(r["method"], r["ortho"], r["l1"])].append(r)
    mean = {k: {m: st.mean(x[m] for x in v) for m in METRICS} for k, v in g.items()}
    base = mean[("BatchTopK", 0.0, 0.0)]["fvu"]
    sel = {}
    for meth in ["OrthoUniform", "C2R", "CoDI", "ExDI", "Matryoshka+CoDI"]:
        cands = [(k[1], v) for k, v in mean.items() if k[0] == meth and v["fvu"] <= fvu_slack * base]
        if not cands:  # fall back to the smallest lambda
            cands = [min(((k[1], v) for k, v in mean.items() if k[0] == meth), key=lambda t: t[0])]
        sel[meth] = min(cands, key=lambda t: t[1]["absorption"])[0]
    l1s = [(k[2], v) for k, v in mean.items() if k[0] == "ReLU-L1"]
    sel["ReLU-L1"] = min(l1s, key=lambda t: abs(t[1]["l0"] - 5))[0]
    return sel, base


def agg(rs):
    out = {}
    for m in METRICS + ["train_seconds"]:
        xs = [r[m] for r in rs]
        out[m] = dict(mean=float(np.mean(xs)), sd=float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, values=xs)
    return out


def paired(a, b, metric):
    xa = [r[metric] for r in sorted(a, key=lambda r: r["seed"])]
    xb = [r[metric] for r in sorted(b, key=lambda r: r["seed"])]
    t, p = stats.ttest_rel(xa, xb)
    return dict(diff_mean=float(np.mean(np.array(xa) - np.array(xb))), t=float(t), p=float(p))


def main():
    tuning = json.load(open("results/tuning_raw.json"))
    sel, base_val_fvu = select_hparams(tuning)
    print("selected", sel)
    main_cfg = {
        "ReLU-L1": dict(method="ReLU-L1", l1=sel["ReLU-L1"]),
        "TopK": dict(method="TopK"),
        "BatchTopK": dict(method="BatchTopK"),
        "Matryoshka": dict(method="Matryoshka"),
        "OrthoUniform": dict(method="OrthoUniform", ortho=sel["OrthoUniform"]),
        "C2R": dict(method="C2R", ortho=sel["C2R"]),
        "CoDI": dict(method="CoDI", ortho=sel["CoDI"]),
        "ExDI": dict(method="ExDI", ortho=sel["ExDI"]),
        "CoDI-TopK": dict(method="CoDI-TopK", ortho=sel["CoDI"]),
        "Matryoshka+CoDI": dict(method="Matryoshka+CoDI", ortho=sel["Matryoshka+CoDI"]),
    }
    jobs, tags = [], []
    for name, kw in main_cfg.items():
        for s in TEST:
            jobs.append(dict(seed=s, **kw)); tags.append(("main", name, None))
    lams = [0.1, 0.3, 1.0, 3.0]
    LAMS = {"OrthoUniform": lams, "CoDI": lams, "ExDI": lams, "C2R": [0.003, 0.01, 0.03, 0.1, 0.3]}
    for meth in LAMS:
        for lam in LAMS[meth]:
            for s in TEST:
                jobs.append(dict(method=meth, ortho=lam, seed=s)); tags.append(("pareto", meth, lam))
    conds = {"m=96": dict(m=96), "m=256": dict(m=256),
             "rho=0.3": dict(data_overrides=dict(pair_rho=0.3)),
             "rho=0.8": dict(data_overrides=dict(pair_rho=0.8)),
             "children=6": dict(data_overrides=dict(n_children=6, n_indep=24))}
    for cname, ckw in conds.items():
        for name in ["BatchTopK", "Matryoshka", "OrthoUniform", "C2R", "CoDI"]:
            for s in TEST[:3]:
                jobs.append(dict(seed=s, **main_cfg[name], **ckw)); tags.append(("robust", name, cname))
    t0 = time.time()
    rs = run_many(jobs)
    print("runs", len(rs), "wall", round(time.time() - t0, 1))
    for r, tg in zip(rs, tags):
        r["tag"] = list(tg)
    json.dump(rs, open("results/raw_runs.json", "w"), indent=1)

    M = {"selected_hparams": sel, "val_batchtopk_fvu": base_val_fvu, "test_seeds": TEST,
         "n_runs": len(rs), "wall_seconds": time.time() - t0, "main": {}, "pareto": {}, "robust": {}, "tests": {}}
    by = collections.defaultdict(list)
    for r in rs:
        by[tuple(r["tag"])].append(r)
    for name in main_cfg:
        M["main"][name] = agg(by[("main", name, None)])
    for meth in LAMS:
        M["pareto"][meth] = {str(l): agg(by[("pareto", meth, l)]) for l in LAMS[meth]}
    for cname in conds:
        M["robust"][cname] = {n: agg(by[("robust", n, cname)]) for n in ["BatchTopK", "Matryoshka", "OrthoUniform", "C2R", "CoDI"]}
    ours = by[("main", "CoDI", None)]
    for other in main_cfg:
        if other == "CoDI":
            continue
        M["tests"][other] = {m: paired(ours, by[("main", other, None)], m)
                             for m in ["fvu", "absorption", "mmcs", "child_contamination", "indep_mmcs", "pair_rho_err"]}
    json.dump(M, open("results/metrics.json", "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()

"""Experiment C: non-hierarchical co-firing and synthetic-benchmark-bias stress test.
Arms: BatchTopK, CoDI (lambda=1.0), UniDI_matched (lambda=1.0, rescaled every step to CoDI's decoder-gradient norm).
10 seeds per cell, run_v2 hyperparameters (k=5, 2500 steps, batch 1024, lr 3e-3). Four axes:
  1. non-hierarchical distractors: 36 correlated (cos 0.6) non-hierarchical pairs (= number of parent-child pairs),
     co-occurrence q = P(b|a) in {0.50, 0.80, 0.95} at a fixed marginal rate; N kept at 128 (n_indep = 8)
  2. soft hierarchy: P(parent | child) in {1.0, 0.9, 0.7} (orphan children)
  3. non-orthogonal ground truth: cos(d_parent, d_child) in {0.0, 0.3, 0.6} exactly
  4. overcomplete: 512 features (48 families, 36 pairs, 248 independent) in d=128, m=256 latents, per-feature rates
     scaled by 1/4 (expected L0 ~ 3.9, k=5), uniform vs Zipf(s=1) firing rates
Writes results/evergreen_stress.json."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
import multiprocessing as mp
from scipy import stats
from experiments.evergreen_common import train, eval_set, extra_metrics, paired, summ, LAM_CODI

SEEDS = list(range(10))
ARMS = {"BatchTopK": None, "CoDI": LAM_CODI, "UniDI_matched": LAM_CODI}
OVER = dict(d=128, n_families=48, n_pairs=36, n_indep=248, p_parent=0.015, p_pair_joint=0.005, p_pair_single=0.005, p_indep=0.0075)
CELLS = {}
for q in [0.50, 0.80, 0.95]:
    CELLS[f"distractors36|q={q:.2f}"] = dict(axis="1_distractors", level=q, data_overrides=dict(n_pairs=36, n_indep=8, pair_q=q))
for h in [1.0, 0.9, 0.7]:
    CELLS[f"soft_hierarchy|h={h:.1f}"] = dict(axis="2_soft_hierarchy", level=h, data_overrides=dict(p_parent_given_child=h))
for c in [0.0, 0.3, 0.6]:
    CELLS[f"nonorth|cos={c:.1f}"] = dict(axis="3_nonorthogonal", level=c, data_overrides=dict(child_parent_cos=c))
CELLS["overcomplete512in256|uniform"] = dict(axis="4_overcomplete", level=0.0, m=256, data_overrides=dict(OVER))
CELLS["overcomplete512in256|zipf1"] = dict(axis="4_overcomplete", level=1.0, m=256, data_overrides=dict(OVER, zipf=1.0))
METRICS = ["absorption", "fvu", "pair_rho_err", "pc_geom_err", "child_contamination", "frac_full", "r_pc_ema", "r_pc_exact",
           "dead", "l0", "mmcs", "pair_mmcs", "family_mmcs"]


def job(j):
    torch.set_num_threads(1)
    cell = CELLS[j["cell"]]
    sae, data, info = train(j["arm"], j["seed"], ortho=ARMS[j["arm"]], m=cell.get("m", 128), data_overrides=cell["data_overrides"])
    x, z = eval_set(data, j["seed"])
    e = extra_metrics(sae, data, x, z)
    out = dict(cell=j["cell"], arm=j["arm"], seed=j["seed"], train_seconds=info["train_seconds"], **{k: e[k] for k in METRICS})
    print(f"{j['cell']:30s} {j['arm']:14s} s{j['seed']} abs={out['absorption']:.4f} fvu={out['fvu']:.4f} pair_err={out['pair_rho_err']:.3f} "
          f"t={info['train_seconds']:.0f}", flush=True)
    return out


def analyze(runs):
    out = {}
    for cname, cell in CELLS.items():
        R = {a: sorted([r for r in runs if r["cell"] == cname and r["arm"] == a], key=lambda r: r["seed"]) for a in ARMS}
        res = dict(axis=cell["axis"], level=cell["level"], arms={a: {k: summ([r[k] for r in R[a]]) for k in METRICS} for a in ARMS})
        res["contrasts"] = {f"{a}-{b}": {k: paired([r[k] for r in R[a]], [r[k] for r in R[b]]) for k in ["absorption", "fvu", "pair_rho_err", "pc_geom_err"]}
                            for a, b in [("CoDI", "BatchTopK"), ("UniDI_matched", "BatchTopK"), ("CoDI", "UniDI_matched")]}
        res["codi_margin_over_unidi_matched_per_seed"] = [rb["absorption"] - ra["absorption"] for ra, rb in zip(R["CoDI"], R["UniDI_matched"])]
        res["codi_relative_reduction_vs_btk"] = float(1 - np.mean([r["absorption"] for r in R["CoDI"]]) / np.mean([r["absorption"] for r in R["BatchTopK"]]))
        out[cname] = res
    # trend tests within each axis: margin (UniDI_matched - CoDI absorption) vs level
    trends = {}
    for axis in sorted({c["axis"] for c in CELLS.values()}):
        names = [n for n, c in CELLS.items() if c["axis"] == axis]
        lv = np.concatenate([[CELLS[n]["level"]] * len(SEEDS) for n in names])
        mg = np.concatenate([out[n]["codi_margin_over_unidi_matched_per_seed"] for n in names])
        pe = np.concatenate([[r["pair_rho_err"] for r in sorted([r for r in runs if r["cell"] == n and r["arm"] == "CoDI"], key=lambda r: r["seed"])] for n in names])
        lo, hi = names[0], names[-1]
        trends[axis] = dict(levels=[CELLS[n]["level"] for n in names],
                            margin_means=[float(np.mean(out[n]["codi_margin_over_unidi_matched_per_seed"])) for n in names],
                            spearman_margin_vs_level=dict(rho=float(stats.spearmanr(lv, mg).statistic), p=float(stats.spearmanr(lv, mg).pvalue)),
                            spearman_codi_pair_err_vs_level=dict(rho=float(stats.spearmanr(lv, pe).statistic), p=float(stats.spearmanr(lv, pe).pvalue)),
                            margin_last_minus_first=paired(out[hi]["codi_margin_over_unidi_matched_per_seed"], out[lo]["codi_margin_over_unidi_matched_per_seed"]))
    return dict(cells=out, trends=trends)


if __name__ == "__main__":
    t0 = time.time()
    jobs = [dict(cell=c, arm=a, seed=s) for c in CELLS for a in ARMS for s in SEEDS]
    jobs.sort(key=lambda j: -CELLS[j["cell"]].get("m", 128))   # slow (m=256) cells first
    with mp.get_context("fork").Pool(int(os.environ.get("PROCS", 8))) as pool:
        runs = pool.map(job, jobs, chunksize=1)
    json.dump(dict(config=dict(seeds=SEEDS, arms=ARMS, cells=CELLS, lam=LAM_CODI, k=5, steps=2500), summary=analyze(runs), runs=runs,
                   seconds=time.time() - t0), open("results/evergreen_stress.json", "w"), indent=1)
    print("C done", round(time.time() - t0), flush=True)

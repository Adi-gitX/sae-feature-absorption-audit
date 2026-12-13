"""Shared helpers for the v2 experiment suite."""
import json, collections, multiprocessing as mp
import numpy as np
from scipy import stats
from src.train import run

VAL = [100, 101, 102, 103, 104]
TEST30 = list(range(30))
GRIDS = {
    "CoDI": [0.1, 0.3, 1.0, 3.0], "UniDI": [0.1, 0.3, 1.0, 3.0], "ExDI": [0.1, 0.3, 1.0, 3.0],
    "OrtSAE": [0.01, 0.03, 0.1, 0.25, 0.5, 1.0, 2.5], "C2R": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
}
FVU_SLACK = 1.25


def _job(kw):
    return run(**kw)


def run_many(jobs, procs=8):
    with mp.get_context("fork").Pool(procs) as pool:
        return pool.map(_job, jobs, chunksize=1)


def select(tuning):
    """Pre-declared rule: lowest mean validation absorption s.t. FVU <= 1.25 x BatchTopK validation FVU."""
    g = collections.defaultdict(list)
    for r in tuning:
        g[(r["method"], r["ortho"])].append(r)
    mean = {k: {m: float(np.mean([x[m] for x in v])) for m in ["fvu", "absorption"]} for k, v in g.items()}
    base = mean[("BatchTopK", 0.0)]["fvu"]
    sel = {}
    for meth in GRIDS:
        c = [(k[1], v) for k, v in mean.items() if k[0] == meth and v["fvu"] <= FVU_SLACK * base]
        if not c:
            c = [min(((k[1], v) for k, v in mean.items() if k[0] == meth), key=lambda t: t[0])]
        sel[meth] = min(c, key=lambda t: t[1]["absorption"])[0]
    return sel, base, {f"{k[0]}@{k[1]}": v for k, v in mean.items()}


def by_seed(rs, method):
    return {r["seed"]: r for r in rs if r["method"] == method}


def paired_stats(a, b, metric, n_boot=10000, seed=0):
    """a, b: dict seed->run. Returns mean diff (a-b), paired bootstrap 95% CI, Wilcoxon p."""
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s][metric] - b[s][metric] for s in seeds])
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    try:
        p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return dict(n=len(d), diff=float(d.mean()), ci=[float(lo), float(hi)], p_wilcoxon=p,
                frac_a_lower=float((d < 0).mean()))


def summarize(rs, method, metric):
    xs = np.array([r[metric] for r in rs if r["method"] == method], dtype=float)
    rng = np.random.default_rng(1)
    bs = xs[rng.integers(0, len(xs), (10000, len(xs)))].mean(1)
    return dict(mean=float(xs.mean()), sd=float(xs.std(ddof=1)), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=len(xs))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run_max = 0
    for rank, i in enumerate(order):
        run_max = max(run_max, (m - rank) * ps[i]); adj[i] = min(1.0, run_max)
    return adj.tolist()

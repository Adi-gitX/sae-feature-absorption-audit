"""Shared machinery for the evergreen mechanistic experiments (A: decoder surgery, B: self-blinding, C: stress test).

* train(...)           exact replica of src.train.run's training loop (same RNG streams, same schedule) that returns
                       the trained SAE object, and optionally accepts (i) a custom initialisation hook and (ii) a custom
                       data generator. tests/test_evergreen.py checks bit-for-bit agreement with src.train.run.
* StressConfig / StressSuperposition
                       superset of the synthetic benchmark (src.data) with four stress knobs: non-hierarchical pair
                       co-occurrence q, soft hierarchy P(parent|child)=h, non-orthogonal parent-child ground truth
                       cos(d_p,d_c)=c, and Zipf firing frequencies. With all knobs at their defaults the generator is
                       *identical* to src.data.SyntheticSuperposition (delegates; verified in tests).
* surgery helpers      project_out / inject on decoder rows, encoder-only adaptation, fixed-matching absorption,
                       per-pair absorption, exact co-firing ratios.
"""
import sys, os, math, time
from dataclasses import dataclass
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
from scipy import stats
from src.data import DataConfig, SyntheticSuperposition
from src.saes import SAE, cofire_ratio
from src.train import method_kwargs, LAM_DEFAULT
from src.metrics import evaluate, _absorption

LAM_CODI = 1.0  # validation-selected CoDI lambda (results/v2_tuning.json); controls use the same lambda


# ----------------------------------------------------------------------------------------------- data
@dataclass
class StressConfig(DataConfig):
    pair_q: float = None            # P(b | a) for non-hierarchical pairs at fixed marginal rate (default q=0.5)
    p_parent_given_child: float = None  # soft hierarchy h (default 1.0: child => parent)
    child_parent_cos: float = None  # exact cos(d_parent, d_child) for every child (default: random directions)
    zipf: float = None              # Zipf exponent for per-family / per-pair / per-independent firing rates

    @property
    def is_default(self):
        return all(v is None for v in (self.pair_q, self.p_parent_given_child, self.child_parent_cos, self.zipf))


def _zipf_rates(n, base, s, gen):
    w = torch.arange(1, n + 1, dtype=torch.float32).pow(-s)
    w = w[torch.randperm(n, generator=gen)]
    return (base * w / w.mean()).clamp(max=0.5)


class StressSuperposition(SyntheticSuperposition):
    def __init__(self, cfg: StressConfig):
        super().__init__(cfg)
        c = cfg
        g = torch.Generator().manual_seed(cfg.seed + 777)
        if c.child_parent_cos is not None:
            D = self.D
            for p, ch in zip(self.parents, self.children):
                u = D[p]
                for ci in ch:
                    v = D[ci] - (D[ci] @ u) * u
                    v = v / v.norm()
                    D[ci] = c.child_parent_cos * u + (1 - c.child_parent_cos ** 2) ** 0.5 * v
            self.D = D
        s = c.zipf
        nf, npair, ni = c.n_families, c.n_pairs, c.n_indep
        p_on = c.p_pair_joint + c.p_pair_single
        self.p_par = _zipf_rates(nf, c.p_parent, s, g) if s else torch.full((nf,), c.p_parent)
        self.p_pair_on = _zipf_rates(npair, p_on, s, g) if s else torch.full((npair,), p_on)
        self.p_ind = _zipf_rates(ni, c.p_indep, s, g) if s else torch.full((ni,), c.p_indep)
        self.q = 0.5 if c.pair_q is None else c.pair_q
        self.h = 1.0 if c.p_parent_given_child is None else c.p_parent_given_child

    def sample(self, n, generator):
        c = self.cfg
        if c.is_default:
            return super().sample(n, generator)
        N = c.n_features
        z = torch.zeros(n, N)
        mag = c.mag_lo + (c.mag_hi - c.mag_lo) * torch.rand(n, N, generator=generator)
        for i, (p, ch) in enumerate(zip(self.parents, self.children)):
            pp = float(self.p_par[i])
            pa = torch.rand(n, generator=generator) < pp
            has_child = pa & (torch.rand(n, generator=generator) < c.p_child_given_parent)
            which = torch.randint(0, len(ch), (n,), generator=generator)
            z[pa, p] = 1.0
            for k, ci in enumerate(ch):
                z[has_child & (which == k), ci] = 1.0
            if self.h < 1.0:  # orphan children: P(parent | child) = h in expectation
                rate = pp * c.p_child_given_parent * (1 - self.h) / self.h / max(1e-9, 1 - pp)
                orph = (~pa) & (torch.rand(n, generator=generator) < rate)
                which2 = torch.randint(0, len(ch), (n,), generator=generator)
                for k, ci in enumerate(ch):
                    z[orph & (which2 == k), ci] = 1.0
        for j, (a, b) in enumerate(self.pairs):
            pon = float(self.p_pair_on[j])
            joint_p, single_p = self.q * pon, (1 - self.q) * pon
            u = torch.rand(n, generator=generator)
            joint = u < joint_p
            only_a = (u >= joint_p) & (u < joint_p + single_p)
            only_b = (u >= joint_p + single_p) & (u < joint_p + 2 * single_p)
            z[joint | only_a, a] = 1.0
            z[joint | only_b, b] = 1.0
        ind = torch.tensor(self.indep)
        z[:, ind] = (torch.rand(n, len(ind), generator=generator) < self.p_ind[None, :]).float()
        z = z * mag
        return z @ self.D, z


# ----------------------------------------------------------------------------------------------- training
def make_data(seed, data_overrides=None):
    return StressSuperposition(StressConfig(seed=1000 + seed, **(data_overrides or {})))


@torch.no_grad()
def matched_rpc(sae, data, match=None):
    """Mean EMA co-firing ratio r between matched parent and child latents (what the CoDI penalty sees)."""
    if match is None:
        Wn = sae.W_dec / sae.W_dec.norm(dim=1, keepdim=True)
        match = (data.D @ Wn.t()).argmax(1)
    rr = sae.r()
    return float(torch.stack([rr[match[p], match[c]] for p, ch in zip(data.parents, data.children) for c in ch]).mean())


def train(method, seed, ortho=None, m=128, steps=2500, batch=1024, lr=3e-3, warmup_ortho=200, data=None,
          data_overrides=None, init_fn=None, log_steps=(), log_fn=None, threads=1, kind_overrides=None):
    """Replica of src.train.run (no schedule) returning (sae, data, info). init_fn(sae, data) may overwrite weights
    after construction; log_fn(sae, data, step) is called at step 'init' and after each step in log_steps."""
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    if data is None:
        data = make_data(seed, data_overrides)
    d = data.cfg.d
    g_init = torch.Generator().manual_seed(seed)
    g_train = torch.Generator().manual_seed(10_000 + seed)
    kw = method_kwargs(method, m, ortho)
    kw.update(kind_overrides or {})
    sae = SAE(d, m, gen=g_init, **kw)
    sae.shuffle_gen.manual_seed(30_000 + seed)
    lam = ortho if ortho is not None else (LAM_DEFAULT if "ortho" in kw else 0.0)
    if init_fn is not None:
        init_fn(sae, data)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    traj = []
    if log_fn is not None:
        traj.append(dict(step="init", **log_fn(sae, data, "init")))
    log_steps = set(log_steps)
    t0 = time.time()
    for step in range(steps):
        sae.ortho = lam * min(1.0, step / max(1, warmup_ortho))
        x, _ = data.sample(batch, g_train)
        loss, rec = sae.loss(x, log_grad=False)
        opt.zero_grad(); loss.backward(); opt.step()
        sae.normalize_decoder()
        for gp in opt.param_groups:
            gp["lr"] = lr * (1.0 if step < 0.8 * steps else 0.1)
        if log_fn is not None and step in log_steps:
            traj.append(dict(step=step, **log_fn(sae, data, step)))
    sae.ortho = lam
    return sae, data, dict(method=method, seed=seed, ortho=lam, m=m, steps=steps, train_seconds=time.time() - t0, traj=traj)


def eval_set(data, seed, n_eval=40000):
    return data.sample(n_eval, torch.Generator().manual_seed(20_000 + seed))


@torch.no_grad()
def extra_metrics(sae, data, x, z):
    """Ground-truth evaluation (src.metrics.evaluate, full=False) plus parent-child geometry error and exact r_pc."""
    res = evaluate(sae, data, x, z, full=False)
    Wn = sae.W_dec / sae.W_dec.norm(dim=1, keepdim=True)
    match = (data.D @ Wn.t()).argmax(1)
    pc_err = [abs(float(Wn[match[c]] @ Wn[match[p]]) - float(data.D[c] @ data.D[p]))
              for p, ch in zip(data.parents, data.children) for c in ch]
    res["pc_geom_err"] = float(np.mean(pc_err))
    _, f = sae(x)
    a = (f > 0).float()
    r_exact = cofire_ratio(a.mean(0), a.t() @ a / a.shape[0])
    res["r_pc_exact"] = float(np.mean([float(r_exact[match[p], match[c]]) for p, ch in zip(data.parents, data.children) for c in ch]))
    res["r_pc_ema"] = matched_rpc(sae, data, match)
    return res


# ----------------------------------------------------------------------------------------------- surgery
def unit(v):
    return v / v.norm().clamp_min(1e-12)


@torch.no_grad()
def maxcos_match(sae, data):
    Wn = sae.W_dec / sae.W_dec.norm(dim=1, keepdim=True)
    return (data.D @ Wn.t()).argmax(1)


@torch.no_grad()
def project_out(W_dec, edits):
    """edits: list of (child_latent, direction). w_c <- normalize(w_c - (w_c . u) u), u = unit(direction).
    Applied sequentially (a child latent matched in two families is edited for each)."""
    W = W_dec.clone()
    for c, u in edits:
        u = unit(u)
        W[c] = unit(W[c] - (W[c] @ u) * u)
    return W


@torch.no_grad()
def inject(W_dec, edits, alpha):
    """w_c <- normalize(w_c + alpha * unit(u))."""
    W = W_dec.clone()
    for c, u in edits:
        W[c] = unit(W[c] + alpha * unit(u))
    return W


def pair_edits(data, match, W_dec, which="latent"):
    """Unique (child latent, parent direction) edits; pairs where parent and child share a latent are skipped."""
    edits, skipped, seen = [], 0, set()
    for p, ch in zip(data.parents, data.children):
        lp = int(match[p])
        for c in ch:
            lc = int(match[c])
            if lc == lp:
                skipped += 1
                continue
            if (lc, lp) in seen:
                continue
            seen.add((lc, lp))
            u = W_dec[lp].clone() if which == "latent" else data.D[p].clone()
            edits.append((lc, u))
    return edits, skipped


@torch.no_grad()
def abs_fixed(sae, data, x, z, match):
    """Firing absorption (paper metric) with a FIXED matching, FVU, and the decoder-side projection absorption:
    on parent&child samples, the share of the reconstruction's projection on d_p carried by latents other than the
    parent latent (synthetic analogue of SAEBench's projection-based absorption fraction), clipped to [0,1]."""
    xh, f = sae(x)
    fvu = float((xh - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum())
    act, zon = f > 0, z > 0
    ab, _ = _absorption(act, zon, data.parents, data.children, match)
    Wn = sae.W_dec / sae.W_dec.norm(dim=1, keepdim=True)
    # decoder rows are unit norm, so latent j contributes f_j * (w_j . d_p) to the reconstruction's d_p projection
    proj_abs = []
    for p, ch in zip(data.parents, data.children):
        lp = int(match[p])
        m1 = zon[:, p] & zon[:, ch].any(1)
        if not m1.any():
            continue
        contrib = f[m1] * (Wn @ data.D[p])[None, :]
        tot = contrib.clamp_min(0).sum(1)
        other = tot - contrib[:, lp].clamp_min(0)
        proj_abs.append(float((other / tot.clamp_min(1e-9)).clamp(0, 1).mean()))
    return dict(absorption=float(np.mean(ab)), fvu=fvu, proj_absorption=float(np.mean(proj_abs)))


@torch.no_grad()
def per_pair_absorption(sae, data, x, z, match=None):
    """1 - P(parent latent fires | parent on & this child on), one value per (parent, child) GT pair."""
    if match is None:
        match = maxcos_match(sae, data)
    _, f = sae(x)
    act, zon = f > 0, z > 0
    out = []
    for p, ch in zip(data.parents, data.children):
        for c in ch:
            msk = zon[:, p] & zon[:, c]
            out.append(float(1 - act[msk, match[p]].float().mean()) if msk.any() else float("nan"))
    return np.array(out)


def adapt_encoder(sae, data, seed, steps=500, lr=1e-3, batch=1024):
    """Encoder-only adaptation: decoder (W_dec, b_dec) frozen, encoder (W_enc, b_enc) trained on reconstruction (+AuxK),
    no penalty. Same data stream for every variant of a seed (common random numbers)."""
    sae.ortho = 0.0
    g = torch.Generator().manual_seed(50_000 + seed)
    opt = torch.optim.Adam([sae.W_enc, sae.b_enc], lr=lr)
    Wd, bd = sae.W_dec.detach().clone(), sae.b_dec.detach().clone()
    for _ in range(steps):
        x, _ = data.sample(batch, g)
        loss, _ = sae.loss(x)
        opt.zero_grad(); loss.backward()
        sae.W_dec.grad = None; sae.b_dec.grad = None
        opt.step()
    assert torch.equal(sae.W_dec.detach(), Wd) and torch.equal(sae.b_dec.detach(), bd)
    return sae


# ----------------------------------------------------------------------------------------------- statistics
def boot_ci(x, n_boot=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def paired(a, b, n_boot=10000, seed=0):
    """a, b: equal-length arrays paired by seed. Mean(a-b), bootstrap 95% CI, Wilcoxon p, frac(a<b)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    lo, hi = boot_ci(d, n_boot, seed)
    try:
        p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return dict(n=int(len(d)), diff=float(d.mean()), ci=[lo, hi], p_wilcoxon=p, frac_a_lower=float((d < 0).mean()),
                ci_excludes_zero=bool(lo > 0 or hi < 0))


def summ(x):
    x = np.asarray(x, float)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else 0.0, ci=boot_ci(x), n=int(len(x)))


def cluster_spearman(xs, ys, n_boot=2000, seed=0):
    """xs, ys: lists (one per seed) of per-pair arrays. Pooled Spearman with a seed-cluster bootstrap 95% CI."""
    def pooled(idx):
        X = np.concatenate([xs[i] for i in idx]); Y = np.concatenate([ys[i] for i in idx])
        ok = np.isfinite(X) & np.isfinite(Y)
        return float(stats.spearmanr(X[ok], Y[ok]).statistic)
    S = len(xs)
    rho = pooled(range(S))
    rng = np.random.default_rng(seed)
    bs = [pooled(rng.integers(0, S, S)) for _ in range(n_boot)]
    per_seed = [pooled([i]) for i in range(S)]
    X = np.concatenate(xs); Y = np.concatenate(ys); ok = np.isfinite(X) & np.isfinite(Y)
    return dict(rho=rho, ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                p_naive=float(stats.spearmanr(X[ok], Y[ok]).pvalue), n_pairs=int(ok.sum()), n_seeds=S,
                per_seed_mean=float(np.nanmean(per_seed)), per_seed_frac_positive=float(np.mean(np.array(per_seed) > 0)))

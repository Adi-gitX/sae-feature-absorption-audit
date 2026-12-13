"""Sparse autoencoders with pairwise decoder-incoherence penalties and causal controls.

Penalty family (Eq. 2-3 of the paper). With unit-normalised decoder rows w_i and
Gram matrix G_ij = cos(w_i, w_j),
    Omega_w(W) = (1/m) * sum_{i != j} w_ij * G_ij^2,      w_ij in [0, 1] (stop-gradient)
and the conditional co-firing rate (EMA statistics of binary firing masks)
    r_ij = C_ij / min(pi_i, pi_j)   (0 if min(pi_i, pi_j) == 0).
Modes
    unidi          w = 1                          (uniform decoder incoherence)
    codi           w = r                          (co-activation weighted)
    exdi           w = 1 - r                      (exclusivity weighted)  =>  UniDI = CoDI + ExDI exactly
    unidi_matched  w = 1,   rescaled every step to CoDI's decoder-gradient norm
    exdi_matched   w = 1-r, rescaled every step to CoDI's decoder-gradient norm
    codi_shuffled  w = r with pair identities randomly permuted every step (identical multiset of weights)
    codi_shuffled_gm  as codi_shuffled, additionally gradient-norm matched to CoDI
    codi_freq      w = clip(pi_i pi_j / min(pi_i, pi_j)) (co-firing expected under independence), grad-norm matched
    codi_frozen    w = r frozen at the step the penalty reaches full strength (end of warm-up)
    ortsae         OrtSAE (Korznikov et al., 2025, Eq. 3-4): chunk-mean of squared max cosine
    c2r            C2R (Jin et al., 2026, Eq. 15-16): ReLU(cos to nearest neighbour)^2 * (||Z_i|| + ||Z_j*||)
"""
import math
import torch
import torch.nn as nn

PAIR_MODES = {"unidi", "codi", "exdi", "unidi_matched", "exdi_matched", "codi_shuffled",
              "codi_shuffled_gm", "codi_freq", "codi_frozen"}
GN_MATCHED = {"unidi_matched", "exdi_matched", "codi_shuffled_gm", "codi_freq"}
ALL_MODES = PAIR_MODES | {"none", "ortsae", "c2r"}
DELTA = 1e-8


def unit_rows(W, delta=DELTA):
    return W / W.norm(dim=1, keepdim=True).clamp_min(delta)


def cofire_ratio(p, C, eps=1e-12):
    """r_ij = C_ij / min(p_i, p_j), zero-guarded; r is scale-free (binary masks)."""
    pmin = torch.minimum(p[:, None], p[None, :])
    r = torch.where(pmin > eps, C / pmin.clamp_min(eps), torch.zeros_like(C))
    return r.clamp(0.0, 1.0)


def weighted_incoherence(W, w):
    Wn = unit_rows(W)
    G = Wn @ Wn.t()
    m = W.shape[0]
    off = 1.0 - torch.eye(m, dtype=W.dtype, device=W.device)
    return (w.detach() * off * G.pow(2)).sum() / m


def ortsae_penalty(W, chunk_size=8192, gen=None):
    """OrtSAE Eq. 4 with K(m)=ceil(m/chunk_size) random chunks (K=1 for m<=8192)."""
    m = W.shape[0]
    K = math.ceil(m / chunk_size)
    perm = torch.randperm(m, generator=gen) if K > 1 else torch.arange(m)
    Wn = unit_rows(W)
    tot = 0.0
    for idx in perm.chunk(K):
        Wc = Wn[idx]
        G = Wc @ Wc.t()
        G = G.masked_fill(torch.eye(len(idx), dtype=torch.bool, device=W.device), float("-inf"))
        tot = tot + G.max(1).values.pow(2).mean()
    return tot / K


def c2r_penalty(W, f):
    """C2R Eq. 15-16 (full nearest-neighbour search, i.e. one chunk, T=1)."""
    Wn = unit_rows(W)
    G = Wn @ Wn.t()
    G = G.masked_fill(torch.eye(W.shape[0], dtype=torch.bool, device=W.device), float("-inf"))
    cmax, jstar = G.max(1)
    rho2 = torch.relu(cmax).pow(2)
    nz = f.norm(dim=0)
    return (rho2 * (nz + nz[jstar])).mean()


class SAE(nn.Module):
    def __init__(self, d, m, kind="batchtopk", k=5, l1=0.0, prefixes=None, ortho=0.0,
                 ortho_mode="none", ema=0.99, gen=None):
        super().__init__()
        assert kind in {"relu", "topk", "batchtopk"}
        assert ortho_mode in ALL_MODES, ortho_mode
        self.d, self.m, self.kind, self.k, self.l1 = d, m, kind, k, l1
        self.prefixes = sorted(prefixes) if prefixes else None
        if self.prefixes:
            assert self.prefixes[-1] == m
        self.ortho, self.ortho_mode, self.ema = ortho, ortho_mode, ema
        W = torch.randn(m, d, generator=gen)
        W = W / W.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(W.clone())
        self.W_enc = nn.Parameter(W.t().clone())
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.register_buffer("threshold", torch.tensor(0.0))
        self.register_buffer("p_fire", torch.zeros(m))
        self.register_buffer("co_fire", torch.zeros(m, m))
        self.register_buffer("n_updates", torch.tensor(0))
        self.register_buffer("since_fired", torch.zeros(m))
        self.r_frozen = None
        self.shuffle_gen = torch.Generator().manual_seed(12345)
        self.aux_k, self.aux_coef, self.dead_after = 32, 1 / 32, 100
        self.last_pen_gradnorm = float("nan")

    # ---------------- encoder / decoder ----------------
    def pre(self, x):
        return torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def encode(self, x, train=False):
        h = self.pre(x)
        if self.kind == "relu":
            return h
        if self.kind == "batchtopk" and not train:
            return h * (h > self.threshold)
        if self.kind == "topk":
            v, i = h.topk(self.k, dim=-1)
            return torch.zeros_like(h).scatter(-1, i, v)
        flat = h.flatten()
        kk = min(self.k * h.shape[0], flat.numel())
        v, i = flat.topk(kk)
        f = torch.zeros_like(flat).scatter(0, i, v).view_as(h)
        with torch.no_grad():
            pos = v[v > 0]
            if pos.numel() > 0:
                mn = pos.min()
                if self.n_updates > 0:
                    self.threshold.mul_(self.ema).add_((1 - self.ema) * mn)
                else:
                    self.threshold.copy_(mn)
        return f

    def decode(self, f):
        return f @ self.W_dec + self.b_dec

    def forward(self, x):
        f = self.encode(x, train=False)
        return self.decode(f), f

    # ---------------- firing statistics ----------------
    @torch.no_grad()
    def update_stats(self, f):
        a = (f > 0).float()
        p = a.mean(0)
        C = a.t() @ a / a.shape[0]
        if self.n_updates == 0:
            self.p_fire.copy_(p); self.co_fire.copy_(C)
        else:
            self.p_fire.mul_(self.ema).add_((1 - self.ema) * p)
            self.co_fire.mul_(self.ema).add_((1 - self.ema) * C)
        self.n_updates += 1
        self.since_fired.add_(1).mul_((a.sum(0) == 0).float())

    def r(self):
        return cofire_ratio(self.p_fire, self.co_fire)

    @torch.no_grad()
    def freeze_r(self):
        self.r_frozen = self.r().clone()

    def _shuffle(self, r):
        m = r.shape[0]
        iu = torch.triu_indices(m, m, 1)
        vals = r[iu[0], iu[1]]
        vals = vals[torch.randperm(vals.numel(), generator=self.shuffle_gen)]
        out = torch.zeros_like(r)
        out[iu[0], iu[1]] = vals
        return out + out.t()

    def pair_weights(self, mode=None):
        mode = mode or self.ortho_mode
        m = self.m
        off = 1 - torch.eye(m, device=self.W_dec.device)
        r = self.r()
        if mode in {"unidi", "unidi_matched"}:
            return off
        if mode == "codi":
            return r * off
        if mode in {"exdi", "exdi_matched"}:
            return (1 - r) * off
        if mode in {"codi_shuffled", "codi_shuffled_gm"}:
            return self._shuffle(r * off)
        if mode == "codi_freq":
            p = self.p_fire
            pmin = torch.minimum(p[:, None], p[None, :])
            rf = torch.where(pmin > 1e-12, p[:, None] * p[None, :] / pmin.clamp_min(1e-12), torch.zeros_like(pmin))
            return rf.clamp(0, 1) * off
        if mode == "codi_frozen":
            return (self.r_frozen if self.r_frozen is not None else r) * off
        raise ValueError(mode)

    def incoherence(self, mode=None):
        return weighted_incoherence(self.W_dec, self.pair_weights(mode))

    def penalty(self, f, mode=None):
        """Unscaled penalty for the current mode (gradient-norm matching applied here)."""
        mode = mode or self.ortho_mode
        if mode == "none":
            return torch.zeros((), device=f.device)
        if mode == "c2r":
            return c2r_penalty(self.W_dec, f)
        if mode == "ortsae":
            return ortsae_penalty(self.W_dec, gen=self.shuffle_gen)
        pen = self.incoherence(mode)
        if mode in GN_MATCHED:
            ref = self.incoherence("codi")
            g_ref = torch.autograd.grad(ref, self.W_dec, retain_graph=False)[0].norm()
            g_c = torch.autograd.grad(pen, self.W_dec, retain_graph=True)[0].norm()
            scale = (g_ref / g_c.clamp_min(1e-12)).detach()
            pen = scale * pen
        return pen

    # ---------------- objective ----------------
    def loss(self, x, log_grad=False):
        f = self.encode(x, train=True)
        self.update_stats(f)
        if self.prefixes:
            rec = 0.0
            for p in self.prefixes:
                xh = f[:, :p] @ self.W_dec[:p] + self.b_dec
                rec = rec + (xh - x).pow(2).sum(-1).mean()
            rec = rec / len(self.prefixes)
        else:
            rec = (self.decode(f) - x).pow(2).sum(-1).mean()
        total = rec
        if self.kind != "relu" and self.aux_coef > 0:
            total = total + self.aux_coef * self.aux_loss(x, f)
        if self.kind == "relu" and self.l1 > 0:
            total = total + self.l1 * (f * self.W_dec.norm(dim=1)).sum(-1).mean()
        if self.ortho > 0 and self.ortho_mode != "none":
            pen = self.ortho * self.penalty(f)
            if log_grad:
                g = torch.autograd.grad(pen, self.W_dec, retain_graph=True)[0]
                self.last_pen_gradnorm = float(g.norm())
            total = total + pen
        elif log_grad:
            self.last_pen_gradnorm = 0.0
        return total, rec

    def aux_loss(self, x, f):
        dead = self.since_fired > self.dead_after
        if dead.sum() == 0:
            return torch.zeros((), device=x.device)
        e = (x - self.decode(f)).detach()
        h = self.pre(x) * dead.float()
        kk = min(self.aux_k, int(dead.sum()))
        v, i = h.topk(kk, dim=-1)
        fa = torch.zeros_like(h).scatter(-1, i, v)
        eh = fa @ self.W_dec
        return (eh - e).pow(2).sum(-1).mean() / e.pow(2).sum(-1).mean().clamp_min(1e-8)

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)

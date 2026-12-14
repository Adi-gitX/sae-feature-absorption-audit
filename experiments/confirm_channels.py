"""Shared intervention-based three-channel diagnostic for SAEBench-style 'full absorption' prompts. The SAME code is used on the
planted synthetic positive control (P1) and on the official SAEBench checkpoints (P2).

An SAE is wrapped as LinSAE: gating pre-activation  pre = (x - b_dec) @ E + c   (linear in x), a firing rule
('threshold' scalar [BatchTopK/Matryoshka inference], 'jumprelu' per-latent, 'relu'/'gated' (> 0), 'topk' k per row),
activations f (decoder norms folded in, so W is unit-norm), unit decoder rows W, b_dec.

For every prompt whose main latents are silent and which SAEBench scores as full absorption (absorber = top
probe-projection latent), the diagnostic computes:
  Channel 1 (absorber crowding): does any main latent fire after re-encoding (full encoder incl. TopK competition)
     (a) x - f_abs w_abs                         [full subtraction]
     (b) x - f_abs (w_abs - (w_abs.p) p)          [probe-orthogonal subtraction: remove the absorber's non-parent
                                                   content but keep the parent signal it reconstructs]
     (c) x - f_abs (w_abs.p) p                    [probe-component-only subtraction; control]
     plus the same for the top-5 active latents and, as a specificity control, a random active non-absorber latent.
  Channel 2 (encoder / threshold recall): probe-only calibrated encoder a*(x_c.p)+c_main and tied encoder
     a*(x_c.w_main)+c_main (a fitted by least squares on prompts where the main fires and is not absorbed) exceed
     the main latent's firing threshold on this prompt; pre/threshold ratio and rank.
  Channel 3 (chance-cosine artifact): permuted-cosine null P(full | silent) over N_PERM permutations of cos(w_j, p)
     across latents (activations and main ids fixed).
Pre-specified per-prompt label (hierarchical): C1 if (a) or (b) restores; else C2 if the probe-only encoder fires;
else C3."""
import numpy as np
import torch

AF_COS, FULL_COS, PROP, MAXABS, TOPK_FEATS, EPS = 0.1, 0.025, 0.4, 3, 10, 1e-8
N_PERM = 50


class LinSAE:
    def __init__(self, E, c, W_dec_raw, b_dec, kind, thr=None, k=None, mag=None):
        """E [d,m] gating encoder, c [m] gating bias (applied to x - b_dec), W_dec_raw [m,d], kind in
        threshold|jumprelu|relu|gated|topk. thr scalar or [m]. mag: for gated, (scale[m], bias[m]) of the magnitude
        path f_mag = relu(scale * ((x-b_dec)@E) + bias)."""
        self.E, self.c = E.float().contiguous(), c.float()
        nrm = W_dec_raw.norm(dim=1)
        self.dnorm = nrm.float()
        self.W = (W_dec_raw / nrm.clamp_min(1e-12)[:, None]).float().contiguous()
        self.b_dec = b_dec.float()
        self.kind, self.k, self.mag = kind, k, mag
        self.thr = thr if thr is None or not torch.is_tensor(thr) else thr.float()
        self.m = self.W.shape[0]

    def pre(self, X):
        return (X - self.b_dec) @ self.E + self.c

    def fires_and_acts(self, P, X=None):
        """P: gating pre [n,m] -> (fire bool, f activations with decoder norm folded in)."""
        if self.kind == "threshold":
            fire = P > max(float(self.thr), 0.0)
            f = P * fire
        elif self.kind == "jumprelu":
            fire = (P > self.thr[None, :]) & (P > 0)
            f = P * fire
        elif self.kind == "relu":
            fire = P > 0
            f = P * fire
        elif self.kind == "topk":
            R = P.clamp_min(0)
            v, i = R.topk(self.k, dim=-1)
            fire = torch.zeros_like(P, dtype=torch.bool).scatter(-1, i, v > 0)
            f = R * fire
        elif self.kind == "gated":
            fire = P > 0
            scale, bias = self.mag
            xe = P - self.c                             # (x - b_dec) @ E
            f = torch.relu(scale * xe + bias) * fire
            fire = fire & (f > 0)
        else:
            raise ValueError(self.kind)
        return fire, f * self.dnorm[None, :]

    @torch.no_grad()
    def encode(self, X, bs=1024):
        out = []
        for i in range(0, len(X), bs):
            out.append(self.fires_and_acts(self.pre(X[i:i + bs]))[1])
        return torch.cat(out)

    @torch.no_grad()
    def main_threshold(self, P, j):
        """Threshold main latent j must exceed on each row of P (gating pre) to fire."""
        if self.kind == "threshold":
            return torch.full((P.shape[0],), max(float(self.thr), 0.0))
        if self.kind == "jumprelu":
            return torch.full((P.shape[0],), max(float(self.thr[j]), 0.0))
        if self.kind in ("relu", "gated"):
            return torch.zeros(P.shape[0])
        R = P.clamp_min(0).clone(); R[:, j] = -1.0
        return R.topk(self.k, dim=-1).values[:, -1].clamp_min(0)


def word_absorption(acts, cos, app, mains):
    """SAEBench FeatureAbsorptionCalculator.calculate_absorption for one prompt -> (fraction, is_full, top_latent)."""
    proj = acts * cos
    main_proj = float(proj[mains].sum())
    mask = torch.ones(proj.numel(), dtype=torch.bool); mask[mains] = False
    mask &= cos >= AF_COS; mask &= proj > 0
    pot = proj[mask]
    top_tot = float(pot.topk(min(MAXABS, pot.numel())).values.sum()) if pot.numel() else 0.0
    prop = top_tot / app if app != 0 else 0.0
    if main_proj >= app or prop < PROP:
        af = 0.0
    elif main_proj <= 0.0:
        af = 1.0
    else:
        unacc = app - main_proj; ab = min(top_tot, unacc); af = float(np.clip(ab / (ab + main_proj), 0, 1))
    top = int(proj.topk(min(TOPK_FEATS, proj.numel())).indices[0])
    full = (all(float(acts[i]) < EPS for i in mains) and float(cos[top]) >= FULL_COS and app >= 0
            and float(proj[top]) / app >= PROP) if app != 0 else False
    return af, bool(full), top


@torch.no_grad()
def perm_null_full(A_rows, cos, app, gen, n_perm=N_PERM):
    """A_rows [n,m] activations of silent prompts (mains silent). Returns per-row mean over permutations of the full
    criterion with cos permuted across latents."""
    n, m = A_rows.shape
    if n == 0:
        return np.zeros(0)
    nz = (A_rows > 0)
    cnt = nz.sum(1)
    K = max(1, int(cnt.max()))
    vals, idx = A_rows.topk(K, dim=1)                   # active latents (padded with zeros)
    hits = torch.zeros(n)
    app_t = torch.as_tensor(app, dtype=torch.float32)
    for _ in range(n_perm):
        cp = cos[torch.randperm(m, generator=gen)]
        cg = cp[idx]                                       # [n,K]
        proj = vals * cg
        proj = torch.where(vals > 0, proj, torch.zeros_like(proj))
        best, bi = proj.max(1)
        # if no positive projection among active latents, SAEBench's top latent has proj 0 -> fails the PROP test
        cbest = cg.gather(1, bi[:, None])[:, 0]
        ok = (best > 0) & (cbest >= FULL_COS) & (app_t >= 0) & (best / app_t.clamp_min(1e-12) >= PROP)
        hits += ok.float()
    return (hits / n_perm).numpy()


@torch.no_grad()
def diagnose_letter(sae, X, p, mains, gen, calib_mask_fn=None):
    """X [n,d] raw activations of one letter's absorption prompts, p unit probe [d], mains list of latent ids.
    Returns (rows: list of per-prompt dicts, letter summary dict)."""
    n = X.shape[0]
    P = sae.pre(X)
    fire, A = sae.fires_and_acts(P)
    cos = sae.W @ p
    app = (X @ p)
    afs, fulls, tops = [], [], []
    for r in range(n):
        af, full, top = word_absorption(A[r], cos, float(app[r]), mains)
        afs.append(af); fulls.append(full); tops.append(top)
    fulls = np.array(fulls); afs = np.array(afs)
    silent = ~fire[:, mains].any(1).numpy()
    Xc = X - sae.b_dec
    # ---- per-main calibration (probe-only & tied encoders) on prompts where that main fires and af == 0
    cal = {}
    for j in mains:
        thr_j = sae.main_threshold(P, j)
        okm = fire[:, j].numpy() & (afs == 0)
        zp, zt = Xc @ p, Xc @ sae.W[j]
        y = P[:, j] - sae.c[j]
        if okm.sum() >= 5:
            mk = torch.from_numpy(okm)
            a_p = float((zp[mk] * y[mk]).sum() / (zp[mk] ** 2).sum().clamp_min(1e-12))
            a_t = float((zt[mk] * y[mk]).sum() / (zt[mk] ** 2).sum().clamp_min(1e-12))
        else:
            a_p = a_t = float("nan")
        cal[j] = dict(thr=thr_j, a_p=a_p, a_t=a_t, probe_pre=a_p * zp + sae.c[j], tied_pre=a_t * zt + sae.c[j], n_cal=int(okm.sum()))
    En = sae.E / sae.E.norm(dim=0, keepdim=True).clamp_min(1e-12)
    rows = []
    full_idx = np.nonzero(fulls)[0]
    # ---- counterfactual re-encodings for full prompts (batched)
    def restored(Xp):
        Fp, _ = sae.fires_and_acts(sae.pre(Xp))
        return Fp[:, mains].any(1)
    if len(full_idx):
        fi = torch.from_numpy(full_idx)
        Xf = X[fi]; Af = A[fi]
        ab = torch.tensor([tops[i] for i in full_idx])
        fab = Af[torch.arange(len(fi)), ab][:, None]
        wab = sae.W[ab]
        wp = (wab @ p)[:, None]
        res_full = restored(Xf - fab * wab)
        res_orth = restored(Xf - fab * (wab - wp * p[None, :]))
        res_pcomp = restored(Xf - fab * wp * p[None, :])
        res_orth2 = restored(Xf - 2.0 * fab * (wab - wp * p[None, :]))     # dose-response (2x) sensitivity
        # exact additive decomposition of the strongest main latent's gating pre-activation on full prompts:
        #   pre = sum_j f_j (e.w_j) + e.(x - xhat) + c      (f in folded units, w unit-norm; mains are silent)
        Ao = Af.clone(); Ao[:, mains] = 0
        t5v, t5i = Ao.topk(5, dim=1)
        Pf = P[fi]
        mf = torch.tensor([max(mains, key=lambda j: float(Pf[q, j])) for q in range(len(fi))])
        Em = sae.E[:, mf].t()                                   # [n,d] encoder rows of the chosen main
        G = Af * (Em @ sae.W.t())                               # [n,m] per-latent contributions f_j e.w_j
        xhat = Af @ sae.W + sae.b_dec
        c_res = ((Xf - xhat) * Em).sum(1)
        c_lat = G.sum(1)
        c_abs = G[torch.arange(len(fi)), ab]
        c_abs_orth = fab[:, 0] * ((wab - wp * p[None, :]) * Em).sum(1)
        c_top5 = G.gather(1, t5i).sum(1)
        neg_lat = G.clamp(max=0).sum(1)
        c_const = sae.c[mf]
        neg_tot = neg_lat + c_res.clamp(max=0) + c_const.clamp(max=0)
        thr_f = torch.stack([sae.main_threshold(Pf[q:q + 1], int(mf[q]))[0] for q in range(len(fi))])
        deficit = thr_f - Pf[torch.arange(len(fi)), mf]
        Ao = Af.clone(); Ao[:, mains] = 0
        t5v, t5i = Ao.topk(5, dim=1)
        sub5 = torch.einsum("nk,nkd->nd", t5v, sae.W[t5i])
        sub5p = torch.einsum("nk,nk->n", t5v, sae.W[t5i] @ p)[:, None] * p[None, :]
        res5_full = restored(Xf - sub5)
        res5_orth = restored(Xf - (sub5 - sub5p))
        # random active non-absorber, non-main latent (specificity control)
        rnd = []
        for q in range(len(fi)):
            act = (Af[q] > 0).nonzero().flatten().tolist()
            act = [a for a in act if a != int(ab[q]) and a not in mains]
            rnd.append(act[int(torch.randint(len(act), (1,), generator=gen))] if act else -1)
        rnd = torch.tensor(rnd)
        has_r = rnd >= 0
        rr = rnd.clamp_min(0)
        fr = Af[torch.arange(len(fi)), rr][:, None] * has_r[:, None]
        wr = sae.W[rr]
        resR_full = restored(Xf - fr * wr) & has_r
        resR_orth = restored(Xf - fr * (wr - (wr @ p)[:, None] * p[None, :])) & has_r
    # ---- permutation null on silent prompts
    sil_idx = np.nonzero(silent)[0]
    null = perm_null_full(A[torch.from_numpy(sil_idx)] if len(sil_idx) else torch.zeros(0, sae.m), cos,
                          app[torch.from_numpy(sil_idx)].numpy() if len(sil_idx) else np.zeros(0), gen)
    null_map = dict(zip(sil_idx.tolist(), null.tolist()))
    fpos = {int(i): q for q, i in enumerate(full_idx)}
    for r in range(n):
        mfirst = max(mains, key=lambda j: float(P[r, j]))
        thr = float(cal[mfirst]["thr"][r])
        pre_m = float(P[r, mfirst])
        d = dict(full=bool(fulls[r]), silent=bool(silent[r]), af=float(afs[r]), n_main=len(mains), app=float(app[r]),
                 pre_ratio=pre_m / thr if thr > 0 else float("nan"), pre=pre_m, thr=thr,
                 rank=int((P[r] > P[r, mfirst]).sum()),
                 probe_fires=bool(any(float(cal[j]["probe_pre"][r]) > float(cal[j]["thr"][r]) for j in mains if np.isfinite(cal[j]["a_p"]))),
                 tied_fires=bool(any(float(cal[j]["tied_pre"][r]) > float(cal[j]["thr"][r]) for j in mains if np.isfinite(cal[j]["a_t"]))),
                 null_full=null_map.get(r))
        if r in fpos:
            q = fpos[r]; a = int(ab[q])
            d.update(abs_id=a, f_abs=float(fab[q, 0]),
                     cos_abs_p=float(cos[a]), cos_main_p=float(cos[mfirst]),
                     abs_cos_main_abs=float((sae.W[mfirst] @ sae.W[a]).abs()),
                     cos_e_main_w_main=float(En[:, mfirst] @ sae.W[mfirst]),
                     cos_e_main_w_abs=float(En[:, mfirst] @ sae.W[a]),
                     rest_full=bool(res_full[q]), rest_orth=bool(res_orth[q]), rest_pcomp=bool(res_pcomp[q]),
                     rest5_full=bool(res5_full[q]), rest5_orth=bool(res5_orth[q]),
                     restR_full=bool(resR_full[q]), restR_orth=bool(resR_orth[q]), has_rand=bool(has_r[q]),
                     rest_orth2=bool(res_orth2[q]),
                     dec_c_abs=float(c_abs[q]), dec_c_abs_orth=float(c_abs_orth[q]), dec_c_top5=float(c_top5[q]),
                     dec_c_lat=float(c_lat[q]), dec_c_res=float(c_res[q]), dec_c_const=float(c_const[q]),
                     dec_deficit=float(deficit[q]),
                     abs_share_neg=float((-c_abs[q]).clamp_min(0) / (-neg_tot[q]).clamp_min(1e-12)),
                     res_share_neg=float((-c_res[q]).clamp_min(0) / (-neg_tot[q]).clamp_min(1e-12)),
                     lat_share_neg=float((-neg_lat[q]).clamp_min(0) / (-neg_tot[q]).clamp_min(1e-12)),
                     abs_deficit_frac=float(-c_abs_orth[q] / deficit[q]) if float(deficit[q]) > 0 else float("nan"))
            d["channel"] = 1 if (d["rest_full"] or d["rest_orth"]) else (2 if d["probe_fires"] else 3)
        rows.append(d)
    summ = dict(n=n, absorption=float(afs.mean()), full_rate=float(fulls.mean()), silent_rate=float(silent.mean()),
                calib={int(j): dict(a_p=cal[j]["a_p"], a_t=cal[j]["a_t"], n_cal=cal[j]["n_cal"]) for j in mains})
    return rows, summ


def channel_table(rows):
    """Aggregate per-prompt rows (full prompts) into channel shares and diagnostic rates."""
    F = [r for r in rows if r["full"]]
    S = [r for r in rows if r["silent"]]
    out = dict(n_prompts=len(rows), n_full=len(F), n_silent=len(S))
    if not F:
        return out
    g = lambda k: float(np.mean([r[k] for r in F]))
    out.update({f"share_C{c}": float(np.mean([r["channel"] == c for r in F])) for c in (1, 2, 3)})
    for k in ["rest_full", "rest_orth", "rest_pcomp", "rest5_full", "rest5_orth", "restR_full", "restR_orth",
              "probe_fires", "tied_fires", "rest_orth2"]:
        out[k] = g(k)
    md = lambda k: float(np.nanmedian([r[k] for r in F]))
    for k in ["abs_share_neg", "res_share_neg", "lat_share_neg", "abs_deficit_frac", "cos_abs_p", "abs_cos_main_abs"]:
        out[f"median_{k}"] = md(k)
    out["frac_abs_cos_p_ge_0p1"] = float(np.mean([r["cos_abs_p"] >= 0.1 for r in F]))
    out["frac_abs_inhibitory"] = float(np.mean([r["dec_c_abs"] < 0 for r in F]))
    out["frac_abs_deficit_ge_0p5"] = float(np.mean([(r["abs_deficit_frac"] >= 0.5) if np.isfinite(r["abs_deficit_frac"]) else False for r in F]))
    out["C1_specific"] = float(np.mean([(r["rest_full"] or r["rest_orth"]) and not (r["restR_full"] or r["restR_orth"]) for r in F]))
    obs = len(F) / max(1, len(S))
    nul = float(np.mean([r["null_full"] for r in S])) if S else float("nan")
    out.update(p_full_given_silent=obs, p_full_given_silent_null=nul, chance_explained=nul / obs if obs > 0 else float("nan"),
               chance_explained_capped=min(1.0, nul / obs) if obs > 0 else float("nan"),
               excess_above_chance=obs - nul)
    return out

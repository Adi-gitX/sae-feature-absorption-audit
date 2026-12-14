"""V4-1: unsupervised, label-free, zero-retraining encoder-decoder RE-ALIGNMENT on OFFICIAL SAEBench checkpoints.

Hypothesis (from Channel 2): full absorption on real LMs is mostly an encoder recall failure -- the main latent's
encoder row e_j carries a large component orthogonal to its own (intact) decoder direction w_j, which vetoes firing.
Intervention (no probes, no hierarchy labels, no gradient steps; decoder W_dec, b_dec and encoder bias frozen):
    v_j(beta) = normalize((1 - beta) * unit(e_j) + beta * unit(w_j))                 for every latent j,
beta in {0, .25, .5, .75, 1} (beta = 0: original SAE; beta = 1: decoder-tied encoder direction).
Scale. VARIANT=norm keeps ||e_j|| (e_j(beta) = v_j ||e_j||, the literal pre-specified form). A pilot on Pythia 16k
BatchTopK (results/v4_scratch/pilot_normpreserving_pythia16k_btk.log) showed that this is not a usable encoder: the
decoder directions carry O(100x) larger generic-text variance than the learned encoder directions, so a handful of
latents dominate the global L0 budget (FVE -456 at beta = .25, -11,988 at beta = 1; main latents never fire). The
main VARIANT=moment therefore also re-standardises every latent label-free: the linear pre-activation of v_j is
affinely matched to the mean and standard deviation of the ORIGINAL pre-activation x_c . e_j on 4,096 generic-text
sink-filtered tokens disjoint from the calibration / FVE tokens (e_j(beta) = v_j s_j, c_j' = c_j + mu_e - s_j mu_v, s_j =
sigma_e / sigma_v). Both variants use no labels, probes or gradient steps.
Strict L0 matching (final protocol): TOKEN-WISE exact L0 -- see TokenMatched (on every token the re-aligned encoder
fires exactly as many latents as the original SAE does, ranked by margin over the checkpoint's own thresholds).
Superseded pilot protocol, kept for the record: a single global scalar offset delta added to the firing threshold (scalar BatchTopK /
Matryoshka inference threshold; per-latent JumpReLU thresholds; for the ReLU 'Standard' SAE a global encoder-bias
shift, f = relu(pre - delta), so that L0 is not capped by the ReLU's own zero threshold). delta is the exact order statistic that reproduces the baseline mean L0 on a
512-token generic-text calibration batch; L0 is then re-measured on 2,048 held-out tokens (|dL0|/L0 reported).
Per (checkpoint, beta): SAEBench first-letter absorption and full absorption with (a) the checkpoint's FIXED official
split latents and (b) split latents RE-DISCOVERED under the re-aligned encoder (SAEBench k-sparse probing port, same
seeded 4,000/3,000 subsample and batch 512 as V3-2; baseline re-discovered on the identical subsample); L0 and FVE;
main-latent TPR / FPR / F1 (positives = absorption prompts of letter L, negatives = absorption prompts of all other
letters); restoration of the main latent on the baseline full-absorption prompts. Also a beta in {0, .5, 1} sweep on
the 13-category semantic hierarchy (65k checkpoints).
Magnitude-refit read-out (beta in {0, .5, 1}): the re-aligned encoder only SELECTS the support; magnitudes are the
non-negative least-squares fit of the frozen decoder on that support (60 FISTA steps per token). This separates
"which latents fire" from "how strongly", since re-alignment makes per-token L0 very heterogeneous (pilot:
max per-token L0 79 -> 4,344 at beta = 1 with mean L0 matched) and mis-scales activations. Reported as 'refit'.
Run: python experiments/v4_encoder_realignment.py [pythia|gemma|semantic_pythia|semantic_gemma|analyze]."""
import os, sys, json, time, copy, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import torch

BETAS = [0.0, 0.25, 0.5, 0.75, 1.0]
BETAS_SEM = [0.0, 0.5, 1.0]
VARIANT = os.environ.get("VARIANT", "moment")
N_STAT = 4096
REFIT_BETAS = [0.0, 0.5, 1.0]
N_CAL, N_FVE, N_TR_RED, N_TE_RED, KSP_BATCH_RED = 1024, 2048, 4000, 3000, 512
CKPTS = {"pythia": [(w, a) for w in (14, 16) for a in ("BatchTopK", "JumpRelu", "Standard", "MatryoshkaBatchTopK")],
         "gemma": [(w, a) for w in (14, 16) for a in ("BatchTopK", "JumpRelu", "MatryoshkaBatchTopK")]}
CKPTS_SEM = {"pythia": [(16, a) for a in ("BatchTopK", "JumpRelu", "Standard", "MatryoshkaBatchTopK")],
             "gemma": [(16, a) for a in ("BatchTopK", "JumpRelu", "MatryoshkaBatchTopK")]}


def split_generic(Xe):
    """generic-text token sets. Attention-sink / massive-activation tokens (||x|| > 5 x median; Pythia L8 has ~1% such
    tokens with ||x|| ~ 310 vs median 25) are excluded from calibration, moment statistics and FVE, exactly as SAEBench
    excludes BOS; FVE on the unfiltered tokens is also reported (fve_raw)."""
    nrm = Xe.norm(dim=1)
    keep = nrm <= 5 * nrm.median()
    Xg = Xe[keep]
    return (Xg[:N_CAL], Xg[N_CAL:N_CAL + N_FVE], Xg[N_CAL + N_FVE:N_CAL + N_FVE + N_STAT], Xe[N_CAL:N_CAL + N_FVE],
            int((~keep).sum()))


def base_theta(sae):
    """firing threshold per latent before the offset (scalar or [m])."""
    if sae.kind == "threshold":
        return float(sae.thr)
    if sae.kind == "jumprelu":
        return sae.thr.clone()
    if sae.kind == "relu":
        return 0.0
    raise ValueError(sae.kind)


class TokenMatched:
    """Read-out of a re-aligned encoder at EXACTLY the baseline L0 on every token: on token x the k(x) latents with the
    largest margin pre_j(x) - theta_j fire (k(x) = number of latents the ORIGINAL SAE fires on x, theta_j = the
    checkpoint's own firing threshold, 0 for ReLU), with activation pre_j(x) (dropped if pre_j(x) <= 0). At beta = 0
    this reproduces the original SAE exactly. Same token-wise budget as mp_zero in V3-2."""
    def __init__(self, sae0, s):
        self.sae0, self.s = sae0, s
        self.W, self.b_dec, self.m, self.E, self.c, self.kind = s.W, s.b_dec, s.m, s.E, s.c, s.kind
        th = base_theta(sae0)
        self.theta = (max(th, 0.0) if not torch.is_tensor(th) else th.clamp_min(0)[None, :])

    @torch.no_grad()
    def encode(self, X, bs=1024):
        out = []
        for i in range(0, len(X), bs):
            xb = X[i:i + bs]
            k = (self.sae0.encode(xb) > 0).sum(1)
            P = self.s.pre(xb)
            kmax = max(1, int(k.max()))
            v, idx = (P - self.theta).topk(kmax, dim=1)
            keep = torch.arange(kmax)[None, :] < k[:, None]
            pv = P.gather(1, idx)
            keep &= pv > 0
            f = torch.zeros_like(P).scatter_(1, idx, pv * keep)
            out.append(f * self.s.dnorm[None, :])
        return torch.cat(out)


@torch.no_grad()
def realign(sae0, beta, Xcal, target_l0, Xstat=None):
    """re-aligned encoder (moment-matched), read out with the token-wise exact-L0 rule (TokenMatched)."""
    if beta == 0.0:
        return sae0, dict(readout="original")
    s = copy.copy(sae0)
    E = sae0.E
    en = E.norm(dim=0, keepdim=True).clamp_min(1e-12)
    v = (1 - beta) * E / en + beta * sae0.W.t()
    v = v / v.norm(dim=0, keepdim=True).clamp_min(1e-12)
    if VARIANT == "norm":
        s.E = (v * en).contiguous()
    else:
        Zc = Xstat - sae0.b_dec
        ze, zv = Zc @ E, Zc @ v
        sc = ze.std(0) / zv.std(0).clamp_min(1e-12)
        s.E = (v * sc[None, :]).contiguous()
        s.c = sae0.c + ze.mean(0) - sc * zv.mean(0)
        del Zc, ze, zv
    tm = TokenMatched(sae0, s)
    return tm, dict(readout="token_matched_exact_L0", cal_l0=float((tm.encode(Xcal) > 0).sum(1).float().mean()))


@torch.no_grad()
def realign_global_offset(sae0, beta, Xcal, target_l0, Xstat=None):
    """(superseded pilot read-out: one global threshold offset matching MEAN L0 on the calibration batch; per-token L0
    became so heavy-tailed under re-alignment that held-out mean L0 missed the target by up to 12%;
    results/v4_scratch/pilot_global_offset_pythia16k_btk.log)"""
    """returns a re-aligned copy of sae0 with L0 on Xcal matched to target_l0 via one global threshold offset."""
    if beta == 0.0:
        return sae0, dict(delta=0.0, cal_l0=target_l0)
    s = copy.copy(sae0)
    E = sae0.E                                   # [d, m]
    en = E.norm(dim=0, keepdim=True).clamp_min(1e-12)
    ue, uw = E / en, sae0.W.t()                  # W rows already unit norm
    v = (1 - beta) * ue + beta * uw
    v = v / v.norm(dim=0, keepdim=True).clamp_min(1e-12)
    if VARIANT == "norm":
        s.E = (v * en).contiguous()
    else:
        Zc = Xstat - sae0.b_dec          # sink-filtered generic tokens
        ze, zv = Zc @ E, Zc @ v
        sc = ze.std(0) / zv.std(0).clamp_min(1e-12)
        s.E = (v * sc[None, :]).contiguous()
        s.c = sae0.c + ze.mean(0) - sc * zv.mean(0)
        del Zc, ze, zv
    theta = base_theta(sae0)
    P = s.pre(Xcal)
    th = theta if not torch.is_tensor(theta) else theta[None, :]
    Q = torch.where(P > 0, P - th, torch.full_like(P, -float("inf")))
    kth = int(round(target_l0 * len(Xcal)))
    flat = Q.flatten()
    vals = flat.topk(kth + 1).values
    delta = float((vals[kth - 1] + vals[kth]) / 2)       # fires: Q > delta  -> exactly kth entries
    if sae0.kind == "threshold":
        s.thr = float(theta + delta)
    elif sae0.kind == "jumprelu":
        s.thr = (theta + delta).float()
    else:   # ReLU: the offset is a global bias shift, f = relu(pre - delta)
        s.c = s.c - delta
    cal_l0 = float((s.encode(Xcal) > 0).sum(1).float().mean())
    return s, dict(delta=delta, cal_l0=cal_l0)


@torch.no_grad()
def recon(sae, X, bs=1024):
    se, l0 = 0.0, 0.0
    tv = float((X - X.mean(0)).pow(2).sum())
    for i in range(0, len(X), bs):
        f = sae.encode(X[i:i + bs]); xh = f @ sae.W + sae.b_dec
        se += float((X[i:i + bs] - xh).pow(2).sum()); l0 += float((f > 0).sum())
    return dict(l0=l0 / len(X), fve=1 - se / tv)


@torch.no_grad()
def _nnls(F, X, W, b, steps=60):
    """non-negative least squares of the frozen decoder restricted to the support of F (FISTA, per-token step 1/L)."""
    S = F > 0
    k = max(1, int(S.sum(1).max()))
    v_, idx = (F + S.float() * 1e-9).topk(k, dim=1)
    m = v_ > 0
    WS = W[idx] * m[..., None]
    G = WS @ WS.transpose(1, 2)
    h = (WS @ (X - b)[:, :, None])[..., 0]
    Lp = torch.linalg.eigvalsh(G)[:, -1].clamp_min(1e-6)
    a = v_ * m; y = a.clone(); t = 1.0
    for _ in range(steps):
        g = (G @ y[:, :, None])[..., 0] - h
        a_new = torch.relu(y - g / Lp[:, None]) * m
        t_new = (1 + (1 + 4 * t * t) ** .5) / 2
        y = a_new + (t - 1) / t_new * (a_new - a); a, t = a_new, t_new
    out = torch.zeros_like(F); out.scatter_(1, idx, a * m)
    return out


@torch.no_grad()
def refit_all(F, X, W, b, budget=2e7):
    """support = latents the (re-aligned) encoder fires; magnitudes = NNLS on the frozen decoder. Chunked by support size."""
    kk = (F > 0).sum(1); order = kk.argsort(); out = torch.zeros_like(F); i = 0
    while i < len(order):
        k0 = max(1, int(kk[order[i]]))
        j = min(len(order), i + max(1, int(budget // (k0 * max(k0, 64)))))
        kmax = max(1, int(kk[order[j - 1]]))
        j = min(len(order), i + max(1, int(budget // (kmax * max(kmax, 64)))))
        sel = order[i:j]
        out[sel] = _nnls(F[sel], X[sel], W, b)
        i = j
    return out


@torch.no_grad()
def encode_refit(sae, X, bs=1024):
    return torch.cat([refit_all(sae.encode(X[i:i + bs]), X[i:i + bs], sae.W, sae.b_dec) for i in range(0, len(X), bs)])


@torch.no_grad()
def encode_sparse_refit(sae, X, bs=512):
    import scipy.sparse as sps
    rows, cols, vals = [], [], []
    for i in range(0, len(X), bs):
        f = encode_refit(sae, X[i:i + bs], bs)
        nz = f.nonzero()
        rows.append((nz[:, 0] + i).numpy()); cols.append(nz[:, 1].numpy()); vals.append(f[nz[:, 0], nz[:, 1]].numpy())
    return sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(X), sae.m))


def recon_F(F, X, sae):
    tv = float((X - X.mean(0)).pow(2).sum())
    return dict(l0=float((F > 0).sum(1).float().mean()), fve=1 - float((X - F @ sae.W - sae.b_dec).pow(2).sum()) / tv)


def abs_eval(A_ab, Xab, yab, probe_W, classes, evald, split, sae, base_full=None):
    """SAEBench absorption / full absorption + main-latent selectivity on absorption prompts (csr A_ab)."""
    from experiments.confirm_channels import word_absorption
    per, full_mask, main_fire_own = {}, np.zeros(A_ab.shape[0], bool), np.zeros(A_ab.shape[0], bool)
    for c in evald:
        if not split.get(c):
            continue
        ci = classes.index(c)
        idx = np.nonzero(yab == ci)[0]
        if len(idx) == 0:
            continue
        p = probe_W[ci] / probe_W[ci].norm()
        cos = sae.W @ p
        A = torch.from_numpy(A_ab[idx].toarray())
        app = Xab[torch.from_numpy(idx)] @ p
        afs, fulls = [], []
        for r in range(len(idx)):
            af, full, _ = word_absorption(A[r], cos, float(app[r]), split[c])
            afs.append(af); fulls.append(full)
        full_mask[idx] = fulls
        mf = np.asarray((A_ab[:, split[c]] > 0).sum(1)).ravel() > 0       # main fires, all prompts
        main_fire_own[idx] = mf[idx]
        pos = yab == ci; neg = ~pos
        tp, fp, fn = int((mf & pos).sum()), int((mf & neg).sum()), int((~mf & pos).sum())
        per[c] = dict(absorption=float(np.mean(afs)), full_rate=float(np.mean(fulls)), n=len(idx),
                      tpr=tp / max(1, tp + fn), fpr=fp / max(1, int(neg.sum())), precision=tp / (tp + fp) if tp + fp else float("nan"),
                      f1=2 * tp / max(1, 2 * tp + fp + fn))
    mean = lambda k: float(np.nanmean([v[k] for v in per.values()]))
    out = dict(absorption=mean("absorption"), full_absorption=mean("full_rate"), n_classes=len(per),
               main_tpr=mean("tpr"), main_fpr=mean("fpr"), main_f1=mean("f1"), main_precision=mean("precision"), per_class=per)
    if base_full is not None and base_full.sum():
        out["restore_main_on_base_full"] = float(main_fire_own[base_full].mean())
        out["still_full_on_base_full"] = float(full_mask[base_full].mean())
        out["n_base_full"] = int(base_full.sum())
    return out, full_mask


def geometry(sae, mains):
    En = sae.E / sae.E.norm(dim=0, keepdim=True).clamp_min(1e-12)
    cos_all = (En * sae.W.t()).sum(0)
    mains = sorted(set(mains))
    return dict(median_cos_e_w_all=float(cos_all.median()), mean_cos_e_w_all=float(cos_all.mean()),
                median_cos_e_w_mains=float(cos_all[mains].median()) if mains else None)


def run_letter(model, p2, P, Xe, R, w, a):
    from saebench_constants import LETTERS, MIN_GT_PROBE_F1
    t0 = time.time(); key = f"{2 ** w}/{a}"
    sae0 = p2.load_sae(w, a)
    Xcal, Xfve, Xstat, Xfve_raw, n_sink = split_generic(Xe)
    base_l0 = float((sae0.encode(Xcal) > 0).sum(1).float().mean())
    split_fixed = R["checkpoints"][key]["split"]
    letters = [L for L in LETTERS if P["f1_probe"][L] > MIN_GT_PROBE_F1]
    yab = P["yte"][P["ab_idx"]].numpy()
    tr_idx = np.sort(np.random.default_rng(0).choice(len(P["Xtr"]), min(N_TR_RED, len(P["Xtr"])), replace=False))
    te_idx = np.sort(np.random.default_rng(1).choice(len(P["Xte"]), min(N_TE_RED, len(P["Xte"])), replace=False))
    Xtr, ytr = P["Xtr"][torch.from_numpy(tr_idx)], P["ytr"][torch.from_numpy(tr_idx)]
    Xte, yte = P["Xte"][torch.from_numpy(te_idx)], P["yte"][torch.from_numpy(te_idx)]
    res = dict(model=model, width=2 ** w, arch=a, variant=VARIANT, base_cal_l0=base_l0,
               geometry=geometry(sae0, [j for L in letters for j in split_fixed.get(L, [])]), betas={})
    base_full = base_full_r = None
    for beta in BETAS:
        tb = time.time()
        sae, cal = realign(sae0, beta, Xcal, base_l0, Xstat)
        rs = recon(sae, Xfve); rs_raw = recon(sae, Xfve_raw)
        A_ab = p2.encode_sparse(sae, P["Xab"])
        fixed, fmask = abs_eval(A_ab, P["Xab"], yab, P["probe_W"], list(LETTERS), letters, split_fixed, sae, base_full)
        if beta == 0.0:
            base_full = fmask
        A_tr = p2.encode_sparse(sae, Xtr); A_te = p2.encode_sparse(sae, Xte)
        split_red, _ = p2.split_features(A_tr, A_te, ytr, yte, sae.m); del A_tr, A_te
        red, _ = abs_eval(A_ab, P["Xab"], yab, P["probe_W"], list(LETTERS), letters, split_red, sae, base_full)
        res["betas"][str(beta)] = dict(calibration=cal, l0=rs["l0"], fve=rs["fve"], fve_raw=rs_raw["fve"], n_sink_tokens_excluded=n_sink, l0_rel_err=abs(rs["l0"] - base_l0) / base_l0,
                                       l0_absorption_prompts=float(np.diff(A_ab.indptr).mean()), fixed=fixed, rediscovered=red,
                                       split_rediscovered=split_red, seconds=time.time() - tb)
        print(f"  {model} {key} beta={beta:.2f} L0 {rs['l0']:.1f} (base {base_l0:.1f}) FVE {rs['fve']:.3f} | fixed abs {fixed['absorption']:.3f} "
              f"full {fixed['full_absorption']:.3f} F1 {fixed['main_f1']:.3f} TPR {fixed['main_tpr']:.3f} FPR {fixed['main_fpr']:.4f} "
              f"restore {fixed.get('restore_main_on_base_full', float('nan')):.3f} | red abs {red['absorption']:.3f} full {red['full_absorption']:.3f} "
              f"F1 {red['main_f1']:.3f} | {time.time() - tb:.0f}s", flush=True)
        if beta in REFIT_BETAS:
            tr_ = time.time()
            rr = recon_F(encode_refit(sae, Xfve), Xfve, sae)
            A_abr = encode_sparse_refit(sae, P["Xab"])
            fixr, fmr = abs_eval(A_abr, P["Xab"], yab, P["probe_W"], list(LETTERS), letters, split_fixed, sae, base_full_r)
            if beta == 0.0:
                base_full_r = fmr
            A_tr = encode_sparse_refit(sae, Xtr); A_te = encode_sparse_refit(sae, Xte)
            split_rr, _ = p2.split_features(A_tr, A_te, ytr, yte, sae.m); del A_tr, A_te
            redr, _ = abs_eval(A_abr, P["Xab"], yab, P["probe_W"], list(LETTERS), letters, split_rr, sae, base_full_r)
            res["betas"][str(beta)]["refit"] = dict(l0=rr["l0"], fve=rr["fve"], fixed=fixr, rediscovered=redr,
                                                    l0_absorption_prompts=float(np.diff(A_abr.indptr).mean()), split_rediscovered=split_rr,
                                                    seconds=time.time() - tr_)
            print(f"  {model} {key} beta={beta:.2f} REFIT L0 {rr['l0']:.1f} FVE {rr['fve']:.3f} | fixed abs {fixr['absorption']:.3f} full {fixr['full_absorption']:.3f} "
                  f"F1 {fixr['main_f1']:.3f} FPR {fixr['main_fpr']:.4f} restore {fixr.get('restore_main_on_base_full', float('nan')):.3f} | red abs {redr['absorption']:.3f} "
                  f"full {redr['full_absorption']:.3f} | {time.time() - tr_:.0f}s", flush=True)
        if sae is not sae0:
            del sae
    res["p2_channels"] = {k: R["checkpoints"][key]["channels"].get(k) for k in ("share_C1", "share_C2", "share_C3", "chance_explained", "n_full")}
    res["seconds"] = time.time() - t0
    return res


def run_semantic(model, p2, D, Xe, Rs, w, a):
    import v3_semantic_hierarchy as sh
    from saebench_constants import MIN_GT_PROBE_F1
    t0 = time.time(); key = f"{2 ** w}/{a}"
    sae0 = p2.load_sae(w, a)
    Xcal, Xfve, Xstat, Xfve_raw, n_sink = split_generic(Xe)
    base_l0 = float((sae0.encode(Xcal) > 0).sum(1).float().mean())
    cats = D["cats"]; evald = [c for c in cats if D["f1_probe"][c] > MIN_GT_PROBE_F1]
    split_fixed = Rs["checkpoints"][key]["split"]
    yab = D["yte"][D["ab_idx"]].numpy()
    res = dict(model=model, width=2 ** w, arch=a, base_cal_l0=base_l0, betas={})
    base_full = None
    for beta in BETAS_SEM:
        tb = time.time()
        sae, cal = realign(sae0, beta, Xcal, base_l0, Xstat)
        rs = recon(sae, Xfve); rs_raw = recon(sae, Xfve_raw)
        A_ab = p2.encode_sparse(sae, D["Xab"])
        fixed, fmask = abs_eval(A_ab, D["Xab"], yab, D["probe_W"], cats, evald, split_fixed, sae, base_full)
        if beta == 0.0:
            base_full = fmask
        A_tr = p2.encode_sparse(sae, D["Xtr"]); A_te = p2.encode_sparse(sae, D["Xte"])
        split_red, _ = sh.split_features(A_tr, A_te, D["ytr"], D["yte"], sae.m, cats); del A_tr, A_te
        red, _ = abs_eval(A_ab, D["Xab"], yab, D["probe_W"], cats, evald, split_red, sae, base_full)
        res["betas"][str(beta)] = dict(calibration=cal, l0=rs["l0"], fve=rs["fve"], fve_raw=rs_raw["fve"], n_sink_tokens_excluded=n_sink, l0_rel_err=abs(rs["l0"] - base_l0) / base_l0,
                                       fixed=fixed, rediscovered=red, split_rediscovered=split_red, seconds=time.time() - tb)
        print(f"  SEM {model} {key} beta={beta:.2f} L0 {rs['l0']:.1f} FVE {rs['fve']:.3f} | fixed abs {fixed['absorption']:.3f} full {fixed['full_absorption']:.3f} "
              f"F1 {fixed['main_f1']:.3f} FPR {fixed['main_fpr']:.4f} restore {fixed.get('restore_main_on_base_full', float('nan')):.3f} | "
              f"red abs {red['absorption']:.3f} full {red['full_absorption']:.3f} F1 {red['main_f1']:.3f} | {time.time() - tb:.0f}s", flush=True)
    res["seconds"] = time.time() - t0
    return res


def worker(job):
    import v3_common as cw
    sem = job.startswith("semantic_")
    model = job.split("_")[-1]
    p2 = cw.setup(model)
    p2.KSP_BATCH = KSP_BATCH_RED
    P, Xe, R = cw.load_data(model)
    outp = os.path.join(cw.ROOT, f"results/v4_encoder_realignment_{job}{'' if VARIANT == 'moment' else '_' + VARIANT}.json")
    out = json.load(open(outp)) if os.path.exists(outp) else {}
    only = os.environ.get("ONLY")
    if sem:
        import v3_semantic_hierarchy as sh
        D = sh.build_data(model, cw.ROOT)
        Rs = json.load(open(os.path.join(cw.ROOT, f"results/v3_semantic_hierarchy_{model}.json")))
        del P
    for w, a in (CKPTS_SEM if sem else CKPTS)[model]:
        key = f"{2 ** w}/{a}"
        if key in out or (only and key not in only.split(",")):
            continue
        out[key] = run_semantic(model, p2, D, Xe, Rs, w, a) if sem else run_letter(model, p2, P, Xe, R, w, a)
        json.dump(out, open(outp, "w"))


def analyze():
    import v3_common as cw
    from scipy import stats
    res = dict(first_letter={}, semantic={}, aggregate={})
    for job in ("pythia", "gemma", "semantic_pythia", "semantic_gemma"):
        f = os.path.join(cw.ROOT, f"results/v4_encoder_realignment_{job}.json")
        if not os.path.exists(f):
            continue
        tgt = res["semantic"] if job.startswith("semantic") else res["first_letter"]
        for k, v in json.load(open(f)).items():
            tgt[f"{job.split('_')[-1]}/{k}"] = v
    for name, D in (("first_letter", res["first_letter"]), ("semantic", res["semantic"])):
        for g in ("pythia", "gemma", "all"):
            ks = [k for k in D if g == "all" or k.startswith(g + "/")]
            if not ks:
                continue
            A = dict(n_checkpoints=len(ks))
            for beta in [b for b in map(str, BETAS) if all(b in D[k]["betas"] for k in ks)]:
                if beta == "0.0":
                    continue
                d = {}
                for sp in ("fixed", "rediscovered"):
                    dfull = [D[k]["betas"][beta][sp]["full_absorption"] - D[k]["betas"]["0.0"][sp]["full_absorption"] for k in ks]
                    dabs = [D[k]["betas"][beta][sp]["absorption"] - D[k]["betas"]["0.0"][sp]["absorption"] for k in ks]
                    df1 = [D[k]["betas"][beta][sp]["main_f1"] - D[k]["betas"]["0.0"][sp]["main_f1"] for k in ks]
                    d[sp] = dict(delta_full=cw.mean_ci(dfull), delta_abs=cw.mean_ci(dabs), delta_main_f1=cw.mean_ci(df1),
                                 n_full_down=int(sum(x < 0 for x in dfull)), n_full_up=int(sum(x > 0 for x in dfull)),
                                 wilcoxon_p_full=float(stats.wilcoxon(dfull).pvalue) if len(ks) >= 6 and any(dfull) else None)
                d["delta_fve"] = cw.mean_ci([D[k]["betas"][beta]["fve"] - D[k]["betas"]["0.0"]["fve"] for k in ks])
                d["max_l0_rel_err"] = float(max(D[k]["betas"][beta]["l0_rel_err"] for k in ks))
                d["restore_main_on_base_full"] = cw.mean_ci([D[k]["betas"][beta]["fixed"].get("restore_main_on_base_full") for k in ks])
                d["delta_main_fpr"] = cw.mean_ci([D[k]["betas"][beta]["fixed"]["main_fpr"] - D[k]["betas"]["0.0"]["fixed"]["main_fpr"] for k in ks])
                A[beta] = d
            res["aggregate"][f"{name}/{g}"] = A
    json.dump(res, open(os.path.join(cw.ROOT, "results/v4_encoder_realignment.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] != "analyze":
        worker(sys.argv[1]); sys.exit()
    if len(sys.argv) == 1:
        for j in ("pythia", "gemma", "semantic_pythia", "semantic_gemma"):
            subprocess.run([sys.executable, __file__, j], check=True)
    analyze()

"""Ground-truth evaluation, including the feature-matching sensitivity audit (Phase 6)."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _absorption(act, zon, parents, children, match):
    absorb, recall0 = [], []
    for p, ch in zip(parents, children):
        lp = match[p]
        child_on = zon[:, ch].any(1)
        m1 = zon[:, p] & child_on
        m0 = zon[:, p] & ~child_on
        if m1.any():
            absorb.append(1 - act[m1, lp].float().mean().item())
        if m0.any():
            recall0.append(act[m0, lp].float().mean().item())
    return absorb, recall0


@torch.no_grad()
def matchings(sae, data, f, z):
    """Return dict name -> (N,) latent index per GT feature."""
    Wn = sae.W_dec.detach() / sae.W_dec.detach().norm(dim=1, keepdim=True)
    f, z = f.detach(), z.detach()
    S = (data.D @ Wn.t()).numpy()                         # (N, m) cosine
    out = {"maxcos": S.argmax(1)}
    ri, ci = linear_sum_assignment(-S)                    # N <= m: every GT gets a unique latent
    hung = np.full(S.shape[0], -1); hung[ri] = ci
    out["hungarian"] = hung
    fz = f.numpy(); zz = z.numpy()
    fz = fz - fz.mean(0); zz = zz - zz.mean(0)
    num = zz.T @ fz
    den = np.sqrt((zz ** 2).sum(0))[:, None] * np.sqrt((fz ** 2).sum(0))[None, :] + 1e-12
    corr = num / den
    out["actcorr"] = corr.argmax(1)
    return out, S, corr


@torch.no_grad()
def evaluate(sae, data, x, z, full=True):
    xh, f = sae(x)
    fvu = ((xh - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum()).item()
    l0 = (f > 0).float().sum(-1).mean().item()
    dead = ((f > 0).float().sum(0) == 0).float().mean().item()
    Wn = sae.W_dec / sae.W_dec.norm(dim=1, keepdim=True)
    S = data.D @ Wn.t()
    best_cos, match = S.max(1)
    act, zon = f > 0, z > 0
    absorb, recall0 = _absorption(act, zon, data.parents, data.children, match)
    contamination, pc_cos, states = [], [], []
    for p, ch in zip(data.parents, data.children):
        for c in ch:
            contamination.append((Wn[match[c]] @ data.D[p]).abs().item())
            pc_cos.append((Wn[match[c]] @ Wn[match[p]]).item())
    for a in absorb:
        states.append(0 if a <= 0.05 else (2 if a >= 0.95 else 1))
    # co-activation of matched parent/child latents on child samples
    coact = []
    for p, ch in zip(data.parents, data.children):
        for c in ch:
            mc = zon[:, c]
            if mc.any():
                coact.append((act[mc, match[p]] & act[mc, match[c]]).float().mean().item())
    pair_cos, pair_rho_err = [], []
    for a, b in data.pairs:
        pair_cos += [best_cos[a].item(), best_cos[b].item()]
        pair_rho_err.append(abs((Wn[match[a]] @ Wn[match[b]]).item() - (data.D[a] @ data.D[b]).item()))
    fam = data.parents + [c for ch in data.children for c in ch]
    res = dict(
        fvu=fvu, l0=l0, dead=dead, mmcs=best_cos.mean().item(),
        recovered=(best_cos > 0.9).float().mean().item(),
        absorption=float(np.mean(absorb)), parent_recall_nochild=float(np.mean(recall0)),
        child_contamination=float(np.mean(contamination)), parent_child_cos=float(np.mean(pc_cos)),
        coact_parent_child=float(np.mean(coact)),
        frac_faithful=float(np.mean([s == 0 for s in states])),
        frac_partial=float(np.mean([s == 1 for s in states])),
        frac_full=float(np.mean([s == 2 for s in states])),
        family_mmcs=best_cos[fam].mean().item(), pair_mmcs=float(np.mean(pair_cos)),
        pair_rho_err=float(np.mean(pair_rho_err)), indep_mmcs=best_cos[data.indep].mean().item(),
    )
    if full:
        M, Snp, corr = matchings(sae, data, f, z)
        famidx = np.array(fam)
        for name, mt in M.items():
            ab, _ = _absorption(act, zon, data.parents, data.children, torch.as_tensor(mt))
            res[f"abs_{name}"] = float(np.mean(ab))
            fm = mt[famidx]
            res[f"unique_{name}"] = int(len(set(fm.tolist())))                 # distinct latents over 48 family features
            res[f"collide_{name}"] = int(len(fm) - len(set(fm.tolist())))
            res[f"cos_{name}"] = float(Snp[np.arange(len(mt)), mt].mean())
        # parent matched to the same latent as one of its children (max-cos)
        mc = M["maxcos"]
        res["parent_child_collision"] = int(sum(mc[p] in set(mc[ch].tolist()) for p, ch in zip(data.parents, data.children)))
        res["agree_maxcos_hungarian"] = float((M["maxcos"][famidx] == M["hungarian"][famidx]).mean())
        res["agree_maxcos_actcorr"] = float((M["maxcos"][famidx] == M["actcorr"][famidx]).mean())
    return res

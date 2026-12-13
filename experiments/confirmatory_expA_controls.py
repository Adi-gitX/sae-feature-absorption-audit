"""Confirmatory Experiment A: decoder surgery with specificity controls, joint-training stability and full
permutation-invariant evaluation (synthetic benchmark, run_v2 hyperparameters: N=128 GT features in d=64, m=128,
k=5, 2500 steps, lambda_CoDI=1.0, seeds 0-14). Re-uses the exact trained SAEs of evergreen_surgery.py (same seeds,
same RNG streams via evergreen_common.train).

Surgery 1 (BatchTopK; project a direction out of each matched child decoder row, w_c <- unit(w_c - (w_c.u)u)):
  sham        no edit
  latent      u = matched parent latent's decoder row
  gt          u = ground-truth parent direction d_p
  wrongparent u = decoder row of the parent latent of ANOTHER family whose |w_c.u'| is closest to |w_c.u_latent|
  randmatched u = random unit vector with |w_c.u| == |w_c.u_latent| exactly (u = cos*w_c + sin*v, v random _|_ w_c)
Surgery 2 (CoDI; inject w_c <- unit(w_c + alpha u), alpha in ALPHAS):
  latent      u = matched parent latent (original surgery)
  wrongparent u = parent latent of another (random) family
  random      u = random unit vector
Every edited SAE is scored immediately, after encoder-only adaptation (decoder frozen, 500 steps) and, for
surgery 1, after JOINT encoder+decoder adaptation (500 steps, same lr, decoder renormalised each step).
Each score contains, for three matchings (fixed pre-surgery maxcos; re-matched maxcos; re-matched 1-to-1 Hungarian):
firing absorption, child-detection F1, parent-detection F1 and child contamination |cos(w_c, d_p)|; plus FVU and
projection absorption."""
import sys, os, json, time, copy
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
import multiprocessing as mp
from scipy.optimize import linear_sum_assignment
from experiments.evergreen_common import (train, eval_set, maxcos_match, pair_edits, project_out, inject, abs_fixed,
                                          adapt_encoder, paired, summ, unit, LAM_CODI)

SEEDS = list(range(15))
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
ADAPT_STEPS = 500
ADAPT_LR = 1e-3


def with_decoder(sae, W):
    s = copy.deepcopy(sae)
    s.W_dec.data.copy_(W)
    return s


def adapt_joint(sae, data, seed, steps=ADAPT_STEPS, lr=ADAPT_LR, batch=1024):
    """Unfrozen joint encoder+decoder adaptation, reconstruction (+AuxK) only, decoder renormalised every step.
    Same data stream as adapt_encoder (common random numbers across variants)."""
    sae.ortho = 0.0
    g = torch.Generator().manual_seed(50_000 + seed)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    for _ in range(steps):
        x, _ = data.sample(batch, g)
        loss, _ = sae.loss(x)
        opt.zero_grad(); loss.backward(); opt.step()
        sae.normalize_decoder()
    return sae


def f1(pred, true):
    tp = float((pred & true).sum()); fp = float((pred & ~true).sum()); fn = float((~pred & true).sum())
    return 2 * tp / max(1e-9, 2 * tp + fp + fn)


@torch.no_grad()
def full_eval(sae, data, x, z, match_fixed):
    base = abs_fixed(sae, data, x, z, match_fixed)          # absorption (fixed), fvu, proj_absorption (fixed)
    _, f = sae(x)
    act, zon = f > 0, z > 0
    Wn = sae.W_dec / sae.W_dec.norm(dim=1, keepdim=True)
    S = (data.D @ Wn.t()).numpy()
    ri, ci = linear_sum_assignment(-S); hung = np.full(S.shape[0], -1); hung[ri] = ci
    M = dict(fixed=np.asarray(match_fixed), maxcos=S.argmax(1), hungarian=hung)
    out = dict(fvu=base["fvu"], proj_absorption_fixed=base["proj_absorption"])
    fam = data.parents + [c for ch in data.children for c in ch]
    for name, mt in M.items():
        ab, cf1, pf1, con = [], [], [], []
        for p, ch in zip(data.parents, data.children):
            lp = int(mt[p])
            m1 = zon[:, p] & zon[:, ch].any(1)
            if m1.any():
                ab.append(1 - act[m1, lp].float().mean().item())
            pf1.append(f1(act[:, lp], zon[:, p]))
            for c in ch:
                lc = int(mt[c])
                cf1.append(f1(act[:, lc], zon[:, c]))
                con.append(abs(float(Wn[lc] @ data.D[p])))
        out[name] = dict(absorption=float(np.mean(ab)), child_f1=float(np.mean(cf1)), parent_f1=float(np.mean(pf1)),
                         child_contamination=float(np.mean(con)),
                         n_unique_family_latents=int(len(set(int(mt[i]) for i in fam))))
    return out


def score(sae, data, x, z, match, seed, joint=False):
    res = dict(immediate=full_eval(sae, data, x, z, match))
    s2 = adapt_encoder(copy.deepcopy(sae), data, seed, steps=ADAPT_STEPS, lr=ADAPT_LR)
    res["adapted_enc"] = full_eval(s2, data, x, z, match)
    if joint:
        s3 = adapt_joint(copy.deepcopy(sae), data, seed)
        res["adapted_joint"] = full_eval(s3, data, x, z, match)
    return res


@torch.no_grad()
def control_edits(data, match, W_dec, kind, gen):
    """Edits for the specificity controls, aligned 1:1 with pair_edits(..., 'latent')."""
    lat, skipped = pair_edits(data, match, W_dec, "latent")
    Wn = W_dec / W_dec.norm(dim=1, keepdim=True)
    parent_lat = {int(match[p]) for p in data.parents}
    out, coss = [], []
    for lc, u in lat:
        u = unit(u); wc = Wn[lc]; target = float(wc @ u)
        lp_true = int(torch.argmax(Wn @ u))
        if kind == "wrongparent":
            cands = [l for l in parent_lat if l != lp_true and l != lc]
            diffs = [abs(abs(float(wc @ Wn[l])) - abs(target)) for l in cands]
            u2 = Wn[cands[int(np.argmin(diffs))]].clone()
        elif kind == "wrongparent_random":
            cands = [l for l in parent_lat if l != lp_true and l != lc]
            u2 = Wn[cands[int(torch.randint(len(cands), (1,), generator=gen))]].clone()
        elif kind == "randmatched":
            v = torch.randn(wc.numel(), generator=gen); v = unit(v - (v @ wc) * wc)
            c = max(-1.0, min(1.0, target)); u2 = c * wc + (1 - c * c) ** 0.5 * v
        elif kind == "random":
            u2 = unit(torch.randn(wc.numel(), generator=gen))
        else:
            raise ValueError(kind)
        out.append((lc, u2)); coss.append((abs(target), abs(float(wc @ unit(u2)))))
    return out, skipped, coss


def job(seed):
    torch.set_num_threads(1)
    t0 = time.time()
    btk, data, _ = train("BatchTopK", seed)
    codi, _, _ = train("CoDI", seed, ortho=LAM_CODI)
    x, z = eval_set(data, seed)
    gen = torch.Generator().manual_seed(90_000 + seed)
    res = dict(seed=seed)
    # ---------------- surgery 1
    mt = maxcos_match(btk, data); Wd = btk.W_dec.detach()
    s1 = dict(sham=score(btk, data, x, z, mt, seed, joint=True))
    for which in ["latent", "gt"]:
        edits, skipped = pair_edits(data, mt, Wd, which)
        s1[which] = score(with_decoder(btk, project_out(Wd, edits)), data, x, z, mt, seed, joint=True)
        s1[which]["n_edits"], s1[which]["n_skipped_collisions"] = len(edits), skipped
    for kind in ["wrongparent", "randmatched"]:
        edits, skipped, coss = control_edits(data, mt, Wd, kind, gen)
        s1[kind] = score(with_decoder(btk, project_out(Wd, edits)), data, x, z, mt, seed, joint=True)
        s1[kind]["n_edits"] = len(edits)
        s1[kind]["abs_cos_target_vs_control"] = [float(np.mean([a for a, _ in coss])), float(np.mean([b for _, b in coss]))]
    res["surgery1_btk"] = s1
    # ---------------- surgery 2
    mc = maxcos_match(codi, data); Wc = codi.W_dec.detach()
    e_lat, skipped = pair_edits(data, mc, Wc, "latent")
    e_wp, _, _ = control_edits(data, mc, Wc, "wrongparent_random", gen)
    e_rd, _, _ = control_edits(data, mc, Wc, "random", gen)
    s2 = {}
    for name, edits in [("latent", e_lat), ("wrongparent", e_wp), ("random", e_rd)]:
        s2[name] = {str(al): score(with_decoder(codi, inject(Wc, edits, al)), data, x, z, mc, seed) for al in ALPHAS}
    res["surgery2_codi"] = dict(variants=s2, n_edits=len(e_lat), n_skipped_collisions=skipped)
    res["seconds"] = time.time() - t0
    print(f"seed {seed} done {res['seconds']:.0f}s", flush=True)
    return res


METRICS = [("fixed", "absorption"), ("maxcos", "absorption"), ("hungarian", "absorption"), ("hungarian", "child_f1"),
           ("hungarian", "parent_f1"), ("hungarian", "child_contamination"), ("maxcos", "child_contamination"), ("fvu", None)]


def val(sc, mtc):
    a, b = mtc
    return sc[a] if b is None else sc[a][b]


def mname(mtc):
    return mtc[0] if mtc[1] is None else f"{mtc[1]}@{mtc[0]}"


def analyze(runs):
    S = sorted(runs, key=lambda r: r["seed"])
    get = lambda f: np.array([f(r) for r in S], float)
    out = dict(n_seeds=len(S))
    s1 = {}
    V1 = ["sham", "latent", "gt", "wrongparent", "randmatched"]
    for v in V1:
        s1[v] = {ph: {mname(mt): summ(get(lambda r: val(r["surgery1_btk"][v][ph], mt))) for mt in METRICS}
                 for ph in ["immediate", "adapted_enc", "adapted_joint"]}
    for v in V1[1:]:
        for ph in ["adapted_enc", "adapted_joint", "immediate"]:
            s1[f"{v}_minus_sham_{ph}"] = {mname(mt): paired(get(lambda r: val(r["surgery1_btk"][v][ph], mt)),
                                                            get(lambda r: val(r["surgery1_btk"]["sham"][ph], mt))) for mt in METRICS}
    # specificity: true-parent edit vs matched controls
    for v in ["latent", "gt"]:
        for c in ["wrongparent", "randmatched"]:
            for ph in ["adapted_enc", "adapted_joint"]:
                s1[f"{v}_minus_{c}_{ph}"] = {mname(mt): paired(get(lambda r: val(r["surgery1_btk"][v][ph], mt)),
                                                               get(lambda r: val(r["surgery1_btk"][c][ph], mt))) for mt in METRICS}
    s1["control_cos_match"] = {c: [float(np.mean([r["surgery1_btk"][c]["abs_cos_target_vs_control"][i] for r in S])) for i in (0, 1)]
                               for c in ["wrongparent", "randmatched"]}
    out["surgery1_btk"] = s1
    s2 = {}
    for name in ["latent", "wrongparent", "random"]:
        d = {}
        for al in ALPHAS:
            a = str(al)
            d[a] = {ph: {mname(mt): summ(get(lambda r: val(r["surgery2_codi"]["variants"][name][a][ph], mt))) for mt in METRICS}
                    for ph in ["immediate", "adapted_enc"]}
            d[a]["minus_alpha0_adapted_enc"] = {mname(mt): paired(get(lambda r: val(r["surgery2_codi"]["variants"][name][a]["adapted_enc"], mt)),
                                                                  get(lambda r: val(r["surgery2_codi"]["variants"][name]["0.0"]["adapted_enc"], mt))) for mt in METRICS}
        from scipy import stats
        for mt in [("fixed", "absorption"), ("maxcos", "absorption"), ("hungarian", "absorption")]:
            rhos = [float(stats.spearmanr(ALPHAS, [val(r["surgery2_codi"]["variants"][name][str(al)]["adapted_enc"], mt) for al in ALPHAS]).statistic) for r in S]
            d[f"spearman_alpha_{mname(mt)}"] = dict(mean=float(np.nanmean(rhos)), frac_positive=float(np.mean(np.array(rhos) > 0)))
        s2[name] = d
    for c in ["wrongparent", "random"]:
        s2[f"latent_minus_{c}_alpha0.7_adapted_enc"] = {mname(mt): paired(get(lambda r: val(r["surgery2_codi"]["variants"]["latent"]["0.7"]["adapted_enc"], mt)),
                                                                          get(lambda r: val(r["surgery2_codi"]["variants"][c]["0.7"]["adapted_enc"], mt))) for mt in METRICS}
    out["surgery2_codi"] = s2
    return out


if __name__ == "__main__":
    t0 = time.time()
    procs = int(os.environ.get("PROCS", 8))
    with mp.get_context("fork").Pool(procs) as pool:
        runs = pool.map(job, SEEDS, chunksize=1)
    out = dict(config=dict(seeds=SEEDS, alphas=ALPHAS, adapt_steps=ADAPT_STEPS, adapt_lr=ADAPT_LR, lam_codi=LAM_CODI,
                           m=128, N=128, d=64, k=5, steps=2500), summary=analyze(runs), runs=runs, seconds=time.time() - t0)
    json.dump(out, open("results/confirmatory_expA_controls.json", "w"), indent=1)
    print("A-controls done", round(time.time() - t0), flush=True)

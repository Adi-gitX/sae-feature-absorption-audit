"""Experiment A: direct decoder surgery and per-pair predictive test (synthetic benchmark, run_v2 hyperparameters:
m=128, k=5, 2500 steps, batch 1024, lr 3e-3, lambda_CoDI=1.0, test seeds 0-14).

Surgery 1 (BatchTopK): project the matched parent direction out of each matched child decoder row, w_c <- normalize(
  w_c - (w_c.u)u), with u = the parent LATENT's decoder row ("latent") or the ground-truth parent direction ("gt").
Surgery 2 (CoDI): inject the parent latent's decoder row, w_c <- normalize(w_c + alpha u), alpha in ALPHAS.
Each edited SAE is scored (a) immediately and (b) after encoder-only adaptation (decoder frozen, 500 steps, same data
stream for every variant). A 'sham' variant (no edit + identical adaptation) is the control for (b).
Matching is fixed to the pre-surgery max-cosine matching. Firing absorption is an encoder-side quantity, so (a) leaves
it unchanged by construction; the decoder-side projection absorption is also reported.
Per-pair test: Spearman between BatchTopK per-pair predictors and the per-pair absorption reduction BTK -> CoDI."""
import sys, os, json, time, copy
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
import multiprocessing as mp
from experiments.evergreen_common import (train, eval_set, extra_metrics, maxcos_match, pair_edits, project_out,
                                          inject, abs_fixed, adapt_encoder, per_pair_absorption, paired, summ,
                                          cluster_spearman, LAM_CODI)
from src.saes import cofire_ratio

SEEDS = list(range(15))
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
ADAPT_STEPS = 500


def with_decoder(sae, W):
    s = copy.deepcopy(sae)
    s.W_dec.data.copy_(W)
    return s


def score(sae, data, x, z, match, seed):
    imm = abs_fixed(sae, data, x, z, match)
    s2 = adapt_encoder(copy.deepcopy(sae), data, seed, steps=ADAPT_STEPS)
    ad = abs_fixed(s2, data, x, z, match)
    return dict(immediate=imm, adapted=ad)


@torch.no_grad()
def pair_predictors(sae, data, x):
    Wn = sae.W_dec / sae.W_dec.norm(dim=1, keepdim=True)
    mt = maxcos_match(sae, data)
    r_ema = sae.r()
    _, f = sae(x)
    a = (f > 0).float()
    r_ex = cofire_ratio(a.mean(0), a.t() @ a / a.shape[0])
    out = dict(cos=[], contam=[], r_ema=[], r_exact=[], collision=[])
    for p, ch in zip(data.parents, data.children):
        for c in ch:
            lp, lc = int(mt[p]), int(mt[c])
            out["cos"].append(abs(float(Wn[lc] @ Wn[lp])))
            out["contam"].append(abs(float(Wn[lc] @ data.D[p])))
            out["r_ema"].append(float(r_ema[lp, lc]))
            out["r_exact"].append(float(r_ex[lp, lc]))
            out["collision"].append(lp == lc)
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def job(seed):
    torch.set_num_threads(1)
    t0 = time.time()
    btk, data, _ = train("BatchTopK", seed)
    codi, _, _ = train("CoDI", seed, ortho=LAM_CODI)
    x, z = eval_set(data, seed)
    res = dict(seed=seed, base=dict(BatchTopK=extra_metrics(btk, data, x, z), CoDI=extra_metrics(codi, data, x, z)))
    # ---- surgery 1: BatchTopK, project parent direction out of child decoders
    mt = maxcos_match(btk, data)
    s1 = dict(sham=score(btk, data, x, z, mt, seed))
    for which in ["latent", "gt"]:
        edits, skipped = pair_edits(data, mt, btk.W_dec.detach(), which)
        W = project_out(btk.W_dec.detach(), edits)
        s1[which] = score(with_decoder(btk, W), data, x, z, mt, seed)
        s1[which]["n_edits"], s1[which]["n_skipped_collisions"] = len(edits), skipped
    res["surgery1_btk"] = s1
    # ---- surgery 2: CoDI, inject parent latent direction
    mc = maxcos_match(codi, data)
    edits, skipped = pair_edits(data, mc, codi.W_dec.detach(), "latent")
    s2 = {}
    for al in ALPHAS:
        W = inject(codi.W_dec.detach(), edits, al)
        s2[str(al)] = score(with_decoder(codi, W), data, x, z, mc, seed)
    res["surgery2_codi"] = dict(alphas=s2, n_edits=len(edits), n_skipped_collisions=skipped)
    # ---- per-pair
    pb = per_pair_absorption(btk, data, x, z)
    pc = per_pair_absorption(codi, data, x, z)
    pred = pair_predictors(btk, data, x)
    res["pairs"] = dict(abs_btk=pb.tolist(), abs_codi=pc.tolist(), **{k: v.tolist() for k, v in pred.items()})
    res["seconds"] = time.time() - t0
    print(f"seed {seed} done {res['seconds']:.0f}s", flush=True)
    return res


def analyze(runs):
    S = sorted(runs, key=lambda r: r["seed"])
    get = lambda f: np.array([f(r) for r in S])
    out = dict(n_seeds=len(S))
    out["base"] = {m: {k: summ(get(lambda r: r["base"][m][k])) for k in ["absorption", "fvu", "child_contamination", "r_pc_ema", "r_pc_exact", "frac_full"]}
                   for m in ["BatchTopK", "CoDI"]}
    # surgery 1
    s1 = {}
    for v in ["sham", "latent", "gt"]:
        s1[v] = {ph: {k: summ(get(lambda r: r["surgery1_btk"][v][ph][k])) for k in ["absorption", "fvu", "proj_absorption"]}
                 for ph in ["immediate", "adapted"]}
    for v in ["latent", "gt"]:
        s1[f"{v}_minus_sham_adapted"] = {k: paired(get(lambda r: r["surgery1_btk"][v]["adapted"][k]), get(lambda r: r["surgery1_btk"]["sham"]["adapted"][k]))
                                        for k in ["absorption", "fvu", "proj_absorption"]}
        s1[f"{v}_minus_unedited_immediate"] = {k: paired(get(lambda r: r["surgery1_btk"][v]["immediate"][k]), get(lambda r: r["surgery1_btk"]["sham"]["immediate"][k]))
                                              for k in ["absorption", "fvu", "proj_absorption"]}
        s1[f"{v}_n_skipped_collisions_total"] = int(get(lambda r: r["surgery1_btk"][v]["n_skipped_collisions"]).sum())
    out["surgery1_btk"] = s1
    # surgery 2
    s2 = {}
    for al in ALPHAS:
        a = str(al)
        s2[a] = {ph: {k: summ(get(lambda r: r["surgery2_codi"]["alphas"][a][ph][k])) for k in ["absorption", "fvu", "proj_absorption"]}
                 for ph in ["immediate", "adapted"]}
        s2[a]["minus_alpha0_adapted"] = {k: paired(get(lambda r: r["surgery2_codi"]["alphas"][a]["adapted"][k]), get(lambda r: r["surgery2_codi"]["alphas"]["0.0"]["adapted"][k]))
                                         for k in ["absorption", "fvu"]}
    # monotonicity of adapted absorption in alpha, per seed
    mono = []
    for r in S:
        v = [r["surgery2_codi"]["alphas"][str(al)]["adapted"]["absorption"] for al in ALPHAS]
        mono.append(dict(seed=r["seed"], strictly_increasing=bool(all(b > a for a, b in zip(v, v[1:]))),
                         spearman_alpha=float(__import__("scipy").stats.spearmanr(ALPHAS, v).statistic)))
    s2["per_seed_monotonicity"] = dict(frac_strictly_increasing=float(np.mean([m["strictly_increasing"] for m in mono])),
                                       mean_spearman_alpha=float(np.mean([m["spearman_alpha"] for m in mono])), detail=mono)
    s2["n_skipped_collisions_total"] = int(get(lambda r: r["surgery2_codi"]["n_skipped_collisions"]).sum())
    out["surgery2_codi"] = s2
    # per-pair predictive test
    red = [np.array(r["pairs"]["abs_btk"]) - np.array(r["pairs"]["abs_codi"]) for r in S]
    nocol = [~np.array(r["pairs"]["collision"], dtype=bool) for r in S]
    P = {}
    preds = {"r_ema*|cos|": lambda r: np.array(r["pairs"]["r_ema"]) * np.array(r["pairs"]["cos"]),
             "r_exact*|cos|": lambda r: np.array(r["pairs"]["r_exact"]) * np.array(r["pairs"]["cos"]),
             "|cos(w_p,w_c)|": lambda r: np.array(r["pairs"]["cos"]),
             "contamination |cos(w_c,d_p)|": lambda r: np.array(r["pairs"]["contam"]),
             "r_ema": lambda r: np.array(r["pairs"]["r_ema"]),
             "baseline per-pair absorption (BTK)": lambda r: np.array(r["pairs"]["abs_btk"])}
    for name, f in preds.items():
        xs = [f(r) for r in S]
        P[name] = dict(all_pairs=cluster_spearman(xs, red),
                       no_collisions=cluster_spearman([x[k] for x, k in zip(xs, nocol)], [y[k] for y, k in zip(red, nocol)]))
    out["per_pair"] = dict(target="per-pair absorption reduction (BTK - CoDI)", spearman=P,
                           mean_reduction=summ([np.nanmean(x) for x in red]),
                           frac_collision_pairs=float(np.mean(np.concatenate([~k for k in nocol]))))
    return out


if __name__ == "__main__":
    t0 = time.time()
    procs = int(os.environ.get("PROCS", 8))
    with mp.get_context("fork").Pool(procs) as pool:
        runs = pool.map(job, SEEDS, chunksize=1)
    out = dict(config=dict(seeds=SEEDS, alphas=ALPHAS, adapt_steps=ADAPT_STEPS, lam_codi=LAM_CODI, m=128, k=5, steps=2500),
               summary=analyze(runs), runs=runs, seconds=time.time() - t0)
    json.dump(out, open("results/evergreen_surgery.json", "w"), indent=1)
    print("A done", round(time.time() - t0), flush=True)

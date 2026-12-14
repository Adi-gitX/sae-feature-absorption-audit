"""Experiment B: the self-blinding mechanism.

Stage 'b1'  (synthetic, 15 seeds): train BatchTopK / CoDI / UniDI_matched / UniDI (lambda=1.0) from two controlled
            absorbed initialisations of an oracle dictionary (latent i <-> ground-truth feature i, m = N = 128):
              partial: child decoders w_c = normalize(d_c + 0.5 d_p); parent encoder e_p = d_p - BETA_PARTIAL * sum_c d_c
                       (parent latent still fires on part of the child inputs, r_pc > 0)
              full:    child decoders w_c = normalize(d_c + d_p);     parent encoder e_p = d_p - BETA_FULL * sum_c d_c
                       (parent latent suppressed whenever a child is present, r_pc ~ 0, absorption > 0.7)
            -> results/evergreen_self_blinding.json
Stage 'pythia' (B3): r_ij diagnostic on the re-trained Phase-4 Pythia-160M SAEs (experiments/evergreen_pythia_train.py)
            -> results/evergreen_pythia_rij.json
Usage: python experiments/evergreen_self_blinding.py {b1|pythia}"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
import numpy as np
import torch
import multiprocessing as mp
from experiments.evergreen_common import (train, make_data, eval_set, extra_metrics, unit, matched_rpc, paired, summ,
                                          LAM_CODI)
from src.saes import cofire_ratio
from src.metrics import _absorption

SEEDS = list(range(15))
_SEL = json.load(open(os.path.join(ROOT, "results/v2_tuning.json")))["selected"]
# lambdas: CoDI and its controls at CoDI's selected value; OrtSAE / C2R at their own validation-selected values
ARMS = {"BatchTopK": None, "CoDI": LAM_CODI, "UniDI_matched": LAM_CODI, "UniDI": LAM_CODI,
        "OrtSAE": _SEL["OrtSAE"], "C2R": _SEL["C2R"], "Matryoshka": None}
INIT = {"partial": dict(t=0.5, beta=float(os.environ.get("BETA_PARTIAL", 0.5))),
        "full": dict(t=1.0, beta=float(os.environ.get("BETA_FULL", 4.0)))}
LOG_STEPS = [0, 25, 50, 100, 200, 400, 800, 1600, 2499]


def absorbed_init(kind, seed):
    t, beta = INIT[kind]["t"], INIT[kind]["beta"]

    def fn(sae, data):
        assert sae.m == data.cfg.n_features, "oracle init needs m == N"
        D = data.D
        W, E = D.clone(), D.clone()
        for p, ch in zip(data.parents, data.children):
            for c in ch:
                W[c] = unit(D[c] + t * D[p])
            E[p] = D[p] - beta * D[ch].sum(0)
        with torch.no_grad():
            sae.W_dec.copy_(W); sae.W_enc.copy_(E.t()); sae.b_enc.zero_(); sae.b_dec.zero_()
            x, _ = data.sample(1024, torch.Generator().manual_seed(60_000 + seed))
            sae.encode(x, train=True)        # calibrate the BatchTopK inference threshold (n_updates stays 0)
    return fn


@torch.no_grad()
def state(sae, data, x, z):
    """Absorption (max-cos matching, paper metric) and with the identity matching of the oracle init, r_pc exact
    (inference masks on x), r_pc EMA (penalty's view), FVU, contamination, full-absorption fraction."""
    e = evaluate_light(sae, data, x, z)
    _, f = sae(x)
    act, zon = f > 0, z > 0
    ident = torch.arange(data.cfg.n_features)
    ab_id, _ = _absorption(act, zon, data.parents, data.children, ident)
    a = act.float()
    r_ex = cofire_ratio(a.mean(0), a.t() @ a / a.shape[0])
    r_id = float(np.mean([float(r_ex[p, c]) for p, ch in zip(data.parents, data.children) for c in ch]))
    e.update(absorption_identity=float(np.mean(ab_id)), r_pc_exact_identity=r_id,
             r_pc_ema_identity=float(np.mean([float(sae.r()[p, c]) for p, ch in zip(data.parents, data.children) for c in ch]))
             if int(sae.n_updates) > 0 else float("nan"))
    return e


def evaluate_light(sae, data, x, z):
    e = extra_metrics(sae, data, x, z)
    keep = ["absorption", "fvu", "child_contamination", "parent_child_cos", "frac_full", "frac_partial", "frac_faithful",
            "r_pc_exact", "r_pc_ema", "dead", "pair_rho_err", "pc_geom_err", "l0"]
    out = {k: e[k] for k in keep}
    if int(sae.n_updates) == 0:
        out["r_pc_ema"] = float("nan")
    return out


def b1_job(j):
    torch.set_num_threads(1)
    seed, kind, arm = j["seed"], j["init"], j["arm"]
    data = make_data(seed)
    x_tr, z_tr = data.sample(8192, torch.Generator().manual_seed(40_000 + seed))
    sae, data, info = train(arm, seed, ortho=ARMS[arm], data=data, init_fn=absorbed_init(kind, seed), log_steps=LOG_STEPS,
                            log_fn=lambda s, d, step: state(s, d, x_tr, z_tr))
    x, z = eval_set(data, seed)
    res = dict(seed=seed, init=kind, arm=arm, ortho=ARMS[arm], final=state(sae, data, x, z), traj=info["traj"],
               train_seconds=info["train_seconds"])
    print(f"{kind:7s} {arm:14s} s{seed:<2d} abs {info['traj'][0]['absorption']:.3f}->{res['final']['absorption']:.3f} "
          f"r_pc {info['traj'][0]['r_pc_exact']:.3f}->{res['final']['r_pc_exact']:.3f} fvu {res['final']['fvu']:.4f}", flush=True)
    return res


def b1_analyze(runs):
    out = {}
    for kind in INIT:
        R = {a: sorted([r for r in runs if r["init"] == kind and r["arm"] == a], key=lambda r: r["seed"]) for a in ARMS}
        K = {}
        for a in ARMS:
            K[a] = {"initial_" + k: summ([r["traj"][0][k] for r in R[a]]) for k in ["absorption", "absorption_identity", "r_pc_exact", "r_pc_exact_identity", "fvu", "frac_full", "child_contamination"]}
            K[a].update({"final_" + k: summ([r["final"][k] for r in R[a]]) for k in ["absorption", "absorption_identity", "r_pc_exact", "r_pc_ema", "fvu", "frac_full", "child_contamination", "dead"]})
            K[a]["final_minus_initial_absorption"] = paired([r["final"]["absorption"] for r in R[a]], [r["traj"][0]["absorption"] for r in R[a]])
            K[a]["mean_traj"] = [dict(step=R[a][0]["traj"][i]["step"], **{k: float(np.nanmean([r["traj"][i][k] for r in R[a]]))
                                  for k in ["absorption", "r_pc_exact", "r_pc_ema", "fvu", "child_contamination"]}) for i in range(len(R[a][0]["traj"]))]
        contr = {}
        for a, b in [(x, "BatchTopK") for x in ARMS if x != "BatchTopK"] + [("CoDI", "UniDI_matched"), ("CoDI", "UniDI"), ("CoDI", "OrtSAE"), ("CoDI", "C2R"), ("CoDI", "Matryoshka")]:
            contr[f"{a}-{b}"] = {k: paired([r["final"][k] for r in R[a]], [r["final"][k] for r in R[b]]) for k in ["absorption", "fvu", "frac_full"]}
        K["contrasts_final"] = contr
        out[kind] = K
    # interaction: does CoDI's rescue (BTK - CoDI) shrink from partial to full init, relative to UniDI_matched's?
    def gain(kind, a):
        Rb = {r["seed"]: r for r in runs if r["init"] == kind and r["arm"] == "BatchTopK"}
        Ra = {r["seed"]: r for r in runs if r["init"] == kind and r["arm"] == a}
        return np.array([Rb[s]["final"]["absorption"] - Ra[s]["final"]["absorption"] for s in SEEDS])
    out["interaction"] = {a: dict(gain_partial=summ(gain("partial", a)), gain_full=summ(gain("full", a)),
                                  full_minus_partial=paired(gain("full", a), gain("partial", a))) for a in ARMS if a != "BatchTopK"}
    out["interaction"]["CoDI_vs_UniDI_matched_difference_in_differences"] = paired(
        gain("full", "CoDI") - gain("partial", "CoDI"), gain("full", "UniDI_matched") - gain("partial", "UniDI_matched"))
    return out


# ============================================================================================ Pythia (B3)
def pythia():
    sys.path.insert(0, os.path.join(ROOT, "phase4"))
    from fast_sae import FastSAE
    try:
        from absorption import encode_raw, evaluate_absorption
        import absorption as AB
    except ImportError:  # the SAEBench adapter is not included (README.md, "SAEBench adapter")
        from saebench_constants import ADAPTER_MISSING
        raise RuntimeError(ADAPTER_MISSING) from None
    from saebench_constants import LETTERS, MIN_GT_PROBE_F1
    from scipy import stats
    torch.set_num_threads(8)
    C = os.path.join(ROOT, "phase4_cache"); CK = os.path.join(ROOT, "evergreen_ckpt")
    meta = json.load(open(f"{C}/meta.json")); s = meta["scale"]
    P = torch.load(f"{C}/probe_data.pt")
    E = np.load(f"{C}/eval_acts.npy", mmap_mode="r")
    Xe = torch.from_numpy(np.asarray(E[:100_000], dtype=np.float32))
    stored = {(r["base_method"], r["seed"]): r for r in json.load(open(f"{ROOT}/results/phase4_pythia.json"))["runs"]}
    summ_train = {(r["base_method"], r["seed"]): r for r in json.load(open(f"{CK}/train_summary.json"))["runs"]}
    lam = json.load(open(f"{CK}/train_summary.json"))["lambda_codi"]

    # instrumented copy of word_absorption that also returns the absorbing latents
    def word_abs_ids(sae_acts, cos_sims, app, main_ids):
        af, full = AB.word_absorption(sae_acts, cos_sims, app, main_ids)
        proj = sae_acts * cos_sims
        mask = torch.ones(proj.numel(), dtype=torch.bool); mask[main_ids] = False
        mask &= cos_sims >= AB.AF_COS; mask &= proj > 0
        idx = mask.nonzero().flatten()
        top = idx[proj[idx].topk(min(AB.MAXABS, idx.numel())).indices] if idx.numel() else idx
        top_full = int(proj.topk(1).indices[0])
        return af, full, top.tolist(), top_full

    def masks(sae, X, train_mode):
        out = []
        for i in range(0, len(X), 1024):
            out.append(sae.encode(X[i:i + 1024] * s, train=train_mode) > 0)
        return torch.cat(out)

    def r_of(A, i, j):
        A = A.float()
        pi, pj = A[:, i].mean(), A[:, j].mean()
        cij = (A[:, i] * A[:, j]).mean()
        pm = min(float(pi), float(pj))
        return float(cij / pm) if pm > 0 else float("nan"), float(pi), float(pj)

    results = []
    for seed in [0, 1, 2, 3, 4]:
        for meth in ["BatchTopK", "CoDI"]:
            path = f"{CK}/pythia_{meth}_s{seed}.pt"
            if not os.path.exists(path):
                continue
            sae = FastSAE(768, 2048, kind="batchtopk", k=32, ortho=lam if meth == "CoDI" else 0.0,
                          ortho_mode="codi" if meth == "CoDI" else "none")
            sae.load_state_dict(torch.load(path)); sae.eval()
            t0 = time.time()
            ev = evaluate_absorption(sae, s, P)          # identical call to Phase 4 (seed 42 probe training)
            # recompute split features exactly as evaluate_absorption does is internal; recover them via per-letter
            # num_split_feats is stored but not ids -> re-run the k-sparse selection with the same code path:
            split = split_features(sae, s, P)
            Wn = sae.W_dec.detach() / sae.W_dec.detach().norm(dim=1, keepdim=True)
            A_ab = encode_raw(sae, P["Xab"], s)
            yab = P["yte"][P["ab_idx"]]
            M_pile_inf = masks(sae, Xe, False); M_pile_tr = masks(sae, Xe, True)
            M_ab_inf = A_ab > 0
            r_ema = sae.r()
            pairs = []
            for li, L in enumerate(LETTERS):
                if P["f1_probe"][L] <= MIN_GT_PROBE_F1:
                    continue
                pdir = P["probe_W"][li] / P["probe_W"][li].norm()
                cos = torch.nn.functional.cosine_similarity(pdir[None], Wn, dim=-1)
                for r in (yab == li).nonzero().flatten().tolist():
                    app = float(P["Xab"][r] @ pdir)
                    af, full, absorbers, top_full = word_abs_ids(A_ab[r], cos, app, split[L])
                    if af <= 0 and not full:
                        continue
                    kind = "full" if full else ("partial" if 0 < af < 1 else "af=1(not full)")
                    abs_ids = [top_full] if full else absorbers
                    for mi in split[L]:
                        for ai in abs_ids:
                            pairs.append(dict(letter=L, prompt=r, kind=kind, af=af, main=mi, absorber=ai))
            # unique (main, absorber, kind) pairs -> co-firing rates
            uniq = {}
            for p_ in pairs:
                uniq.setdefault((p_["main"], p_["absorber"], p_["kind"]), []).append(p_)
            rows = []
            for (mi, ai, kind), lst in uniq.items():
                r_pile_inf, pm, pa = r_of(M_pile_inf, mi, ai)
                r_pile_tr, _, _ = r_of(M_pile_tr, mi, ai)
                r_ab, pm_ab, pa_ab = r_of(M_ab_inf, mi, ai)
                rows.append(dict(main=mi, absorber=ai, kind=kind, n_prompts=len(lst), letters=sorted({q["letter"] for q in lst}),
                                 r_pile_inference=r_pile_inf, r_pile_trainmasks=r_pile_tr, r_prompts=r_ab, r_ema=float(r_ema[mi, ai]),
                                 p_main_pile=pm, p_abs_pile=pa, p_main_prompts=pm_ab, p_abs_prompts=pa_ab,
                                 cos_main_abs=float(Wn[mi] @ Wn[ai])))
            def strat(kind, key):
                v = [x[key] for x in rows if x["kind"] == kind and np.isfinite(x[key])]
                w = [x["n_prompts"] for x in rows if x["kind"] == kind and np.isfinite(x[key])]
                if not v:
                    return None
                return dict(n_pairs=len(v), mean=float(np.mean(v)), median=float(np.median(v)),
                            prompt_weighted_mean=float(np.average(v, weights=w)), frac_below_0p05=float(np.mean(np.array(v) < 0.05)),
                            frac_zero=float(np.mean(np.array(v) == 0)))
            strata = {kind: {key: strat(kind, key) for key in ["r_pile_inference", "r_pile_trainmasks", "r_prompts", "r_ema", "cos_main_abs"]}
                      for kind in ["partial", "full", "af=1(not full)"]}
            # background: r over all live pairs (reference distribution)
            A = M_pile_tr.float(); pf = A.mean(0); Cx = A.t() @ A / A.shape[0]
            r_exact = cofire_ratio(pf, Cx)
            live = pf > 0
            off = ~torch.eye(2048, dtype=torch.bool)
            msk = off & live[:, None] & live[None, :]
            re_, rx_ = r_ema[msk].numpy(), r_exact[msk].numpy()
            sub = np.random.default_rng(0).choice(len(re_), size=min(400_000, len(re_)), replace=False)
            nz = rx_ > 0
            est = dict(n_live_latents=int(live.sum()), n_pairs=int(msk.sum()),
                       pearson_all=float(np.corrcoef(re_, rx_)[0, 1]),
                       spearman_all_subsample400k=float(stats.spearmanr(re_[sub], rx_[sub]).statistic),
                       pearson_exact_gt0=float(np.corrcoef(re_[nz], rx_[nz])[0, 1]),
                       spearman_exact_gt0=float(stats.spearmanr(re_[nz], rx_[nz]).statistic) if nz.sum() < 2_000_000 else None,
                       mae_all=float(np.abs(re_ - rx_).mean()), frac_exact_zero=float((rx_ == 0).mean()),
                       frac_ema_zero=float((re_ == 0).mean()), mean_exact=float(rx_.mean()), mean_ema=float(re_.mean()),
                       note="exact r from training-mode (BatchTopK, batch 1024) masks on 100k held-out Pile tokens; EMA r = sae.r() at end of training")
            st = stored.get((meth, seed), {})
            row = dict(method=meth, seed=seed, lambda_codi=lam if meth == "CoDI" else 0.0,
                       reproduction=dict(absorption_now=ev["absorption"], absorption_phase4=st.get("absorption"),
                                         full_now=ev["full_absorption"], full_phase4=st.get("full_absorption"),
                                         fvu_retrain=summ_train.get((meth, seed), {}).get("fvu"), fvu_phase4=st.get("fvu")),
                       n_absorbing_pairs=len(rows), strata=strata, background_r_mean_trainmasks=float(r_exact[msk].mean()),
                       ema_estimator=est, pairs=rows, per_letter=ev["per_letter"], seconds=time.time() - t0)
            print(meth, seed, "abs", round(ev["absorption"], 4), "(phase4", st.get("absorption"), ")",
                  {k: (v["r_pile_trainmasks"] or {}).get("mean") if v["r_pile_trainmasks"] else None for k, v in strata.items()},
                  "EMA pearson", round(est["pearson_all"], 3), flush=True)
            results.append(row)
    # pooled summary over seeds
    pooled = {}
    for meth in ["BatchTopK", "CoDI"]:
        R = [r for r in results if r["method"] == meth]
        pooled[meth] = {}
        for kind in ["partial", "full"]:
            for key in ["r_pile_inference", "r_pile_trainmasks", "r_prompts", "r_ema"]:
                v = [x[key] for r in R for x in r["pairs"] if x["kind"] == kind and np.isfinite(x[key])]
                pooled[meth][f"{kind}|{key}"] = dict(n=len(v), mean=float(np.mean(v)) if v else None, median=float(np.median(v)) if v else None,
                                                     frac_below_0p05=float(np.mean(np.array(v) < 0.05)) if v else None)
        pooled[meth]["ema_pearson_all_mean"] = float(np.mean([r["ema_estimator"]["pearson_all"] for r in R])) if R else None
        pooled[meth]["ema_spearman_all_mean"] = float(np.mean([r["ema_estimator"]["spearman_all_subsample400k"] for r in R])) if R else None
        pooled[meth]["ema_pearson_exact_gt0_mean"] = float(np.mean([r["ema_estimator"]["pearson_exact_gt0"] for r in R])) if R else None
    json.dump(dict(description="SAEBench absorbing (main split feature, absorbing latent) pairs on Pythia-160M L8: co-firing ratio "
                               "r = P(both fire)/min(P(main),P(absorber)) on held-out Pile tokens and on the first-letter absorption "
                               "prompts, stratified by full vs partial absorption; EMA r_ij estimator accuracy at m=2048, k=32.",
                   pooled=pooled, runs=results), open(f"{ROOT}/results/evergreen_pythia_rij.json", "w"), indent=1, default=float)


def split_features(sae, scale, P, seed=42):
    """Same k-sparse split-feature selection as the dense absorption evaluation of the SAEBench adapter (same seed, same code)."""
    sys.path.insert(0, os.path.join(ROOT, "phase4"))
    try:
        from absorption import encode_raw
        from saebench_port import train_multi_probe
    except ImportError:  # the SAEBench adapter is not included (README.md, "SAEBench adapter")
        from saebench_constants import ADAPTER_MISSING
        raise RuntimeError(ADAPTER_MISSING) from None
    from saebench_constants import LETTERS, F1_JUMP_THRESHOLD, MAX_K, KSP_L1, KSP_BATCH, KSP_EPOCHS
    from sklearn import metrics
    from sklearn.linear_model import LogisticRegression
    torch.manual_seed(seed)
    m = sae.W_dec.shape[0]
    A_tr = encode_raw(sae, P["Xtr"], scale); A_te = encode_raw(sae, P["Xte"], scale)
    ytr, yte = P["ytr"], P["yte"]
    with torch.enable_grad():
        l1 = train_multi_probe(A_tr, torch.nn.functional.one_hot(ytr, 26), num_probes=26, batch_size=KSP_BATCH,
                               num_epochs=KSP_EPOCHS, lr=0.01, end_lr=1e-5, weight_decay=1e-6,
                               extra_loss_fn=lambda p, _x, _y: KSP_L1 * p.weights.abs().sum(dim=-1).mean(), probe_dim=m)
    Wl1 = l1.weights.detach(); ytr_np, yte_np = ytr.numpy(), yte.numpy()
    split = {}
    for li, L in enumerate(LETTERS):
        prev, best = -100, []
        for k in range(1, MAX_K + 1):
            ids = Wl1[li].topk(k).indices
            sk = LogisticRegression(max_iter=500, class_weight="balanced").fit(A_tr[:, ids].numpy(), (ytr_np == li).astype(np.int64))
            f1 = metrics.f1_score(yte_np == li, A_te[:, ids].numpy() @ sk.coef_[0] + sk.intercept_[0] > 0.0)
            if f1 > prev + F1_JUMP_THRESHOLD:
                prev, best = f1, ids.tolist()
            else:
                break
        split[L] = best
    return split


if __name__ == "__main__":
    stage = sys.argv[1]
    t0 = time.time()
    if stage == "b1":
        jobs = [dict(seed=s, init=k, arm=a) for k in INIT for a in ARMS for s in SEEDS]
        with mp.get_context("fork").Pool(int(os.environ.get("PROCS", 8))) as pool:
            runs = pool.map(b1_job, jobs, chunksize=1)
        json.dump(dict(config=dict(seeds=SEEDS, arms=ARMS, init=INIT, log_steps=LOG_STEPS, m=128, k=5, steps=2500),
                       summary=b1_analyze(runs), runs=runs, seconds=time.time() - t0),
                  open(f"{ROOT}/results/evergreen_self_blinding.json", "w"), indent=1)
        print("B1 done", round(time.time() - t0), flush=True)
    elif stage == "pythia":
        pythia()
        print("B3 done", round(time.time() - t0), flush=True)

"""Evergreen autopsy (zero training): geometric diagnostic of SAEBench full/partial absorption pairs on the saved
Pythia-160M L8 BatchTopK / CoDI checkpoints. Reads only saved checkpoints + phase4_cache; writes results/evergreen_autopsy_v2.json."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "phase4")); sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import numpy as np, torch
import multiprocessing as mp

def one(job):
    torch.set_num_threads(1)
    from fast_sae import FastSAE
    try:
        import absorption as AB
        from absorption import encode_raw
    except ImportError:  # the SAEBench adapter is not included (README.md, "SAEBench adapter")
        from saebench_constants import ADAPTER_MISSING
        raise RuntimeError(ADAPTER_MISSING) from None
    from saebench_constants import LETTERS, MIN_GT_PROBE_F1
    from evergreen_self_blinding import split_features
    meth, seed = job
    C = os.path.join(ROOT, "phase4_cache"); CK = os.path.join(ROOT, "evergreen_ckpt")
    s = json.load(open(f"{C}/meta.json"))["scale"]; P = torch.load(f"{C}/probe_data.pt")
    lam = json.load(open(f"{CK}/train_summary.json"))["lambda_codi"]
    sae = FastSAE(768, 2048, kind="batchtopk", k=32, ortho=lam if meth == "CoDI" else 0.0, ortho_mode="codi" if meth == "CoDI" else "none")
    sae.load_state_dict(torch.load(f"{CK}/pythia_{meth}_s{seed}.pt")); sae.eval()
    with torch.no_grad():
        split = split_features(sae, s, P)
        Wd = sae.W_dec.detach(); Wn = Wd / Wd.norm(dim=1, keepdim=True)
        We = sae.W_enc.detach().t()                      # [m,d] encoder rows
        Wen = We / We.norm(dim=1, keepdim=True)
        thr = float(sae.threshold)
        Xab = P["Xab"]; yab = P["yte"][P["ab_idx"]]
        A = encode_raw(sae, Xab, s)                      # raw units
        pre = (Xab * s - sae.b_dec.detach()) @ sae.W_enc.detach() + sae.b_enc.detach()   # scaled units, pre-ReLU
        xhat = (A * s) @ Wd + sae.b_dec.detach()          # scaled units
        valid = [li for li, L in enumerate(LETTERS) if P["f1_probe"][L] > MIN_GT_PROBE_F1]
        pd = {li: P["probe_W"][li] / P["probe_W"][li].norm() for li in valid}
        cosP = {li: torch.nn.functional.cosine_similarity(pd[li][None], Wn, dim=-1) for li in valid}
        rows = []
        rng = np.random.default_rng(0)
        for li in valid:
            L = LETTERS[li]; mains = split[L]
            if not mains: continue
            for r in (yab == li).nonzero().flatten().tolist():
                app = float(Xab[r] @ pd[li])
                af, full = AB.word_absorption(A[r], cosP[li], app, mains)
                proj = A[r] * cosP[li]; ab = int(proj.topk(1).indices[0])
                if not full:   # exclude main latents (as SAEBench does for absorbing latents)
                    pj = proj.clone(); pj[mains] = -1e9; ab = int(pj.topk(1).indices[0])
                silent = all(float(A[r][i]) < 1e-8 for i in mains)
                kind = "full" if full else ("partial" if 0 < af < 1 else ("af1" if af >= 1 else "none"))
                # wrong-letter-probe null for the 'full' criterion (true main ids, other letter's probe)
                lj = int(rng.choice([v for v in valid if v != li])); app_w = float(Xab[r] @ pd[lj])
                _, full_w = AB.word_absorption(A[r], cosP[lj], app_w, mains)
                mfirst = mains[int(np.argmax([float(pre[r, i]) for i in mains]))]
                x = Xab[r] * s; ph = xhat[r]
                perm_full = None
                if silent:
                    pf = 0
                    for _ in range(20):
                        cp = cosP[li][torch.from_numpy(rng.permutation(2048))]
                        pf += AB.word_absorption(A[r], cp, app, mains)[1]
                    perm_full = pf / 20.0
                rows.append(dict(perm_full=perm_full,
                    L=L, kind=kind, af=af, silent=silent, full_wrong=bool(full_w), n_main=len(mains),
                    n_main_fire=sum(float(A[r][i]) > 1e-8 for i in mains), app=app,
                    app_hat=float(ph @ pd[li]) / s if False else float((ph / s) @ pd[li]),
                    main_cos_p=[float(cosP[li][i]) for i in mains], abs_id=ab, abs_act=float(A[r][ab]), abs_cos_p=float(cosP[li][ab]),
                    abs_proj_frac=float(proj[ab]) / app if app > 0 else float("nan"),
                    cos_w_mm=[float(Wn[i] @ Wn[ab]) for i in mains], cos_e_mm=[float(Wen[i] @ Wen[ab]) for i in mains],
                    cos_e_main_w_abs=[float(Wen[i] @ Wn[ab]) for i in mains], cos_e_abs_w_main=[float(Wen[ab] @ Wn[i]) for i in mains],
                    cos_e_main_p=[float(Wen[i] @ pd[li]) for i in mains], cos_e_abs_p=float(Wen[ab] @ pd[li]),
                    main_pre=[float(pre[r, i]) for i in mains], abs_pre=float(pre[r, ab]), thr=thr,
                    # pre-activation of best main as rank among all latents on this token
                    main_rank=int((pre[r] > pre[r, mfirst]).sum()), abs_rank=int((pre[r] > pre[r, ab]).sum()),
                    xnorm=float(x.norm())))
        nullc = {LETTERS[li]: [float(cosP[li].std()), float((cosP[li] >= 0.025).float().mean()), float((cosP[li] >= 0.1).float().mean())] for li in valid}
        mainstats = {LETTERS[li]: dict(ids=split[LETTERS[li]], cosp=[float(cosP[li][i]) for i in split[LETTERS[li]]],
                                       ecosp=[float(Wen[i] @ pd[li]) for i in split[LETTERS[li]]]) for li in valid}
        offd = (Wn @ Wn.t()).abs(); offd.fill_diagonal_(0)
        gstat = dict(mean_abs_cos_all=float(offd.sum() / (2048 * 2047)), mean_max_abs_cos=float(offd.max(1).values.mean()),
                     thr=thr, null_abs_cos=float(np.sqrt(2 / np.pi) / np.sqrt(768)))
    return dict(method=meth, seed=seed, rows=rows, null_probe=nullc, mains=mainstats, g=gstat)

if __name__ == "__main__":
    t0 = time.time()
    jobs = [(m, sd) for m in ["BatchTopK", "CoDI"] for sd in range(5)]
    with mp.get_context("fork").Pool(5) as pool:
        out = pool.map(one, jobs, chunksize=1)
    json.dump(out, open(os.path.join(ROOT, "results/evergreen_autopsy.json"), "w"))
    print("done", round(time.time() - t0), "s")

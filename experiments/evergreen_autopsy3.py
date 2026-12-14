"""Autopsy part 3: exact additive decomposition of main-latent pre-activation:
 pre_main = e.(x-b_dec) + b_enc = sum_j f_j (e.w_j) [active latents] + e.(x - xhat) [residual] + b_enc."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "phase4")); sys.path.insert(0, ROOT)
import numpy as np, torch, multiprocessing as mp
D = json.load(open(os.path.join(ROOT, "results/evergreen_autopsy.json")))
def one(d):
    torch.set_num_threads(1)
    from fast_sae import FastSAE
    try:
        import absorption as AB
        from absorption import encode_raw
    except ImportError:  # the SAEBench adapter is not included (README.md, "SAEBench adapter")
        from saebench_constants import ADAPTER_MISSING
        raise RuntimeError(ADAPTER_MISSING) from None
    from saebench_constants import LETTERS
    meth, seed = d["method"], d["seed"]
    C = os.path.join(ROOT, "phase4_cache"); CK = os.path.join(ROOT, "evergreen_ckpt")
    s = json.load(open(f"{C}/meta.json"))["scale"]; P = torch.load(f"{C}/probe_data.pt")
    lam = json.load(open(f"{CK}/train_summary.json"))["lambda_codi"]
    sae = FastSAE(768, 2048, kind="batchtopk", k=32, ortho=lam if meth == "CoDI" else 0.0, ortho_mode="codi" if meth == "CoDI" else "none")
    sae.load_state_dict(torch.load(f"{CK}/pythia_{meth}_s{seed}.pt")); sae.eval(); out = []
    with torch.no_grad():
        Wd = sae.W_dec.detach(); Wn = Wd / Wd.norm(dim=1, keepdim=True); We = sae.W_enc.detach().t(); bd = sae.b_dec.detach(); be = sae.b_enc.detach()
        Xab = P["Xab"]; yab = P["yte"][P["ab_idx"]]; A = encode_raw(sae, Xab, s); XS = Xab * s; F = A * s
        pre = (XS - bd) @ We.t() + be; xhat = F @ Wd + bd
        for L, info in d["mains"].items():
            li = LETTERS.index(L); mains = info["ids"]
            if not mains: continue
            p = P["probe_W"][li] / P["probe_W"][li].norm(); cosP = torch.nn.functional.cosine_similarity(p[None], Wn, dim=-1)
            for r in (yab == li).nonzero().flatten().tolist():
                af, full = AB.word_absorption(A[r], cosP, float(Xab[r] @ p), mains)
                proj = A[r] * cosP; ab = int(proj.topk(1).indices[0])
                mi = mains[int(np.argmax([float(pre[r, i]) for i in mains]))]
                e = We[mi]; g = e @ Wd.t()             # e.w_j (unnormalised W_dec rows; decoder rows are unit-norm after training)
                contrib = F[r] * g; contrib[mi] = 0.0
                res = float(e @ (XS[r] - xhat[r]))
                act = (F[r] > 0).nonzero().flatten()
                cc = contrib[act]; neg = cc.clamp(max=0).sum(); pos = cc.clamp(min=0).sum()
                # top competitor = highest-activation non-main latent
                Fo = F[r].clone(); Fo[mains] = 0; tc = int(Fo.argmax())
                out.append(dict(m=meth, sd=seed, kind="full" if full else ("partial" if 0 < af < 1 else ("af1" if af >= 1 else "none")),
                    silent=all(float(A[r][i]) < 1e-8 for i in mains), pre=float(pre[r, mi]), thr=float(sae.threshold),
                    c_abs=float(contrib[ab]), c_topcomp=float(contrib[tc]), c_neg=float(neg), c_pos=float(pos), c_res=res, b=float(be[mi]) - float(bd @ e),
                    c_negmin=float(cc.min()) if len(cc) else 0.0, n_act=int(len(act)), g_abs=float(g[ab]), ab_f=float(F[r][ab])))
    return out
if __name__ == "__main__":
    with mp.get_context("fork").Pool(5) as pool: res = pool.map(one, D, chunksize=1)
    json.dump([r for rr in res for r in rr], open(os.path.join(ROOT, "results/evergreen_autopsy3.json"), "w")); print("ok")

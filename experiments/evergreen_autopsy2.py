"""Autopsy part 2 (zero training): decompose main-latent pre-activation on absorbed vs non-absorbed prompts."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "phase4")); sys.path.insert(0, ROOT)
import numpy as np, torch
import multiprocessing as mp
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
    sae.load_state_dict(torch.load(f"{CK}/pythia_{meth}_s{seed}.pt")); sae.eval()
    out = []
    with torch.no_grad():
        Wd = sae.W_dec.detach(); Wn = Wd / Wd.norm(dim=1, keepdim=True)
        We = sae.W_enc.detach().t(); bd = sae.b_dec.detach(); be = sae.b_enc.detach(); thr = float(sae.threshold)
        Xab = P["Xab"]; yab = P["yte"][P["ab_idx"]]
        A = encode_raw(sae, Xab, s); XS = Xab * s
        pre = (XS - bd) @ We.t() + be
        xhat = (A * s) @ Wd + bd
        for L, info in d["mains"].items():
            li = LETTERS.index(L); mains = info["ids"]
            if not mains: continue
            p = P["probe_W"][li] / P["probe_W"][li].norm(); cosP = torch.nn.functional.cosine_similarity(p[None], Wn, dim=-1)
            for r in (yab == li).nonzero().flatten().tolist():
                af, full = AB.word_absorption(A[r], cosP, float(Xab[r] @ p), mains)
                proj = A[r] * cosP; ab = int(proj.topk(1).indices[0])
                mi = mains[int(np.argmax([float(pre[r, i]) for i in mains]))]
                e = We[mi]; ep = float(e @ p); eperp = e - ep * p
                x = XS[r]; xc = x - bd
                kind = "full" if full else ("partial" if 0 < af < 1 else ("af1" if af >= 1 else "none"))
                wa = Wn[ab]
                out.append(dict(m=meth, sd=seed, L=L, kind=kind, silent=all(float(A[r][i]) < 1e-8 for i in mains), nmain=len(mains),
                    app=float(Xab[r] @ p), appc=float(xc @ p) / s, pre=float(pre[r, mi]), thr=thr, par=ep * float(xc @ p), perp=float(eperp @ xc) + float(be[mi]),
                    ep=ep, enorm=float(e.norm()), ab=ab, abact=float(A[r][ab]), abpre=float(pre[r, ab]),
                    xa=float(xc @ wa), eperp_wa=float(eperp @ wa), hole_abs=float((eperp @ wa) * (xc @ wa)),
                    errp=float(((x - xhat[r]) @ p)) / s, xhatc=float((xhat[r] - bd) @ p) / s, bdp=float(bd @ p) / s,
                    xerr=float((x - xhat[r]).norm() / xc.norm()), xcn=float(xc.norm())))
    return out
if __name__ == "__main__":
    with mp.get_context("fork").Pool(5) as pool:
        res = pool.map(one, D, chunksize=1)
    rows = [r for rr in res for r in rr]
    json.dump(rows, open(os.path.join(ROOT, "results/evergreen_autopsy2.json"), "w"))
    print("rows", len(rows))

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
        Wd = sae.W_dec.detach(); Wn = Wd / Wd.norm(dim=1, keepdim=True); We = sae.W_enc.detach().t(); bd = sae.b_dec.detach(); be = sae.b_enc.detach(); thr = float(sae.threshold)
        Xab = P["Xab"]; yab = P["yte"][P["ab_idx"]]; A = encode_raw(sae, Xab, s); XS = Xab * s; F = A * s
        for L, info in d["mains"].items():
            li = LETTERS.index(L); mains = info["ids"]
            if not mains: continue
            p = P["probe_W"][li] / P["probe_W"][li].norm(); cosP = torch.nn.functional.cosine_similarity(p[None], Wn, dim=-1)
            for r in (yab == li).nonzero().flatten().tolist():
                af, full = AB.word_absorption(A[r], cosP, float(Xab[r] @ p), mains)
                silent = all(float(A[r][i]) < 1e-8 for i in mains)
                if not silent: continue
                proj = A[r] * cosP; ab = int(proj.topk(1).indices[0])
                x = XS[r]; pre_m = lambda xx: max(float((xx - bd) @ We[i] + be[i]) for i in mains)
                top5 = (F[r] * 1.0).topk(5).indices
                rem1 = x - F[r][ab] * Wd[ab]
                rem5 = x - (F[r][top5, None] * Wd[top5]).sum(0)
                remall = x - (F[r][:, None] * Wd).sum(0) + 0  # = x - (xhat - bd) -> residual + bd
                # remove everything the SAE reconstructs (keep only error); and "oracle probe boost": add probe component
                out.append(dict(m=meth, full=bool(full), pre=pre_m(x), r1=pre_m(rem1), r5=pre_m(rem5), rall=pre_m(remall), thr=thr))
    return out
if __name__ == "__main__":
    with mp.get_context("fork").Pool(5) as pool: res = pool.map(one, D, chunksize=1)
    import pandas as pd
    df = pd.DataFrame([r for rr in res for r in rr])
    for m in ["BatchTopK", "CoDI"]:
        for fl in [True, False]:
            g = df[(df.m == m) & (df.full == fl)]
            print(m, "full" if fl else "silent-not-full", "n=%d" % len(g), " fires(actual) %.3f | remove absorber: %.3f | remove top5 active: %.3f | remove all reconstructed: %.3f | mean pre/thr %.2f -> %.2f / %.2f / %.2f" % (
                (g.pre > g.thr).mean(), (g.r1 > g.thr).mean(), (g.r5 > g.thr).mean(), (g.rall > g.thr).mean(), (g.pre/g.thr).mean(), (g.r1/g.thr).mean(), (g.r5/g.thr).mean(), (g.rall/g.thr).mean()))

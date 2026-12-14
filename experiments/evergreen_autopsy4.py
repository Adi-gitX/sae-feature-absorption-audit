"""Autopsy part 4: zero-training counterfactual encoders for the main latent on SAEBench absorption prompts."""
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
        Xab = P["Xab"]; yab = P["yte"][P["ab_idx"]]; A = encode_raw(sae, Xab, s); XS = Xab * s; XC = XS - bd
        pre = XC @ We.t() + be
        for L, info in d["mains"].items():
            li = LETTERS.index(L); mains = info["ids"]
            if not mains: continue
            p = P["probe_W"][li] / P["probe_W"][li].norm(); cosP = torch.nn.functional.cosine_similarity(p[None], Wn, dim=-1)
            rows = (yab == li).nonzero().flatten().tolist()
            kinds = []; mis = []
            for r in rows:
                af, full = AB.word_absorption(A[r], cosP, float(Xab[r] @ p), mains)
                kinds.append("full" if full else ("partial" if 0 < af < 1 else "none")); mis.append(mains[int(np.argmax([float(pre[r, i]) for i in mains]))])
            rr = torch.tensor(rows); mi_t = torch.tensor(mis)
            # per-prompt main
            e = We[mi_t]; w = Wn[mi_t]; b = be[mi_t]
            x = XC[rr]
            pre_a = (x * e).sum(-1) + b
            fire = pre_a > thr
            # calibrate scalars on prompts where the actual main fires (kind none)
            nm = torch.tensor([k == "none" for k in kinds])
            def calib(z):    # least squares of pre_a on z over firing prompts of kind none
                zz = z[nm & fire]; yy = (pre_a - b)[nm & fire]
                return float((zz * yy).sum() / (zz * zz).sum())
            z_t = (x * w).sum(-1); z_p = x @ p
            a_t, a_p = calib(z_t), calib(z_p)
            pre_t = a_t * z_t + b; pre_p = a_p * z_p + b
            # encoder with the decoder-aligned part only: project e onto w (cos) and the remainder
            ecos = (e * w).sum(-1) / e.norm(dim=-1)
            for j, k in enumerate(kinds):
                out.append(dict(m=meth, sd=seed, L=L, kind=k, fire=bool(fire[j]), pre=float(pre_a[j]), thr=thr,
                    tied=float(pre_t[j]), probe=float(pre_p[j]), ecos=float(ecos[j]), a_t=a_t, a_p=a_p))
    return out
if __name__ == "__main__":
    with mp.get_context("fork").Pool(5) as pool: res = pool.map(one, D, chunksize=1)
    json.dump([r for rr in res for r in rr], open(os.path.join(ROOT, "results/evergreen_autopsy4.json"), "w")); print("ok")

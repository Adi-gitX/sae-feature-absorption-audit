"""Non-negative orthogonal matching pursuit (NN-OMP) on the frozen decoder of official SAEBench checkpoints, at the
SAE's own L0 token by token, scored with the same first-letter full-absorption code and official main latents as
experiments/v3_pursuit.py (Experiment 5). Reuses v3_pursuit.Pursuit / recon / absorption_eval unchanged.
NN-OMP: from f=0, repeat up to k(x) times (k(x) = number of latents the SAE's own encoder fires on token x):
select the atom with the largest positive correlation with the residual, then refit ALL coefficients on the current
support by non-negative least squares (projected gradient on the support Gram matrix, NNLS_STEPS steps, step 1/L
with L the largest eigenvalue of the support Gram); stop early on a token when no atom has positive correlation.
L0 is therefore at most the baseline L0 on every token. FVE on the same 2,048 held-out generic-text tokens as
Experiment 5. R_main = share of baseline full-absorption events on which an official main latent fires.
Usage: .venv/bin/python experiments/v6_omp_pursuit.py pythia|gemma [ONLY=width/arch,...]"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, scipy.sparse as sps
import v3_common as cw
ROOT = cw.ROOT
NNLS_STEPS = int(os.environ.get("NNLS_STEPS", 60))

@torch.no_grad()
def nn_omp(X, b, W, k):
    n = X.shape[0]; K = int(k.max()) if n else 0
    Z = X - b
    S = torch.zeros(n, max(K, 1), dtype=torch.long); a = torch.zeros(n, max(K, 1))
    msk = torch.zeros(n, max(K, 1), dtype=torch.bool)
    R = Z.clone(); active = k > 0
    for t in range(K):
        if not bool(active.any()):
            break
        ia = active.nonzero().flatten()
        C = R[ia] @ W.t()
        # never reselect an atom already in the support
        C.scatter_(1, S[ia, :t], -float("inf")) if t > 0 else None
        v, j = C.max(1)
        ok = v > 0
        stop = ia[~ok]; active[stop] = False
        ia = ia[ok]; j = j[ok]
        if len(ia) == 0:
            break
        S[ia, t] = j; msk[ia, t] = True
        # NNLS refit on support [0..t] for rows ia
        Ws = W[S[ia, :t + 1]] * msk[ia, :t + 1, None]          # [r, t+1, d]
        G = Ws @ Ws.transpose(1, 2)                               # [r, t+1, t+1]
        h = (Ws @ Z[ia][:, :, None]).squeeze(-1)                 # [r, t+1]
        L = torch.linalg.eigvalsh(G).amax(1).clamp_min(1e-6)[:, None]
        x = a[ia, :t + 1].clone(); x[:, t] = v[ok].clamp_min(0)
        y = x.clone(); tt = 1.0
        for _ in range(NNLS_STEPS):
            g = (G @ y[:, :, None]).squeeze(-1) - h
            xn = torch.relu(y - g / L) * msk[ia, :t + 1]
            tn = (1 + (1 + 4 * tt * tt) ** 0.5) / 2
            y = xn + ((tt - 1) / tn) * (xn - x); x, tt = xn, tn
        a[ia, :t + 1] = x
        R[ia] = Z[ia] - (x[:, :, None] * Ws).sum(1)
        done = torch.zeros(n, dtype=torch.bool); done[ia] = True
        active &= ~(done & (torch.full((n,), t + 1) >= k))
    F = torch.zeros(n, W.shape[0])
    F.scatter_add_(1, S, a * msk)
    return F

def encode_omp(sae, X, bs=512):
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]; f0 = sae.encode(xb, bs)
        out.append(nn_omp(xb, sae.b_dec, sae.W, (f0 > 0).sum(1)))
    return torch.cat(out)

def to_csr(F):
    nz = F.nonzero()
    return sps.csr_matrix((F[nz[:, 0], nz[:, 1]].numpy(), (nz[:, 0].numpy(), nz[:, 1].numpy())), shape=tuple(F.shape))

def main(model):
    p2 = cw.setup(model)
    import v3_pursuit as vp
    from saebench_port import LETTERS, MIN_GT_PROBE_F1
    P, Xe, R = cw.load_data(model)
    outp = os.path.join(ROOT, f"results/v6_omp_{model}.json")
    out = json.load(open(outp)) if os.path.exists(outp) else {}
    only = os.environ.get("ONLY")
    stored = json.load(open(os.path.join(ROOT, f"results/v3_pursuit_{model}.json")))
    for w, a in vp.CKPTS[model]:
        key = f"{2 ** w}/{a}"
        if key in out or (only and key not in only.split(",")):
            continue
        t0 = time.time()
        sae = p2.load_sae(w, a)
        Xcal, Xfve = Xe[:vp.N_CAL], Xe[vp.N_CAL:vp.N_CAL + vp.N_FVE]
        letters = [L for L in LETTERS if P["f1_probe"][L] > MIN_GT_PROBE_F1]
        split = R["checkpoints"][key]["split"]
        Fb = sae.encode(Xfve); rb = vp.recon(Fb, Xfve, sae); del Fb
        Fo = encode_omp(sae, Xfve); ro = vp.recon(Fo, Xfve, sae); del Fo
        Ab = vp.Pursuit(sae).encode_sparse("baseline", P["Xab"])
        fb, base_full = vp.absorption_eval(Ab, P, split, letters, sae)
        Ao = to_csr(encode_omp(sae, P["Xab"]))
        fo, _ = vp.absorption_eval(Ao, P, split, letters, sae, base_full)
        st = stored.get(key, {}).get("modes", {})
        res = dict(baseline=dict(l0=rb["l0"], fve=rb["fve"], full=fb["full_absorption"], absorption=fb["absorption"], n_full=int(base_full.sum()),
                                 l0_abs=float(np.diff(Ab.indptr).mean())),
                   omp=dict(l0=ro["l0"], fve=ro["fve"], full=fo["full_absorption"], absorption=fo["absorption"],
                            R_main=fo.get("restore_main_on_base_full"), still_full=fo.get("still_full_on_base_full"),
                            l0_abs=float(np.diff(Ao.indptr).mean())),
                   stored_baseline=dict(fve=st.get("baseline", {}).get("fve"), full=st.get("baseline", {}).get("fixed", {}).get("full_absorption")),
                   stored_mp=dict(fve=st.get("mp_zero", {}).get("fve"), full=st.get("mp_zero", {}).get("fixed", {}).get("full_absorption"),
                                  R_main=st.get("mp_zero", {}).get("fixed", {}).get("restore_main_on_base_full")),
                   nnls_steps=NNLS_STEPS, seconds=time.time() - t0)
        out[key] = res; json.dump(out, open(outp, "w"), indent=1)
        b, o = res["baseline"], res["omp"]
        print(f"{model} {key}: base L0 {b['l0']:.1f} FVE {b['fve']:.3f} full {b['full']:.3f} (stored {res['stored_baseline']['full']}) | "
              f"OMP L0 {o['l0']:.1f} FVE {o['fve']:.3f} dFVE {100*(o['fve']-b['fve']):+.1f} full {o['full']:.3f} R_main {100*o['R_main']:.1f}% | {res['seconds']:.0f}s", flush=True)

if __name__ == "__main__":
    main(sys.argv[1])

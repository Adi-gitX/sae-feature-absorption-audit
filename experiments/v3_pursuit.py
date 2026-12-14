"""V3-2: frozen-decoder inference-time pursuit on OFFICIAL SAEBench checkpoints, scored with the SAEBench first-letter
absorption metric (exact port used in P2), at strictly matched L0.

Checkpoints: Pythia-160M L8 {4k,16k,65k} x {BatchTopK, JumpRelu, Standard, MatryoshkaBatchTopK} (12) and Gemma-2-2B
L12 {16k,65k} x {BatchTopK, JumpRelu, MatryoshkaBatchTopK} (6). Decoder (unit-norm rows W with norms folded into
codes, b_dec) is frozen; only the inference map changes.
Modes (Gemma runs baseline / semi_fista / mp_zero only: in a pilot on Gemma 16k BatchTopK, zero-init FISTA at T=20
could not be L0-matched within 5% on held-out tokens (+11%) and collapsed FVE 0.78 -> 0.41; log in results/v3_scratch):
  baseline    original amortized encoder.
  semi_fista  LocA-SAE-style semi-amortized refinement: f0 = baseline code, T=20 steps non-negative FISTA on
              0.5||x - f W - b_dec||^2 + lam ||f||_1 (step 1/L, L = sigma_max(W)^2). lam calibrated by log-bisection
              on 512 held-out generic-text tokens so |L0 - L0_base| / L0_base <= 5% (target <= 2%).
  fista_zero  same objective, f0 = 0 (non-amortized), T=20, lam calibrated the same way.
  mp_zero     non-amortized non-negative Matching Pursuit from f=0 with per-token budget k(x) = baseline L0 on that
              exact token (exactly matched L0 token by token; re-selections can only lower L0).
Metrics: official-metric absorption / full absorption with (a) the checkpoint's FIXED official split latents and
(b) split latents RE-DISCOVERED under each mode by the SAEBench k-sparse probing port (seeded 4,000-prompt train /
3,000-prompt test subsample, CPU budget; baseline re-discovered on the identical subsample); L0 and FVE on 2,048
held-out generic-text tokens and on the absorption prompts; restoration rate of the main latent on baseline
full-absorption prompts; correlation of delta-full-absorption with baseline P2 channel shares across checkpoints.
Run: python experiments/v3_pursuit.py  (spawns pythia and gemma workers; resumable)."""
import os, sys, json, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import torch
import scipy.sparse as sps

T_STEPS, L0_TOL, N_CAL, N_FVE = 20, 0.05, 512, 2048
N_TR_RED = {"pythia": 4000, "gemma": 4000}
N_TE_RED = 3000
KSP_BATCH_RED = 512
CKPTS = {"pythia": [(w, a) for w in (12, 14, 16) for a in ("BatchTopK", "JumpRelu", "Standard", "MatryoshkaBatchTopK")],
         "gemma": [(w, a) for w in (14, 16) for a in ("BatchTopK", "JumpRelu", "MatryoshkaBatchTopK")]}
MODES = ["baseline", "semi_fista", "fista_zero", "mp_zero"]
MODES_BY_MODEL = {"pythia": MODES, "gemma": ["baseline", "semi_fista", "mp_zero"]}
if os.environ.get("MODES"):          # V4-2 completion runs: e.g. MODES=baseline,semi_fista,mp_zero
    MODES_BY_MODEL = {m: os.environ["MODES"].split(",") for m in MODES_BY_MODEL}


class Pursuit:
    def __init__(self, sae):
        self.sae, self.W, self.b = sae, sae.W, sae.b_dec
        self.Lip = float(torch.linalg.eigvalsh((self.W.t() @ self.W).double()).max())

    @torch.no_grad()
    def fista(self, X, f0, lam, T=T_STEPS):
        W, b, L = self.W, self.b, self.Lip
        f_prev = f0.clone(); y = f0.clone(); t = 1.0
        for _ in range(T):
            g = (y @ W + b - X) @ W.t()
            f = torch.relu(y - g / L - lam / L)
            t_new = (1 + (1 + 4 * t * t) ** 0.5) / 2
            y = f + ((t - 1) / t_new) * (f - f_prev)
            f_prev, t = f, t_new
        return f_prev

    @torch.no_grad()
    def mp(self, X, k):
        """non-negative matching pursuit, per-row budget k (LongTensor)."""
        W = self.W
        n = X.shape[0]
        R = X - self.b
        F = torch.zeros(n, W.shape[0])
        steps = torch.zeros(n, dtype=torch.long)
        active = (k > 0)
        while bool(active.any()):
            ia = active.nonzero().flatten()
            C = R[ia] @ W.t()
            v, j = C.max(1)
            ok = v > 0
            ia2, j2, v2 = ia[ok], j[ok], v[ok]
            F[ia2, j2] += v2
            R[ia2] -= v2[:, None] * W[j2]
            steps[ia] += 1
            active[ia[~ok]] = False
            active &= steps < k
        return F

    def encode(self, mode, X, lam=None, bs=1024):
        out = []
        for i in range(0, len(X), bs):
            xb = X[i:i + bs]
            f0 = self.sae.encode(xb, bs)
            if mode == "baseline":
                f = f0
            elif mode == "semi_fista":
                f = self.fista(xb, f0, lam)
            elif mode == "fista_zero":
                f = self.fista(xb, torch.zeros_like(f0), lam)
            elif mode == "mp_zero":
                f = self.mp(xb, (f0 > 0).sum(1))
            out.append(f)
        return torch.cat(out)

    def encode_sparse(self, mode, X, lam=None, bs=1024):
        rows, cols, vals = [], [], []
        for i in range(0, len(X), bs):
            f = self.encode(mode, X[i:i + bs], lam, bs)
            nz = f.nonzero()
            rows.append((nz[:, 0] + i).numpy()); cols.append(nz[:, 1].numpy()); vals.append(f[nz[:, 0], nz[:, 1]].numpy())
        return sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(X), self.sae.m))

    def calibrate(self, mode, Xcal, target, iters=24):
        lo, hi = -8.0, 4.0                      # log10 lambda
        best = None
        f0 = self.sae.encode(Xcal)
        def l0(lg):
            f = self.fista(Xcal, f0 if mode == "semi_fista" else torch.zeros_like(f0), 10 ** lg)
            return float((f > 0).sum(1).float().mean())
        for _ in range(iters):
            mid = (lo + hi) / 2
            v = l0(mid)
            if best is None or abs(v - target) < abs(best[1] - target):
                best = (mid, v)
            if abs(v - target) / target <= 0.02:
                break
            if v > target:
                lo = mid
            else:
                hi = mid
        return 10 ** best[0], best[1], dict(rel_err=abs(best[1] - target) / target)


def recon(F, X, sae):
    Xh = F @ sae.W + sae.b_dec
    tv = float((X - X.mean(0)).pow(2).sum())
    return dict(l0=float((F > 0).sum(1).float().mean()), fve=1 - float((X - Xh).pow(2).sum()) / tv)


def absorption_eval(A_ab, P, split, letters, sae, base_full_mask=None):
    """A_ab csr [n_ab, m]. Returns metric dict and full mask."""
    from experiments.confirm_channels import word_absorption
    from saebench_constants import LETTERS
    yab = P["yte"][P["ab_idx"]].numpy()
    per, full_mask = {}, np.zeros(A_ab.shape[0], bool)
    main_fire = np.zeros(A_ab.shape[0], bool)
    for L in letters:
        if not split.get(L):
            continue
        li = LETTERS.index(L)
        idx = np.nonzero(yab == li)[0]
        if len(idx) == 0:
            continue
        p = P["probe_W"][li] / P["probe_W"][li].norm()
        cos = sae.W @ p
        A = torch.from_numpy(A_ab[idx].toarray())
        app = (P["Xab"][torch.from_numpy(idx)] @ p)
        afs, fulls = [], []
        for r in range(len(idx)):
            af, full, _ = word_absorption(A[r], cos, float(app[r]), split[L])
            afs.append(af); fulls.append(full)
        full_mask[idx] = fulls
        main_fire[idx] = (A[:, split[L]] > 0).any(1).numpy()
        per[L] = dict(absorption=float(np.mean(afs)), full_rate=float(np.mean(fulls)), n=len(idx))
    out = dict(absorption=float(np.mean([v["absorption"] for v in per.values()])),
               full_absorption=float(np.mean([v["full_rate"] for v in per.values()])), n_letters=len(per),
               per_letter=per)
    if base_full_mask is not None and base_full_mask.sum():
        out["restore_main_on_base_full"] = float(main_fire[base_full_mask].mean())
        out["still_full_on_base_full"] = float(full_mask[base_full_mask].mean())
    return out, full_mask


def run_ckpt(model, p2, P, Xe, R, w, a):
    from saebench_constants import LETTERS, MIN_GT_PROBE_F1
    t0 = time.time()
    key = f"{2 ** w}/{a}"
    sae = p2.load_sae(w, a)
    pu = Pursuit(sae)
    Xcal, Xfve = Xe[:N_CAL], Xe[N_CAL:N_CAL + N_FVE]
    base_cal_l0 = float((sae.encode(Xcal) > 0).sum(1).float().mean())
    split_fixed = R["checkpoints"][key]["split"]
    letters = [L for L in LETTERS if P["f1_probe"][L] > MIN_GT_PROBE_F1]
    rng = np.random.default_rng(0)
    tr_idx = np.sort(rng.choice(len(P["Xtr"]), min(N_TR_RED[model], len(P["Xtr"])), replace=False))
    Xtr, ytr = P["Xtr"][torch.from_numpy(tr_idx)], P["ytr"][torch.from_numpy(tr_idx)]
    te_idx = np.sort(np.random.default_rng(1).choice(len(P["Xte"]), min(N_TE_RED, len(P["Xte"])), replace=False))
    Xte, yte = P["Xte"][torch.from_numpy(te_idx)], P["yte"][torch.from_numpy(te_idx)]
    res = dict(model=model, width=2 ** w, arch=a, lipschitz=pu.Lip, base_cal_l0=base_cal_l0, modes={})
    base_full = None
    for mode in MODES_BY_MODEL[model]:
        tm = time.time()
        lam, cal = None, {}
        if mode in ("semi_fista", "fista_zero"):
            lam, l0c, cal = pu.calibrate(mode, Xcal, base_cal_l0)
            cal.update(lam=lam, cal_l0=l0c)
        Ff = pu.encode(mode, Xfve, lam)
        rs = recon(Ff, Xfve, sae); del Ff
        A_ab = pu.encode_sparse(mode, P["Xab"], lam)
        ab_l0 = float(np.diff(A_ab.indptr).mean())
        fixed, fmask = absorption_eval(A_ab, P, split_fixed, letters, sae, base_full)
        if mode == "baseline":
            base_full = fmask
        A_tr = pu.encode_sparse(mode, Xtr, lam); A_te = pu.encode_sparse(mode, Xte, lam)
        split_red, _ = p2.split_features(A_tr, A_te, ytr, yte, sae.m)
        del A_tr, A_te
        red, _ = absorption_eval(A_ab, P, split_red, letters, sae)
        overlap = float(np.mean([len(set(split_red[L]) & set(split_fixed.get(L, []))) / max(1, len(set(split_red[L]) | set(split_fixed.get(L, []))))
                                 for L in letters if split_red.get(L) or split_fixed.get(L)]))
        res["modes"][mode] = dict(calibration=cal, l0=rs["l0"], fve=rs["fve"], l0_rel_err=abs(rs["l0"] - base_cal_l0) / base_cal_l0,
                                  l0_absorption_prompts=ab_l0, fixed=fixed, rediscovered=red,
                                  split_rediscovered=split_red, split_jaccard_vs_fixed=overlap, seconds=time.time() - tm)
        print(f"  {model} {key} {mode:10s} lam={lam if lam is None else '%.3g' % lam} L0 {rs['l0']:.1f} (base {base_cal_l0:.1f}) FVE {rs['fve']:.3f} | "
              f"fixed abs {fixed['absorption']:.3f} full {fixed['full_absorption']:.3f} restore {fixed.get('restore_main_on_base_full', float('nan')):.3f} | "
              f"red abs {red['absorption']:.3f} full {red['full_absorption']:.3f} jac {overlap:.2f} | {time.time() - tm:.0f}s", flush=True)
    res["seconds"] = time.time() - t0
    res["p2_reference"] = {k: R["checkpoints"][key][k] for k in ("absorption", "full_absorption", "l0", "frac_var_explained")}
    res["p2_channels"] = {k: R["checkpoints"][key]["channels"].get(k) for k in ("share_C1", "share_C2", "share_C3", "chance_explained", "probe_fires", "n_full")}
    return res


def worker(model):
    import v3_common as cw
    p2 = cw.setup(model)
    # the 4,000-prompt re-discovery subsample would give a single L1-probe step per epoch at SAEBench's batch of 4096;
    # batch 512 restores ~8 optimizer steps/epoch, as in the full 34,635-prompt first-letter run (34,635/4,096).
    p2.KSP_BATCH = KSP_BATCH_RED
    P, Xe, R = cw.load_data(model)
    outp = os.path.join(cw.ROOT, os.environ.get("OUT_JSON", f"results/v3_pursuit_{model}.json"))
    out = json.load(open(outp)) if os.path.exists(outp) else {}
    only = os.environ.get("ONLY")
    for w, a in CKPTS[model]:
        key = f"{2 ** w}/{a}"
        if key in out or (only and key not in only.split(",")):
            continue
        out[key] = run_ckpt(model, p2, P, Xe, R, w, a)
        json.dump(out, open(outp, "w"))


def analyze():
    import v3_common as cw
    from scipy import stats
    res = dict(checkpoints={})
    for m in ("pythia", "gemma"):
        f = os.path.join(cw.ROOT, f"results/v3_pursuit_{m}.json")
        if os.path.exists(f):
            for k, v in json.load(open(f)).items():
                res["checkpoints"][f"{m}/{k}"] = v
    agg = {}
    for g, fn in {"pythia": lambda k: k.startswith("pythia/"), "gemma": lambda k: k.startswith("gemma/"), "all": lambda k: True}.items():
        ks = [k for k in res["checkpoints"] if fn(k)]
        A = {}
        for mode in MODES[1:]:
            ks_all = ks
            ks = [k for k in ks_all if mode in res["checkpoints"][k]["modes"]]
            if not ks:
                ks = ks_all; continue
            d = {"n_checkpoints": len(ks)}
            for split in ("fixed", "rediscovered"):
                df = [res["checkpoints"][k]["modes"][mode][split]["full_absorption"] - res["checkpoints"][k]["modes"]["baseline"][split]["full_absorption"] for k in ks]
                da = [res["checkpoints"][k]["modes"][mode][split]["absorption"] - res["checkpoints"][k]["modes"]["baseline"][split]["absorption"] for k in ks]
                rel = [(res["checkpoints"][k]["modes"][mode][split]["full_absorption"] + 1e-9) / (res["checkpoints"][k]["modes"]["baseline"][split]["full_absorption"] + 1e-9) for k in ks]
                d[split] = dict(delta_full=cw.mean_ci(df), delta_abs=cw.mean_ci(da), ratio_full=cw.mean_ci(rel),
                                n_improved=int(sum(x < 0 for x in df)), n_worse=int(sum(x > 0 for x in df)),
                                wilcoxon_p=float(stats.wilcoxon(df).pvalue) if len(ks) >= 5 and any(df) else None)
                cors = {}
                for ch in ("share_C2", "share_C3", "chance_explained"):
                    xs = [res["checkpoints"][k]["p2_channels"][ch] for k in ks]
                    if len(ks) >= 4:
                        cors[ch] = dict(spearman=list(map(float, stats.spearmanr(xs, df))), pearson=list(map(float, stats.pearsonr(xs, df))))
                # also correlation with baseline full absorption level
                xs = [res["checkpoints"][k]["modes"]["baseline"][split]["full_absorption"] for k in ks]
                if len(ks) >= 4:
                    cors["baseline_full"] = dict(spearman=list(map(float, stats.spearmanr(xs, df))), pearson=list(map(float, stats.pearsonr(xs, df))))
                d[split]["correlations"] = cors
            d["delta_fve"] = cw.mean_ci([res["checkpoints"][k]["modes"][mode]["fve"] - res["checkpoints"][k]["modes"]["baseline"]["fve"] for k in ks])
            d["l0_rel_err"] = cw.mean_ci([res["checkpoints"][k]["modes"][mode]["l0_rel_err"] for k in ks])
            d["max_l0_rel_err"] = float(max(res["checkpoints"][k]["modes"][mode]["l0_rel_err"] for k in ks)) if ks else None
            d["restore_main_on_base_full"] = cw.mean_ci([res["checkpoints"][k]["modes"][mode]["fixed"].get("restore_main_on_base_full") for k in ks])
            A[mode] = d
            ks = ks_all
        A["n_checkpoints"] = len(ks)
        agg[g] = A
    res["aggregate"] = agg
    json.dump(res, open(os.path.join(cw.ROOT, "results/v3_pursuit.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("pythia", "gemma"):
        worker(sys.argv[1]); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        analyze(); sys.exit()
    for m in ("pythia", "gemma"):
        subprocess.run([sys.executable, __file__, m], check=True)
    analyze()

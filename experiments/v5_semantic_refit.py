"""V5-1: semantic-hierarchy NNLS support-magnitude refit (closes the v4 'semantic refit missing' reviewer gap).
Exactly the v4 re-alignment protocol (experiments/v4_encoder_realignment.py: moment-matched e_j(beta), token-wise exact-L0
read-out, NNLS refit of the frozen decoder on the selected support, 60 FISTA steps) applied to the 13-category semantic
hierarchy (v3_semantic_hierarchy) on the 65k official SAEBench checkpoints of Pythia-160M L8 and Gemma-2-2B L12
(BatchTopK, JumpRelu, MatryoshkaBatchTopK), beta in {0, .5, 1}. For each beta both the 'raw' re-aligned read-out and the
'refit' read-out are reported: L0, FVE, absorption, full absorption, main F1 (fixed official split latents and split latents
re-discovered under the read-out) and restoration of the main latent on the beta = 0 full-absorption prompts of the same
read-out family, plus per-class restored counts for the paired bootstrap (v5_bootstrap_cis.py). No labels, probes or
gradient steps enter the intervention. Run: python experiments/v5_semantic_refit.py [pythia|gemma]
Output: results/v5_semantic_refit.json (merged per model)."""

import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import torch
import v4_encoder_realignment as RA


def per_class_restore(A_ab, yab, classes, evald, split, base_full):
    """per-class (#baseline full-absorption events, #of them on which a main latent of the class fires)."""
    out = {}
    for c in evald:
        if not split.get(c):
            continue
        ci = classes.index(c)
        idx = np.nonzero(yab == ci)[0]
        if len(idx) == 0:
            continue
        mf = np.asarray((A_ab[idx][:, split[c]] > 0).sum(1)).ravel() > 0
        bf = base_full[idx]
        out[c] = dict(n=int(len(idx)), n_base_full=int(bf.sum()), n_restored=int((mf & bf).sum()))
    return out


def slim(ev):
    """keep the aggregate metrics + per-class full_rate / n / f1 (needed for paired bootstrap)."""
    keep = ("absorption", "full_absorption", "n_classes", "main_tpr", "main_fpr", "main_f1", "main_precision",
            "restore_main_on_base_full", "still_full_on_base_full", "n_base_full")
    o = {k: ev[k] for k in keep if k in ev}
    o["per_class"] = {c: dict(full_rate=v["full_rate"], absorption=v["absorption"], n=v["n"], f1=v["f1"]) for c, v in ev["per_class"].items()}
    return o

BETAS = [0.0, 0.5, 1.0]
CK = {"pythia": [(16, a) for a in ("BatchTopK", "JumpRelu", "MatryoshkaBatchTopK")],
      "gemma": [(16, a) for a in ("BatchTopK", "JumpRelu", "MatryoshkaBatchTopK")]}


def run(model, p2, D, Xe, Rs, w, a, sh):
    from saebench_constants import MIN_GT_PROBE_F1
    t0 = time.time(); key = f"{2 ** w}/{a}"
    sae0 = p2.load_sae(w, a)
    Xcal, Xfve, Xstat, Xfve_raw, n_sink = RA.split_generic(Xe)
    base_l0 = float((sae0.encode(Xcal) > 0).sum(1).float().mean())
    cats = D["cats"]; evald = [c for c in cats if D["f1_probe"][c] > MIN_GT_PROBE_F1]
    split_fixed = Rs["checkpoints"][key]["split"]
    yab = D["yte"][D["ab_idx"]].numpy()
    res = dict(model=model, width=2 ** w, arch=a, base_cal_l0=base_l0, n_classes_evaluated=len(evald), betas={})
    bf = {"raw": None, "refit": None}
    for beta in BETAS:
        tb = time.time()
        sae, cal = RA.realign(sae0, beta, Xcal, base_l0, Xstat)
        entry = dict(calibration=cal)
        for mode in ("raw", "refit"):
            if mode == "raw":
                rs = RA.recon(sae, Xfve)
                enc = lambda X: p2.encode_sparse(sae, X)
            else:
                rs = RA.recon_F(RA.encode_refit(sae, Xfve), Xfve, sae)
                enc = lambda X: RA.encode_sparse_refit(sae, X)
            A_ab = enc(D["Xab"])
            fixed, fmask = RA.abs_eval(A_ab, D["Xab"], yab, D["probe_W"], cats, evald, split_fixed, sae, bf[mode])
            if beta == 0.0:
                bf[mode] = fmask
            A_tr = enc(D["Xtr"]); A_te = enc(D["Xte"])
            split_red, _ = sh.split_features(A_tr, A_te, D["ytr"], D["yte"], sae.m, cats); del A_tr, A_te
            red, _ = RA.abs_eval(A_ab, D["Xab"], yab, D["probe_W"], cats, evald, split_red, sae, bf[mode])
            entry[mode] = dict(l0=rs["l0"], fve=rs["fve"], l0_rel_err=abs(rs["l0"] - base_l0) / base_l0,
                               l0_absorption_prompts=float(np.diff(A_ab.indptr).mean()),
                               fixed=slim(fixed), rediscovered=slim(red),
                               per_class_restore=per_class_restore(A_ab, yab, cats, evald, split_fixed, bf[mode]))
            print(f"  SEM5 {model} {key} beta={beta:.2f} {mode:5s} L0 {rs['l0']:.1f} FVE {rs['fve']:.3f} | fixed abs {fixed['absorption']:.3f} "
                  f"full {fixed['full_absorption']:.3f} F1 {fixed['main_f1']:.3f} restore {fixed.get('restore_main_on_base_full', float('nan')):.3f} | "
                  f"red full {red['full_absorption']:.3f} F1 {red['main_f1']:.3f} | {time.time() - tb:.0f}s", flush=True)
        entry["seconds"] = time.time() - tb
        res["betas"][str(beta)] = entry
        if sae is not sae0:
            del sae
    res["seconds"] = time.time() - t0
    return res


if __name__ == "__main__":
    import v3_common as cw
    model = sys.argv[1]
    p2 = cw.setup(model); p2.KSP_BATCH = RA.KSP_BATCH_RED
    import v3_semantic_hierarchy as sh
    P, Xe, R = cw.load_data(model); del P
    D = sh.build_data(model, cw.ROOT)
    Rs = json.load(open(os.path.join(cw.ROOT, f"results/v3_semantic_hierarchy_{model}.json")))
    outp = os.path.join(cw.ROOT, f"results/v5_semantic_refit_{model}.json")
    out = json.load(open(outp)) if os.path.exists(outp) else {}
    for w, a in CK[model]:
        key = f"{2 ** w}/{a}"
        if key in out:
            continue
        out[key] = run(model, p2, D, Xe, Rs, w, a, sh)
        json.dump(out, open(outp, "w"))
    merged = {}
    for m in ("pythia", "gemma"):
        f = os.path.join(cw.ROOT, f"results/v5_semantic_refit_{m}.json")
        if os.path.exists(f):
            for k, v in json.load(open(f)).items():
                merged[f"{m}/{k}"] = v
    json.dump(dict(protocol="v4 moment re-alignment + token-wise exact-L0 read-out + NNLS support refit (60 FISTA steps), 13-category semantic hierarchy",
                   betas=BETAS, checkpoints=merged), open(os.path.join(cw.ROOT, "results/v5_semantic_refit.json"), "w"), indent=1)

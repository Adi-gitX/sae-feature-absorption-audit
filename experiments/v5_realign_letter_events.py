"""V5-2a: per-letter event counts for the first-letter re-alignment + NNLS refit read-out (input to the paired bootstrap).
Re-runs ONLY the fixed-split absorption evaluation of experiments/v4_encoder_realignment.py (same code path, same seeds,
beta in {0, .5, 1}, raw and refit) on the official 16k/65k SAEBench checkpoints and stores per-letter
(#baseline full-absorption events, #restored, full_rate). The aggregate full absorption / restoration recomputed here
are checked against results/v4_encoder_realignment_{model}.json (reproduction check stored in the output).
Run: python experiments/v5_realign_letter_events.py [pythia|gemma]  ->  results/v5_realign_letter_events_{model}.json"""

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


def run(model, p2, P, Xe, R, w, a, V4):
    from saebench_constants import LETTERS, MIN_GT_PROBE_F1
    t0 = time.time(); key = f"{2 ** w}/{a}"
    sae0 = p2.load_sae(w, a)
    Xcal, Xfve, Xstat, Xfve_raw, n_sink = RA.split_generic(Xe)
    base_l0 = float((sae0.encode(Xcal) > 0).sum(1).float().mean())
    split_fixed = R["checkpoints"][key]["split"]
    letters = [L for L in LETTERS if P["f1_probe"][L] > MIN_GT_PROBE_F1]
    yab = P["yte"][P["ab_idx"]].numpy()
    res = dict(model=model, width=2 ** w, arch=a, letters=letters, betas={}, repro={})
    bf = {"raw": None, "refit": None}
    for beta in BETAS:
        sae, cal = RA.realign(sae0, beta, Xcal, base_l0, Xstat)
        entry = {}
        for mode in ("raw", "refit"):
            A_ab = p2.encode_sparse(sae, P["Xab"]) if mode == "raw" else RA.encode_sparse_refit(sae, P["Xab"])
            fixed, fmask = RA.abs_eval(A_ab, P["Xab"], yab, P["probe_W"], list(LETTERS), letters, split_fixed, sae, bf[mode])
            if beta == 0.0:
                bf[mode] = fmask
            entry[mode] = dict(full_absorption=fixed["full_absorption"], restore=fixed.get("restore_main_on_base_full"),
                               main_f1=fixed["main_f1"],
                               per_letter={c: dict(full_rate=v["full_rate"], n=v["n"], f1=v["f1"]) for c, v in fixed["per_class"].items()},
                               per_letter_restore=per_class_restore(A_ab, yab, list(LETTERS), letters, split_fixed, bf[mode]))
            v4 = V4[key]["betas"][str(beta)] if mode == "raw" else V4[key]["betas"][str(beta)].get("refit", {})
            if v4:
                res["repro"][f"{beta}/{mode}"] = dict(full_abs_v4=v4["fixed"]["full_absorption"], full_abs_v5=fixed["full_absorption"],
                                                      restore_v4=v4["fixed"].get("restore_main_on_base_full"), restore_v5=fixed.get("restore_main_on_base_full"))
            print(f"  EV5 {model} {key} beta={beta:.2f} {mode:5s} full {fixed['full_absorption']:.4f} restore {fixed.get('restore_main_on_base_full', float('nan')):.4f} "
                  f"(v4 {v4['fixed']['full_absorption'] if v4 else float('nan'):.4f}) | {time.time() - t0:.0f}s", flush=True)
        res["betas"][str(beta)] = entry
        if sae is not sae0:
            del sae
    res["seconds"] = time.time() - t0
    return res


if __name__ == "__main__":
    import v3_common as cw
    model = sys.argv[1]
    p2 = cw.setup(model); p2.KSP_BATCH = RA.KSP_BATCH_RED
    P, Xe, R = cw.load_data(model)
    V4 = json.load(open(os.path.join(cw.ROOT, f"results/v4_encoder_realignment_{model}.json")))
    outp = os.path.join(cw.ROOT, f"results/v5_realign_letter_events_{model}.json")
    out = json.load(open(outp)) if os.path.exists(outp) else {}
    for w, a in RA.CKPTS[model]:
        key = f"{2 ** w}/{a}"
        if key in out or key not in V4:
            continue
        out[key] = run(model, p2, P, Xe, R, w, a, V4)
        json.dump(out, open(outp, "w"))

"""Proposition 3(c) on data: the read-out g_j = n_j . z of the unit component n_j of the decoder row w_j orthogonal to
the encoder row e_j (z = x - b_dec), computed for every main latent j on every full-absorption event of the beta=0
NNLS refit (the paired baseline of Table tab:realignci), and compared between events that re-alignment + NNLS refit
restores (some official main latent fires) and events that persist, at beta = 0.5 and beta = 1.
Re-alignment, read-out and refit are the unchanged functions of experiments/v4_encoder_realignment.py; the restored
share is checked against results/v4_encoder_realignment_{model}.json.
Per event we use g_max = max over the letter's main latents of g_j, and also record a_max (encoder read-out of that
latent) and whether some main latent has g_j > 0.
Usage: .venv/bin/python experiments/v6_gj_events.py pythia|gemma"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
from sklearn.metrics import roc_auc_score
import v3_common as cw
ROOT = cw.ROOT
MATCHED = [(w, a) for w in (14, 16) for a in ("BatchTopK", "JumpRelu")]

def main(model):
    p2 = cw.setup(model)
    import v4_encoder_realignment as RA
    from saebench_port import LETTERS, MIN_GT_PROBE_F1
    P, Xe, R = cw.load_data(model)
    V4 = json.load(open(os.path.join(ROOT, f"results/v4_encoder_realignment_{model}.json")))
    outp = os.path.join(ROOT, f"results/v6_gj_{model}.json")
    out = json.load(open(outp)) if os.path.exists(outp) else {}
    yab = P["yte"][P["ab_idx"]].numpy(); Xab = P["Xab"]
    for w, a in MATCHED:
        key = f"{2 ** w}/{a}"
        if key in out:
            continue
        t0 = time.time()
        sae0 = p2.load_sae(w, a)
        Xcal, Xfve, Xstat, Xfve_raw, n_sink = RA.split_generic(Xe)
        base_l0 = float((sae0.encode(Xcal) > 0).sum(1).float().mean())
        split = R["checkpoints"][key]["split"]
        letters = [L for L in LETTERS if P["f1_probe"][L] > MIN_GT_PROBE_F1]
        A0 = RA.encode_sparse_refit(sae0, Xab)
        f0, base_full = RA.abs_eval(A0, Xab, yab, P["probe_W"], list(LETTERS), letters, split, sae0, None)
        ev = np.nonzero(base_full)[0]
        # geometry of every main latent
        E = sae0.E; W = sae0.W
        Z = Xab[torch.from_numpy(ev)] - sae0.b_dec
        g_max = np.full(len(ev), -np.inf); a_at = np.zeros(len(ev)); any_pos = np.zeros(len(ev), bool); kap_at = np.zeros(len(ev))
        main_sets = []
        for r, i in enumerate(ev):
            c = LETTERS[yab[i]]; js = split[c]; main_sets.append(js)
            Jt = torch.tensor(js, dtype=torch.long)
            eh = E[:, Jt] / E[:, Jt].norm(dim=0, keepdim=True)
            wj = W[Jt].t()
            kap = (eh * wj).sum(0)
            aj = Z[r] @ eh; bj = Z[r] @ wj
            gj = (bj - kap * aj) / torch.sqrt((1 - kap ** 2).clamp_min(1e-12))
            q = int(gj.argmax()); g_max[r] = float(gj[q]); a_at[r] = float(aj[q]); kap_at[r] = float(kap[q]); any_pos[r] = bool((gj > 0).any())
        res = dict(n_events=int(len(ev)), stored_full_beta0_refit=V4[key]["betas"]["0.0"]["refit"]["fixed"]["full_absorption"], full_beta0_refit=f0["full_absorption"], betas={})
        for beta in (0.5, 1.0):
            sae, _ = RA.realign(sae0, beta, Xcal, base_l0, Xstat)
            A = RA.encode_sparse_refit(sae, Xab)
            rest = np.array([bool((A[i, main_sets[r]] > 0).sum() > 0) for r, i in enumerate(ev)])
            st = V4[key]["betas"][str(beta)]["refit"]["fixed"].get("restore_main_on_base_full")
            gr, gp = g_max[rest], g_max[~rest]
            res["betas"][str(beta)] = dict(
                restored_share=float(rest.mean()), stored_restored_share=st, n_restored=int(rest.sum()), n_persist=int((~rest).sum()),
                g_median_restored=float(np.median(gr)) if len(gr) else None, g_median_persist=float(np.median(gp)) if len(gp) else None,
                g_pos_share_restored=float((gr > 0).mean()) if len(gr) else None, g_pos_share_persist=float((gp > 0).mean()) if len(gp) else None,
                anypos_share_restored=float(any_pos[rest].mean()) if rest.any() else None, anypos_share_persist=float(any_pos[~rest].mean()) if (~rest).any() else None,
                auroc_gmax=float(roc_auc_score(rest, g_max)) if 0 < rest.sum() < len(rest) else None,
                restored_with_no_positive_g=int((rest & ~any_pos).sum()),
                restore_rate_if_anypos=float(rest[any_pos].mean()) if any_pos.any() else None,
                restore_rate_if_no_pos=float(rest[~any_pos].mean()) if (~any_pos).any() else None)
            del sae
        res["share_events_anypos"] = float(any_pos.mean()); res["a_median"] = float(np.median(a_at)); res["kappa_median"] = float(np.median(kap_at))
        res["seconds"] = time.time() - t0
        out[key] = res; json.dump(out, open(outp, "w"), indent=1)
        print(model, key, json.dumps({k: v for k, v in res.items() if k != "betas"}), flush=True)
        for b_, d in res["betas"].items():
            print("   beta", b_, json.dumps(d), flush=True)

if __name__ == "__main__":
    main(sys.argv[1])

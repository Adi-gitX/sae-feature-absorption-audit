"""V4-3: multi-layer replication of the intervention-based three-channel decomposition on Gemma-2-2B with the open Gemma Scope
residual SAEs (google/gemma-scope-2b-pt-res, JumpReLU, CC-BY-4.0), layers 5 / 12 / 20, widths 16k and 65k, the
release's L0 closest to the ~40 used for the SAEBench checkpoints. Layer 12 Gemma Scope is the within-family anchor
(and cross-checks the SAEBench-checkpoint L12 numbers with a different SAE family).

Data: v4_cache/gemma_L{5,12,20} from scripts/v4_gemma_multilayer_prepare.py (identical prompts at all layers).
Per SAE, EXACTLY the P2 + V3-1 machinery: SAEBench k-sparse probing split latents (exact port, full 8,000 / 3,000
prompts, batch 4096 as in P2), SAEBench absorption / full absorption, pre-specified intervention-based diagnostic
(C1 absorber subtraction, C2 calibrated probe-only encoder, C3 permuted-cosine chance null), V3-1 strict
FPR-matched C2 recall and wrong-letter control, L0 / FVE on 64 x 127 pile-10k tokens (sink tokens excluded as V4-1).
Run: python experiments/v4_multilayer.py [layer ...]   then   python experiments/v4_multilayer.py analyze"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import torch

REPO = "google/gemma-scope-2b-pt-res"
SAES = {5: {"16k": "average_l0_34", "65k": "average_l0_29"},
        12: {"16k": "average_l0_41", "65k": "average_l0_38"},
        20: {"16k": "average_l0_38", "65k": "average_l0_34"}}


def load_scope(layer, width):
    from huggingface_hub import hf_hub_download
    from experiments.confirm_channels import LinSAE
    rel = f"layer_{layer}/width_{width}/{SAES[layer][width]}/params.npz"
    z = np.load(hf_hub_download(REPO, rel))
    E, be, Wd, bd, th = (torch.from_numpy(z[k]).float() for k in ("W_enc", "b_enc", "W_dec", "b_dec", "threshold"))
    return LinSAE(E, be + bd @ E, Wd, bd, "jumprelu", thr=th), rel


def run_layer(layer):
    import v3_common as cw
    p2 = cw.setup("gemma")
    import v3_c2_specificity as c2
    C = os.path.join(cw.ROOT, f"v4_cache/gemma_L{layer}")
    P = torch.load(os.path.join(C, "probe_data.pt"))
    Xe = torch.load(os.path.join(C, "eval_acts.pt")).float()
    nrm = Xe.norm(dim=1); Xe_f = Xe[nrm <= 5 * nrm.median()]
    outp = os.path.join(cw.ROOT, f"results/v4_multilayer_L{layer}.json")
    res = json.load(open(outp)) if os.path.exists(outp) else dict(checkpoints={}, full_rows={})
    res["data"] = json.load(open(os.path.join(C, "meta.json")))
    for width in ("16k", "65k"):
        key = f"{ {'16k': 16384, '65k': 65536}[width]}/JumpRelu"
        if key in res["checkpoints"]:
            continue
        sae, rel = load_scope(layer, width)
        p2.load_sae = lambda w, a, **kw: sae
        p2.ckpt_rel = lambda w, a: (REPO, rel)
        w = 14 if width == "16k" else 16
        out, F = p2.evaluate_ckpt(w, "JumpRelu", P, Xe)
        rs_f = p2.recon_stats(sae, Xe_f)
        out["fve_sink_filtered"] = rs_f["frac_var_explained"]; out["l0_sink_filtered"] = rs_f["l0"]
        out["layer"] = layer; out["sae_release"] = f"{REPO}/{rel}"
        R = dict(checkpoints={key: out})
        spec = c2.run_ckpt(p2, cw, P, R, key)
        out["c2_specificity"] = spec["summary"]
        res["checkpoints"][key] = out; res["full_rows"][key] = F
        ch = out["channels"]; s = spec["summary"]
        print(f"L{layer} {key} L0 {out['l0']:.1f} FVE {out['frac_var_explained']:.3f} (filtered {rs_f['frac_var_explained']:.3f}) | abs {out['absorption']:.3f} full {out['full_absorption']:.3f} "
              f"nfull {ch.get('n_full', 0)} | C1/C2/C3 {[round(ch.get(f'share_C{c}', float('nan')), 3) for c in (1, 2, 3)]} rest_full {ch.get('rest_full', float('nan')):.3f} "
              f"chance {ch.get('chance_explained', float('nan')):.3f} | FPRm-C2 {s['C2_fprm_recall_full']:.3f} wrong {s['wrong_recall_full']:.3f} "
              f"FPR main {s['fpr_main']:.4f} probe {s['fpr_probe_fprm']:.4f} | {out['seconds']:.0f}s", flush=True)
        json.dump(res, open(outp, "w"))
        del sae


def analyze():
    import v3_common as cw
    res = dict(layers={}, summary=[])
    for layer in SAES:
        f = os.path.join(cw.ROOT, f"results/v4_multilayer_L{layer}.json")
        if not os.path.exists(f):
            continue
        R = json.load(open(f)); R.pop("full_rows", None)
        res["layers"][str(layer)] = R
        for key, o in R["checkpoints"].items():
            ch = o["channels"]; s = o["c2_specificity"]
            res["summary"].append(dict(layer=layer, key=key, release=o["sae_release"], l0=o["l0"], fve=o["frac_var_explained"],
                                       fve_sink_filtered=o["fve_sink_filtered"], absorption=o["absorption"], full_absorption=o["full_absorption"],
                                       n_letters=o["n_letters"], n_full=ch.get("n_full", 0), share_C1=ch.get("share_C1"), share_C2=ch.get("share_C2"),
                                       share_C3=ch.get("share_C3"), share_ci=o["channels_ci"], rest_full=ch.get("rest_full"), rest_orth=ch.get("rest_orth"),
                                       probe_fires=ch.get("probe_fires"), chance_explained=ch.get("chance_explained"),
                                       C2_fprm_recall_full=s["C2_fprm_recall_full"], wrong_recall_full=s["wrong_recall_full"],
                                       fpr_main=s["fpr_main"], fpr_probe_fprm=s["fpr_probe_fprm"], f1_main=s["f1_main"]))
    # pooled over all multilayer SAEs
    S = res["summary"]
    nf = sum(r["n_full"] for r in S)
    if nf:
        res["pooled"] = {k: sum((r[k] or 0) * r["n_full"] for r in S) / nf for k in ("share_C1", "share_C2", "share_C3", "rest_full", "C2_fprm_recall_full", "wrong_recall_full")}
        res["pooled"]["n_full_total"] = nf; res["pooled"]["n_saes"] = len(S)
    json.dump(res, open(os.path.join(cw.ROOT, "results/v4_multilayer.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        analyze(); sys.exit()
    for L in (map(int, sys.argv[1:]) if len(sys.argv) > 1 else SAES):
        run_layer(L)
    analyze()

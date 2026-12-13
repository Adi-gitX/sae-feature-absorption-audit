"""V5 NNLS baseline-fairness consolidation (NO new inference: reads the stored Exp. 6 / Exp. 5 result files).

For every re-alignment SAE (8 L0-matched BatchTopK/JumpReLU, 4 Matryoshka, 4 ReLU [L0 not matched]) and beta in {0, .5, 1}:
  * L0 of the original SAE (beta = 0 raw), of the token-matched re-aligned support (raw) and after the NNLS refit;
    fraction of selected support entries zeroed by NNLS (1 - L0_refit / L0_raw); FVE (sink-filtered held-out tokens);
  * the beta = 0 + NNLS control (original encoder and support, magnitudes refit by the identical NNLS): its change in
    full absorption and FVE vs the original SAE, and the change of each beta > 0 refit vs this control;
  * R_main of refit rows is measured on the full-absorption events of the beta = 0 refit (same support as the original).
Plus the 65k Exp. 5 rows (baseline / semi_fista / mp_zero) on the same checkpoints, official main latents and absorption
prompts. NOTE: Exp. 5 FVE is on unfiltered generic tokens and Exp. 6 FVE on sink-filtered tokens, so FVE LEVELS are not
comparable across the two experiments; only within-experiment deltas are.
Usage: python experiments/v5_nnls_baseline_fairness.py -> results/v5_nnls_baseline_fairness.json"""
import os, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
J = lambda f: json.load(open(os.path.join(ROOT, "results", f)))
rows, out = [], dict(protocol=__doc__, source_files=["v4_encoder_realignment_pythia.json", "v4_encoder_realignment_gemma.json", "v4_pursuit_65k.json"])
for model in ["pythia", "gemma"]:
    R = J(f"v4_encoder_realignment_{model}.json")
    for key, v in R.items():
        arch = key.split("/")[1]
        grp = "relu_unmatched" if arch == "Standard" else ("matryoshka" if "Matryoshka" in arch else "matched")
        b0 = v["betas"]["0.0"]; r0 = b0["refit"]
        base = dict(l0=b0["l0"], fve=b0["fve"], full=b0["fixed"]["full_absorption"], n_full=b0["fixed"].get("n_base_full"))
        for beta in ["0.0", "0.5", "1.0"]:
            b = v["betas"][beta]; rf = b["refit"]
            rows.append(dict(model=model, ckpt=key, group=grp, beta=float(beta),
                             l0_orig=base["l0"], l0_raw=b["l0"], l0_refit=rf["l0"],
                             frac_support_zeroed_by_nnls=1 - rf["l0"] / b["l0"],
                             l0_refit_le_l0_orig=bool(rf["l0"] <= base["l0"] + 1e-9),
                             fve_orig=base["fve"], fve_raw=b["fve"], fve_refit=rf["fve"],
                             full_orig=base["full"], full_raw=b["fixed"]["full_absorption"], full_refit=rf["fixed"]["full_absorption"],
                             full_refit0=r0["fixed"]["full_absorption"],
                             d_full_refit_vs_orig=rf["fixed"]["full_absorption"] - base["full"],
                             d_full_refit_vs_refit0=rf["fixed"]["full_absorption"] - r0["fixed"]["full_absorption"],
                             d_fve_refit_vs_orig=rf["fve"] - base["fve"], d_fve_refit_vs_refit0=rf["fve"] - r0["fve"],
                             R_main_refit=rf["fixed"].get("restore_main_on_base_full"), R_main_raw=b["fixed"].get("restore_main_on_base_full"),
                             n_events_orig=base["n_full"], n_events_refit0=rf["fixed"].get("n_base_full"),
                             f1_orig=b0["fixed"]["main_f1"], f1_refit=rf["fixed"]["main_f1"]))
out["rows"] = rows
def agg(sel, k):
    xs = [r[k] for r in sel if r[k] is not None]
    return dict(n=len(xs), min=min(xs), max=max(xs), mean=sum(xs) / len(xs)) if xs else None
summ = {}
for grp in ["matched", "matryoshka", "relu_unmatched"]:
    for beta in [0.0, 0.5, 1.0]:
        sel = [r for r in rows if r["group"] == grp and r["beta"] == beta]
        summ[f"{grp}/beta{beta}"] = {k: agg(sel, k) for k in ["l0_orig", "l0_raw", "l0_refit", "frac_support_zeroed_by_nnls", "fve_orig", "fve_refit",
                                                             "d_fve_refit_vs_orig", "d_full_refit_vs_orig", "d_full_refit_vs_refit0", "R_main_refit", "R_main_raw"]}
        summ[f"{grp}/beta{beta}"]["all_l0_refit_le_l0_orig"] = all(r["l0_refit_le_l0_orig"] for r in sel)
out["summary"] = summ
P = J("v4_pursuit_65k.json")["rows"]
cmp_ = []
for r in rows:
    if r["group"] != "matched" or not r["ckpt"].startswith("65536") or r["beta"] == 0.0:
        continue
    pr = {q["mode"]: q for q in P if q["model"] == r["model"] and q["ckpt"] == r["ckpt"]}
    cmp_.append(dict(model=r["model"], ckpt=r["ckpt"], beta=r["beta"], realign_refit_R_main=r["R_main_refit"], realign_refit_d_full_vs_orig=r["d_full_refit_vs_orig"],
                     realign_refit_d_fve=r["d_fve_refit_vs_orig"], realign_refit_l0=r["l0_refit"], realign_l0_orig=r["l0_orig"],
                     **{f"{m}_{k}": pr[m][kk] for m in ["semi_fista", "mp_zero"] for k, kk in [("R_main", "restore"), ("l0", "l0"), ("l0_rel_err", "l0_rel_err")]},
                     **{f"{m}_d_full": pr[m]["fixed_full"] - pr["baseline"]["fixed_full"] for m in ["semi_fista", "mp_zero"]},
                     **{f"{m}_d_fve": pr[m]["fve"] - pr["baseline"]["fve"] for m in ["semi_fista", "mp_zero"]},
                     pursuit_baseline_full=pr["baseline"]["fixed_full"], realign_baseline_full=r["full_orig"]))
out["pursuit_comparison_65k"] = cmp_
json.dump(out, open(os.path.join(ROOT, "results/v5_nnls_baseline_fairness.json"), "w"), indent=1)
for k, s in summ.items():
    f = lambda q, sc=1: "%.3f-%.3f" % (s[q]["min"] * sc, s[q]["max"] * sc) if s[q] else "-"
    print(k, "L0orig", f("l0_orig"), "L0raw", f("l0_raw"), "L0refit", f("l0_refit"), "zeroed", f("frac_support_zeroed_by_nnls"), "FVEref", f("fve_refit"),
          "dFVE", f("d_fve_refit_vs_orig"), "dfull_orig", f("d_full_refit_vs_orig"), "dfull_r0", f("d_full_refit_vs_refit0"), "Rm", f("R_main_refit"), "le", s["all_l0_refit_le_l0_orig"])
for c in cmp_:
    print(c["model"], c["ckpt"], c["beta"], "Rm ra %.3f semi %.3f mp %.3f | dfull ra %+.3f semi %+.3f mp %+.3f | basefull %.4f/%.4f" % (c["realign_refit_R_main"], c["semi_fista_R_main"], c["mp_zero_R_main"], c["realign_refit_d_full_vs_orig"], c["semi_fista_d_full"], c["mp_zero_d_full"], c["pursuit_baseline_full"], c["realign_baseline_full"]))

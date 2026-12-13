"""V4-1 summary: per checkpoint, raw beta sweep + REFIT rows, deltas vs the beta=0 original SAE (raw) and vs the
beta=0 REFIT (support-matched magnitude refit baseline). Output: results/v4_encoder_realignment_summary.json."""
import os, json
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
out = dict(rows=[], per_checkpoint={}, aggregate={}, semantic={})
def row(m, k, beta, kind, b, ref):
    fx, rd = b["fixed"], b["rediscovered"]
    r = dict(model=m, ckpt=k, beta=float(beta), kind=kind, l0=b["l0"], fve=b["fve"],
             fixed_abs=fx["absorption"], fixed_full=fx["full_absorption"], fixed_f1=fx["main_f1"], fixed_tpr=fx["main_tpr"], fixed_fpr=fx["main_fpr"],
             red_abs=rd["absorption"], red_full=rd["full_absorption"], red_f1=rd["main_f1"],
             restore_fixed=fx.get("restore_main_on_base_full"), restore_red=rd.get("restore_main_on_base_full"))
    for key in ("fve", "fixed_full", "fixed_abs", "fixed_f1", "red_full", "red_abs", "red_f1"):
        r["d_" + key + "_vs_orig"] = r[key] - ref[key]
    return r
for m in ("pythia", "gemma"):
    D = json.load(open(os.path.join(ROOT, f"results/v4_encoder_realignment_{m}.json")))
    for k, v in D.items():
        base = None; rows = []
        for beta in sorted(v["betas"], key=float):
            b = v["betas"][beta]
            r = row(m, k, beta, "raw", b, base or {}) if base else None
            if base is None:
                tmp = dict(l0=b["l0"], fve=b["fve"], fixed_abs=b["fixed"]["absorption"], fixed_full=b["fixed"]["full_absorption"], fixed_f1=b["fixed"]["main_f1"],
                           red_abs=b["rediscovered"]["absorption"], red_full=b["rediscovered"]["full_absorption"], red_f1=b["rediscovered"]["main_f1"])
                base = tmp; r = row(m, k, beta, "raw", b, base)
            rows.append(r)
            if "refit" in b:
                rf = dict(b["refit"]); rows.append(row(m, k, beta, "refit", rf, base))
        ref0 = [r for r in rows if r["kind"] == "refit" and r["beta"] == 0.0]
        if ref0:
            for r in rows:
                if r["kind"] == "refit":
                    for key in ("fve", "fixed_full", "fixed_abs", "fixed_f1", "red_full", "red_abs", "red_f1"):
                        r["d_" + key + "_vs_refit0"] = r[key] - ref0[0][key]
        out["rows"] += rows
        out["per_checkpoint"][f"{m}/{k}"] = dict(p2_channels=v.get("p2_channels"), geometry=v.get("geometry"), base_cal_l0=v["base_cal_l0"])
def agg(sel):
    A = {}
    for kind in ("raw", "refit"):
        for beta in (0.25, 0.5, 0.75, 1.0):
            rr = [r for r in out["rows"] if sel(r) and r["kind"] == kind and r["beta"] == beta]
            if not rr: continue
            d = dict(n=len(rr))
            for key in ("fve", "fixed_full", "fixed_abs", "fixed_f1", "red_full", "red_abs", "red_f1"):
                x = np.array([r["d_" + key + "_vs_orig"] for r in rr]); d["mean_d_" + key] = float(x.mean())
                d["n_neg_d_" + key] = int((x < 0).sum())
            if kind == "refit":
                for key in ("fve", "fixed_full", "red_full", "fixed_f1"):
                    d["mean_d_" + key + "_vs_refit0"] = float(np.mean([r["d_" + key + "_vs_refit0"] for r in rr]))
            A[f"{kind}_beta{beta}"] = d
    return A
for g in ("pythia", "gemma", "all"):
    for w in ("16384", "65536", "all"):
        out["aggregate"][f"{g}/{w}"] = agg(lambda r, g=g, w=w: (g == "all" or r["model"] == g) and (w == "all" or r["ckpt"].startswith(w)))
        # Standard (ReLU) excluded: its re-aligned L0 is NOT matched (53 -> 29 -> 25 at 16k), so it is not an L0-matched comparison
        out["aggregate"][f"{g}/{w}/excl_Standard_L0_matched"] = agg(lambda r, g=g, w=w: (g == "all" or r["model"] == g) and (w == "all" or r["ckpt"].startswith(w)) and not r["ckpt"].endswith("Standard"))
        out["aggregate"][f"{g}/{w}/non_matryoshka_L0_matched"] = agg(lambda r, g=g, w=w: (g == "all" or r["model"] == g) and (w == "all" or r["ckpt"].startswith(w)) and r["ckpt"].split("/")[1] in ("BatchTopK", "JumpRelu"))
for j in ("semantic_pythia", "semantic_gemma"):
    p = os.path.join(ROOT, f"results/v4_encoder_realignment_{j}.json")
    if os.path.exists(p):
        out["semantic"][j] = json.load(open(p))
out["notes"] = ["Standard (ReLU) rows: L0 not matched under re-alignment -> excluded from *_L0_matched aggregates.",
  "REFIT rows: NNLS on the selected support zeroes some latents, so REFIT L0 is 0.3-6 below the raw L0 (e.g. 38.2 -> 35.4 / 33.3).",
  "d_*_vs_orig: difference to beta=0 raw (original SAE). d_*_vs_refit0: difference to beta=0 REFIT (magnitude-refit baseline)."]
json.dump(out, open(os.path.join(ROOT, "results/v4_encoder_realignment_summary.json"), "w"), indent=1)
for g, A in out["aggregate"].items():
    for kk, d in A.items():
        print(g, kk, "n", d["n"], "dFVE %+.3f dFixedFull %+.3f (neg %d) dRedFull %+.3f (neg %d) dFixedF1 %+.3f dRedF1 %+.3f" % (
            d["mean_d_fve"], d["mean_d_fixed_full"], d["n_neg_d_fixed_full"], d["mean_d_red_full"], d["n_neg_d_red_full"], d["mean_d_fixed_f1"], d["mean_d_red_f1"]),
            ("| vs refit0 dFVE %+.3f dFixedFull %+.3f dRedFull %+.3f" % (d["mean_d_fve_vs_refit0"], d["mean_d_fixed_full_vs_refit0"], d["mean_d_red_full_vs_refit0"])) if "mean_d_fve_vs_refit0" in d else "")

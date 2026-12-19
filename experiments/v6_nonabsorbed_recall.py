"""Recall of the FPR-matched parent probe on non-absorbed prompts of the same letter (baseline for the
FPR-matched C2 recall on full-absorption events). Derived exactly from the per-letter counts stored by
experiments/v3_c2_specificity.py (results/v3_c2_specificity.json): same probe, same threshold tau,
same prompts. No model or SAE is re-run.
  tp_all   = probe_fprm.tpr * n_pos             (hits on all evaluable prompts of letter L)
  hits on main-firing prompts      = tp_all - hits_silent ;  n = n_pos - n_silent
  hits on non-full prompts         = tp_all - hits_full   ;  n = n_pos - n_full
  hits on silent, not-full prompts = hits_silent - hits_full ; n = n_silent - n_full
Per SAE we pool over letters; family values are means over SAEs with a 10,000-resample bootstrap CI over SAEs
(seed 0), as in the paper."""
import json, numpy as np, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
def mean_ci(v, n_boot=10000, seed=0):
    v = np.asarray(v, float); rng = np.random.default_rng(seed)
    bs = rng.choice(v, (n_boot, len(v))).mean(1)
    return dict(mean=float(v.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), min=float(v.min()), max=float(v.max()))
out = {}
for model in ("pythia", "gemma"):
    C = json.load(open(os.path.join(ROOT, "results/v3_c2_specificity.json")))["checkpoints"]
    R = {k.split("/", 1)[1]: v for k, v in C.items() if k.startswith(model + "/")}
    rows = {}
    maxdev = 0.0
    for key, v in R.items():
        T = dict(full=[0, 0], fire=[0, 0], nonfull=[0, 0], silent_nonfull=[0, 0], allpos=[0, 0], wrong_full=[0, 0])
        for L, d in v["per_letter"].items():
            x = d["probe_fprm"]["tpr"] * d["n_pos"]; tp = int(round(x)); maxdev = max(maxdev, abs(x - tp))
            hf, hs = d["probe_fprm"]["hits_full"], d["probe_fprm"]["hits_silent"]
            T["full"][0] += hf; T["full"][1] += d["n_full"]
            T["fire"][0] += tp - hs; T["fire"][1] += d["n_pos"] - d["n_silent"]
            T["nonfull"][0] += tp - hf; T["nonfull"][1] += d["n_pos"] - d["n_full"]
            T["silent_nonfull"][0] += hs - hf; T["silent_nonfull"][1] += d["n_silent"] - d["n_full"]
            T["allpos"][0] += tp; T["allpos"][1] += d["n_pos"]
            T["wrong_full"][0] += d["wrong"]["hits_full"]; T["wrong_full"][1] += d["n_full"]
        rows[key] = {k: dict(hits=a, n=b, rate=(a / b if b else None)) for k, (a, b) in T.items()}
        rows[key]["stored_C2_fprm_recall_full"] = v["summary"]["C2_fprm_recall_full"]
    agg = {k: mean_ci([r[k]["rate"] for r in rows.values() if r[k]["rate"] is not None]) for k in ("full", "fire", "nonfull", "silent_nonfull", "allpos", "wrong_full")}
    out[model] = dict(per_sae=rows, mean_over_saes=agg, max_rounding_dev=maxdev,
                      n_sae_fire_ge_full=int(sum(r["fire"]["rate"] >= r["full"]["rate"] for r in rows.values())),
                      n_sae=len(rows))
json.dump(out, open(os.path.join(ROOT, "results/v6_nonabsorbed_recall.json"), "w"), indent=1)
for m in out:
    print(m, "n_sae", out[m]["n_sae"], "rounding dev", round(out[m]["max_rounding_dev"], 6), "SAEs with fire-recall >= full-recall:", out[m]["n_sae_fire_ge_full"])
    for k, a in out[m]["mean_over_saes"].items():
        print("  %-15s mean %.1f%% [%.1f, %.1f] min %.1f max %.1f" % (k, 100*a["mean"], 100*a["lo"], 100*a["hi"], 100*a["min"], 100*a["max"]))
    for key, r in out[m]["per_sae"].items():
        print("   %-22s full %5.1f (n=%d) | main-firing %5.1f (n=%d) | non-full %5.1f | silent-not-full %5.1f (n=%d) | stored %.3f" % (key, 100*r["full"]["rate"], r["full"]["n"], 100*r["fire"]["rate"], r["fire"]["n"], 100*r["nonfull"]["rate"], 100*(r["silent_nonfull"]["rate"] or 0), r["silent_nonfull"]["n"], r["stored_C2_fprm_recall_full"]))

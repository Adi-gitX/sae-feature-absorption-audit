"""V5-2: paired letter-level bootstrap 95% CIs (2,000 resamples, seed 0) for the v4/v5 headline effects.
Unit of resampling = letter (first-letter task; N = evaluable letters per checkpoint, 22 Pythia / 26 Gemma) or category
(semantic task; N = evaluable categories). Resampling is PAIRED: the same resampled letters enter both arms.
  * re-alignment + NNLS refit (and raw) vs the beta = 0 read-out of the same family:
      delta_full = mean_L [full_L(beta) - full_L(0)]  (macro mean over letters, exactly as SAEBench / our point estimates);
      restoration R_main = sum_L restored_L / sum_L base_full_L (pooled over events, exactly as the point estimate).
    Sources: results/v4_encoder_realignment_{pythia,gemma}.json (per-letter full rates) and
             results/v5_realign_letter_events_{pythia,gemma}.json (per-letter restored counts; reproduction-checked vs v4).
  * 65k frozen-decoder pursuit (semi_fista, mp_zero, fista_zero where run) vs baseline: delta_full and ratio of macro means.
    Sources: results/v3_pursuit_{pythia,gemma}.json, results/v4_pursuit_pythia_65k_matryoshka.json.
  * semantic-hierarchy refit: results/v5_semantic_refit.json (per-category full rates and restored counts).
Pooled rows average the per-checkpoint statistic over checkpoints inside each bootstrap replicate (letters resampled
independently per checkpoint). Output: results/v5_bootstrap_cis.json"""
import os, json
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
B, SEED = 2000, 0
MATCHED = ["pythia/16384/BatchTopK", "pythia/16384/JumpRelu", "pythia/65536/BatchTopK", "pythia/65536/JumpRelu",
           "gemma/16384/BatchTopK", "gemma/16384/JumpRelu", "gemma/65536/BatchTopK", "gemma/65536/JumpRelu"]
MATRYOSHKA = ["pythia/16384/MatryoshkaBatchTopK", "pythia/65536/MatryoshkaBatchTopK", "gemma/16384/MatryoshkaBatchTopK", "gemma/65536/MatryoshkaBatchTopK"]


def J(p):
    return json.load(open(os.path.join(ROOT, p)))


def ci(v):
    v = np.asarray(v, float)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def summarize(point, reps):
    reps = np.asarray(reps, float)
    return dict(point=float(point), ci95=ci(reps), boot_se=float(reps.std(ddof=1)),
                frac_reps_below_zero=float((reps < 0).mean()), frac_reps_above_zero=float((reps > 0).mean()))


class Paired:
    """letters x arms arrays; idx = bootstrap index matrix [B, N]."""
    def __init__(self, units, seed):
        self.units = list(units)
        self.idx = np.random.default_rng(seed).integers(0, len(self.units), (B, len(self.units)))

    def delta_full(self, f0, f1):
        a = np.array([f1[u] - f0[u] for u in self.units])
        return a.mean(), a[self.idx].mean(1)

    def ratio_full(self, f0, f1):
        a0 = np.array([f0[u] for u in self.units]); a1 = np.array([f1[u] for u in self.units])
        return (a1.mean() + 1e-9) / (a0.mean() + 1e-9), (a1[self.idx].mean(1) + 1e-9) / (a0[self.idx].mean(1) + 1e-9)

    def restore(self, bf, rs):
        n = np.array([bf[u] for u in self.units], float); r = np.array([rs[u] for u in self.units], float)
        return r.sum() / max(1, n.sum()), r[self.idx].sum(1) / np.maximum(1, n[self.idx].sum(1))


def realign_letter():
    out, reps_pool = {}, {}
    for model in ("pythia", "gemma"):
        V4 = J(f"results/v4_encoder_realignment_{model}.json")
        evp = os.path.join(ROOT, f"results/v5_realign_letter_events_{model}.json")
        EV = json.load(open(evp)) if os.path.exists(evp) else {}
        for k, v in V4.items():
            key = f"{model}/{k}"
            if "Standard" in k:
                continue
            for mode in ("refit", "raw"):
                g = (lambda b: v["betas"][b]["refit"]["fixed"]) if mode == "refit" else (lambda b: v["betas"][b]["fixed"])
                if mode == "refit" and "refit" not in v["betas"]["0.0"]:
                    continue
                f0 = {L: x["full_rate"] for L, x in g("0.0")["per_class"].items()}
                P = Paired(sorted(f0), SEED)
                for beta in ("0.5", "1.0"):
                    f1 = {L: x["full_rate"] for L, x in g(beta)["per_class"].items()}
                    assert set(f1) == set(f0)
                    pt, rp = P.delta_full(f0, f1)
                    row = dict(n_letters=len(f0), delta_full=summarize(pt, rp),
                               full_base=float(np.mean(list(f0.values()))), full_beta=float(np.mean(list(f1.values()))))
                    assert abs(row["full_base"] - g("0.0")["full_absorption"]) < 1e-9 and abs(row["full_beta"] - g(beta)["full_absorption"]) < 1e-9
                    reps_pool.setdefault((mode, beta, "delta_full", "matched" if key in MATCHED else "matryoshka"), []).append((pt, rp))
                    e = EV.get(k, {}).get("betas", {}).get(beta, {}).get(mode)
                    if e:
                        pr = e["per_letter_restore"]
                        bf = {L: pr[L]["n_base_full"] for L in pr}; rs = {L: pr[L]["n_restored"] for L in pr}
                        P2 = Paired(sorted(bf), SEED)
                        pt2, rp2 = P2.restore(bf, rs)
                        row["restore"] = summarize(pt2, rp2)
                        row["restore_v4_point"] = g(beta).get("restore_main_on_base_full")
                        row["restore_matches_v4"] = bool(abs(pt2 - (row["restore_v4_point"] or -1)) < 1e-9)
                        row["n_base_full"] = int(sum(bf.values()))
                        reps_pool.setdefault((mode, beta, "restore", "matched" if key in MATCHED else "matryoshka"), []).append((pt2, rp2))
                    out[f"{key}/{mode}/beta{beta}"] = row
    pooled = {}
    for (mode, beta, stat, grp), lst in reps_pool.items():
        pts = np.array([p for p, _ in lst]); R = np.stack([r for _, r in lst])
        pooled[f"{grp}/{mode}/beta{beta}/{stat}"] = dict(n_checkpoints=len(lst), **summarize(pts.mean(), R.mean(0)),
                                                       n_ckpt_ci_excludes_zero=int(sum((np.percentile(r, 97.5) < 0) or (np.percentile(r, 2.5) > 0) for _, r in lst)))
    return out, pooled


def pursuit():
    srcs = {"pythia": ["results/v3_pursuit_pythia.json", "results/v4_pursuit_pythia_65k_matryoshka.json"], "gemma": ["results/v3_pursuit_gemma.json"]}
    out, pool = {}, {}
    for model, fs in srcs.items():
        for f in fs:
            for k, v in J(f).items():
                if not k.startswith("65536/") or "Standard" in k:
                    continue
                key = f"{model}/{k}"
                b = {L: x["full_rate"] for L, x in v["modes"]["baseline"]["fixed"]["per_letter"].items()}
                P = Paired(sorted(b), SEED)
                for mode in ("semi_fista", "mp_zero", "fista_zero"):
                    if mode not in v["modes"]:
                        continue
                    f1 = {L: x["full_rate"] for L, x in v["modes"][mode]["fixed"]["per_letter"].items()}
                    assert set(f1) == set(b)
                    pt, rp = P.delta_full(b, f1); pr, rr = P.ratio_full(b, f1)
                    out[f"{key}/{mode}"] = dict(n_letters=len(b), delta_full=summarize(pt, rp), ratio_full=summarize(pr, rr),
                                                restore_point=v["modes"][mode]["fixed"].get("restore_main_on_base_full"))
                    pool.setdefault(mode, []).append((pt, rp, pr, rr))
    pooled = {}
    for mode, lst in pool.items():
        pooled[mode] = dict(n_checkpoints=len(lst),
                            delta_full=summarize(np.mean([x[0] for x in lst]), np.stack([x[1] for x in lst]).mean(0)),
                            n_ckpt_delta_ci_above_zero=int(sum(np.percentile(x[1], 2.5) > 0 for x in lst)),
                            n_ckpt_delta_ci_below_zero=int(sum(np.percentile(x[1], 97.5) < 0 for x in lst)),
                            min_ratio_ci_low=float(min(np.percentile(x[3], 2.5) for x in lst)))
    return out, pooled


def semantic():
    p = os.path.join(ROOT, "results/v5_semantic_refit.json")
    if not os.path.exists(p):
        return {}, {}
    S = J("results/v5_semantic_refit.json")["checkpoints"]
    out, pool = {}, {}
    for key, v in S.items():
        for mode in ("raw", "refit"):
            g = lambda b: v["betas"][b][mode]
            f0 = {c: x["full_rate"] for c, x in g("0.0")["fixed"]["per_class"].items()}
            P = Paired(sorted(f0), SEED)
            for beta in ("0.5", "1.0"):
                f1 = {c: x["full_rate"] for c, x in g(beta)["fixed"]["per_class"].items()}
                pt, rp = P.delta_full(f0, f1)
                pr_ = g(beta)["per_class_restore"]
                bf = {c: pr_[c]["n_base_full"] for c in pr_}; rs = {c: pr_[c]["n_restored"] for c in pr_}
                pt2, rp2 = Paired(sorted(bf), SEED).restore(bf, rs)
                out[f"{key}/{mode}/beta{beta}"] = dict(n_categories=len(f0), delta_full=summarize(pt, rp), restore=summarize(pt2, rp2),
                                                       n_base_full=int(sum(bf.values())))
                grp = "matryoshka" if "Matryoshka" in key else "nonmatryoshka"
                pool.setdefault(f"{grp}/{mode}/beta{beta}", []).append((pt, rp, pt2, rp2))
    pooled = {k: dict(n_checkpoints=len(l), delta_full=summarize(np.mean([x[0] for x in l]), np.stack([x[1] for x in l]).mean(0)),
                      restore=summarize(np.mean([x[2] for x in l]), np.stack([x[3] for x in l]).mean(0))) for k, l in pool.items()}
    return out, pooled


if __name__ == "__main__":
    ra, rap = realign_letter(); pu, pup = pursuit(); se, sep = semantic()
    res = dict(protocol=dict(n_boot=B, seed=SEED, unit="letter (first-letter) / category (semantic)", paired=True),
               realign_letter=ra, realign_letter_pooled=rap, pursuit_65k=pu, pursuit_65k_pooled=pup, semantic_refit=se, semantic_refit_pooled=sep)
    json.dump(res, open(os.path.join(ROOT, "results/v5_bootstrap_cis.json"), "w"), indent=1)
    for k, v in rap.items():
        print("REALIGN", k, "%.4f [%.4f, %.4f]" % (v["point"], *v["ci95"]), "excl0", v["n_ckpt_ci_excludes_zero"], "/", v["n_checkpoints"])
    for k, v in pup.items():
        print("PURSUIT", k, "dfull %.4f [%.4f, %.4f]" % (v["delta_full"]["point"], *v["delta_full"]["ci95"]), "up", v["n_ckpt_delta_ci_above_zero"], "down", v["n_ckpt_delta_ci_below_zero"], "/", v["n_checkpoints"])
    for k, v in sep.items():
        print("SEM", k, "dfull %.4f [%.4f, %.4f]" % (v["delta_full"]["point"], *v["delta_full"]["ci95"]), "restore %.4f [%.4f, %.4f]" % (v["restore"]["point"], *v["restore"]["ci95"]))

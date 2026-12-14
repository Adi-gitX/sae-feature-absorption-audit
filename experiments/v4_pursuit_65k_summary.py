"""V4-2: frozen summary of the 65k frozen-decoder pursuit rows (baseline / semi_fista / mp_zero, plus fista_zero where run)
on Pythia-160M L8 and Gemma-2-2B L12 official SAEBench checkpoints. Sources: results/v3_pursuit_{pythia,gemma}.json
(V3-2 workers, finished after an earlier snapshot of the results) and results/v4_pursuit_pythia_65k_matryoshka.json (V4-2 completion
run of the same code, MODES=baseline,semi_fista,mp_zero). Output: results/v4_pursuit_65k.json."""
import os, json
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
src = {"pythia": ["results/v3_pursuit_pythia.json", "results/v4_pursuit_pythia_65k_matryoshka.json"], "gemma": ["results/v3_pursuit_gemma.json"]}
out = dict(rows=[], checkpoints={})
for m, fs in src.items():
    for f in fs:
        p = os.path.join(ROOT, f)
        if not os.path.exists(p):
            continue
        for k, v in json.load(open(p)).items():
            if not k.startswith("65536/") or k.endswith("Standard"):
                continue
            out["checkpoints"][f"{m}/{k}"] = dict(source=f, p2_channels=v.get("p2_channels"), base_cal_l0=v["base_cal_l0"])
            b = v["modes"]["baseline"]
            for mode, r in v["modes"].items():
                out["rows"].append(dict(model=m, ckpt=k, mode=mode, l0=r["l0"], l0_rel_err=r["l0_rel_err"], fve=r["fve"], dfve=r["fve"] - b["fve"],
                                        fixed_abs=r["fixed"]["absorption"], fixed_full=r["fixed"]["full_absorption"],
                                        red_abs=r["rediscovered"]["absorption"], red_full=r["rediscovered"]["full_absorption"],
                                        ratio_full_fixed=(r["fixed"]["full_absorption"] + 1e-9) / (b["fixed"]["full_absorption"] + 1e-9),
                                        restore=r["fixed"].get("restore_main_on_base_full"), jaccard=r["split_jaccard_vs_fixed"],
                                        l0_absorption_prompts=r["l0_absorption_prompts"], lam=r["calibration"].get("lam")))
json.dump(out, open(os.path.join(ROOT, "results/v4_pursuit_65k.json"), "w"), indent=1)
for r in out["rows"]:
    print("%-6s %-26s %-10s L0 %5.1f (err %.3f) FVE %.3f (d %+.3f) | fixed abs %.3f full %.3f (x%.2f) restore %s | red abs %.3f full %.3f" % (
        r["model"], r["ckpt"], r["mode"], r["l0"], r["l0_rel_err"], r["fve"], r["dfve"], r["fixed_abs"], r["fixed_full"], r["ratio_full_fixed"],
        "%.3f" % r["restore"] if r["restore"] is not None else "  -  ", r["red_abs"], r["red_full"]))

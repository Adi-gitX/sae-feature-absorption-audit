"""v2 suite: (1) lambda selection on validation seeds, (2) 30-seed Gate-1 causal controls,
(3) mid-training interventions, (4) 10-seed strength sweeps.  Each stage writes results/v2_*.json."""
import sys, os, json, time
sys.path.insert(0, ".")
from experiments.common import VAL, TEST30, GRIDS, run_many, select

stage = sys.argv[1] if len(sys.argv) > 1 else "all"
os.makedirs("results", exist_ok=True)


def save(name, obj):
    json.dump(obj, open(f"results/{name}.json", "w"))


t0 = time.time()
if stage in ("tune", "all"):
    jobs = [dict(method="BatchTopK", seed=s) for s in VAL]
    for meth, grid in GRIDS.items():
        jobs += [dict(method=meth, seed=s, ortho=l) for l in grid for s in VAL]
    rs = run_many(jobs)
    sel, base, means = select(rs)
    save("v2_tuning", dict(runs=rs, selected=sel, val_btk_fvu=base, means=means))
    print("tune done", round(time.time() - t0), sel, flush=True)

sel = json.load(open("results/v2_tuning.json"))["selected"]
lam = sel["CoDI"]
GATE1 = {"BatchTopK": None, "CoDI": lam, "ExDI": lam, "UniDI": lam, "UniDI_matched": lam, "ExDI_matched": lam,
         "CoDI_shuffled": lam, "CoDI_shuffled_gm": lam, "CoDI_freq": lam, "CoDI_frozen": lam,
         "OrtSAE": sel["OrtSAE"], "C2R": sel["C2R"]}

if stage in ("gate1", "all"):
    jobs = [dict(method=m, seed=s, ortho=l, log_every=125) for m, l in GATE1.items() for s in TEST30]
    rs = run_many(jobs)
    save("v2_gate1", dict(runs=rs, lambdas=GATE1))
    print("gate1 done", round(time.time() - t0), flush=True)

if stage in ("interv", "all"):
    SW = 1250
    scheds = {"BTK->CoDI": [(0, "BatchTopK"), (SW, "CoDI")], "CoDI->BTK": [(0, "CoDI"), (SW, "BatchTopK")],
              "CoDI->Shuffled": [(0, "CoDI"), (SW, "CoDI_shuffled_gm")], "UniDI_matched->CoDI": [(0, "UniDI_matched"), (SW, "CoDI")]}
    jobs = [dict(method="CoDI", seed=s, ortho=lam, log_every=125, schedule=sc, tag=name)
            for name, sc in scheds.items() for s in TEST30]
    rs = run_many(jobs)
    save("v2_interventions", dict(runs=rs, switch_step=SW, schedules={k: v for k, v in scheds.items()}))
    print("interv done", round(time.time() - t0), flush=True)

if stage in ("sweep", "all"):
    seeds = list(range(10))
    jobs = []
    for meth, grid in GRIDS.items():
        jobs += [dict(method=meth, seed=s, ortho=l, tag=f"{meth}@{l}") for l in grid for s in seeds]
    jobs += [dict(method="Matryoshka", seed=s) for s in seeds]
    rs = run_many(jobs)
    save("v2_sweep", dict(runs=rs))
    print("sweep done", round(time.time() - t0), flush=True)

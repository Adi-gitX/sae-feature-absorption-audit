"""Evergreen B3 (stage 1): re-train the Phase-4 Pythia-160M BatchTopK and CoDI SAEs with the EXACT Phase-4 protocol
(phase4/run.py train_eval, same seeds, same lambda, STEPS=1600) and save checkpoints so the r_ij diagnostic can
inspect them. CE-loss evaluation is skipped (not needed for the diagnostic; it needs the LM forward pass).
Reproduction of the stored Phase-4 absorption/FVU numbers is checked in evergreen_pythia_rij.py.
Usage: STEPS=1600 python experiments/evergreen_pythia_train.py [seeds...]"""
import sys, os, json
os.environ.setdefault("STEPS", "1600")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "phase4")); sys.path.insert(0, ROOT)
import numpy as np
import torch
import multiprocessing as mp
import run as P4

CK = os.path.join(ROOT, "evergreen_ckpt")
os.makedirs(CK, exist_ok=True)


def job(j):
    r = P4.train_eval(j)
    r.pop("per_letter", None)
    return r


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2, 3, 4]
    C = P4.C
    meta = json.load(open(f"{C}/meta.json"))
    P4.G.update(meta=meta, scale=meta["scale"], X=np.load(f"{C}/train_acts.npy", mmap_mode="r"),
                E=np.load(f"{C}/eval_acts.npy", mmap_mode="r"), P=torch.load(f"{C}/probe_data.pt"))
    P4.ce_eval = lambda sae, s: dict(ce_recovered=float("nan"), ce_sae=float("nan"))  # CE skipped
    lam = json.load(open(os.path.join(ROOT, "results/phase4_tune.json")))["selected"]["CoDI"]
    assert P4.CFG["steps"] == 1600 and P4.CFG["m"] == 2048, P4.CFG
    jobs = [dict(method=m, seed=s, ortho=(lam if m == "CoDI" else 0.0), save=f"{CK}/pythia_{m}_s{s}.pt")
            for m in ["CoDI", "BatchTopK"] for s in seeds]
    with mp.get_context("fork").Pool(int(os.environ.get("PROCS", 5))) as pool:
        rs = pool.map(job, jobs, chunksize=1)
    json.dump(dict(cfg=P4.CFG, lambda_codi=lam, runs=rs), open(f"{CK}/train_summary.json", "w"), indent=1)
    print("done", flush=True)

"""Shared helpers for the v3 experiments (V3-1 C2 specificity, V3-2 frozen-decoder pursuit, V3-3 semantic hierarchy).
Reuses the cached SAEBench-faithful probing data, cached activations, official SAEBench checkpoints and the stored
official-run k-sparse split latents from results/confirmatory_p2_saebench{,_gemma}.json. No SAE is trained."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "phase4"))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "phase4_cache", "hf"))
import numpy as np
import torch


def setup(model):
    """model in {pythia, gemma}. Must be called before importing confirmatory_p2_saebench (it reads MODEL_TAG)."""
    os.environ["MODEL_TAG"] = model
    torch.set_num_threads(int(os.environ.get("THREADS", 8)))
    import experiments.confirmatory_p2_saebench as p2
    return p2


def load_data(model):
    if model == "pythia":
        P = torch.load(os.path.join(ROOT, "phase4_cache/probe_data.pt"))
        Xe = torch.from_numpy(np.asarray(np.load(os.path.join(ROOT, "phase4_cache/eval_acts.npy"), mmap_mode="r")[:20000], dtype=np.float32))
        R = json.load(open(os.path.join(ROOT, "results/confirmatory_p2_saebench.json")))
    else:
        P = torch.load(os.path.join(ROOT, "confirm_cache/gemma/probe_data.pt"))
        Xe = torch.load(os.path.join(ROOT, "confirm_cache/gemma/eval_acts.pt")).float()
        R = json.load(open(os.path.join(ROOT, "results/confirmatory_p2_saebench_gemma.json")))
    return P, Xe, R


def ckpt_list(R):
    return list(R["checkpoints"].keys())     # "width/arch"


def parse_key(key):
    w, a = key.split("/")
    return int(np.log2(int(w))), a


def mean_ci(v, n_boot=10000, seed=0):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return dict(n=0)
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, (n_boot, len(v))).mean(1)
    return dict(n=int(len(v)), mean=float(v.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                min=float(v.min()), max=float(v.max()), median=float(np.median(v)))

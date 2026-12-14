"""Validation: SAEBench absorption via the dense port of the SAEBench adapter (absorption.evaluate_absorption; not included, see README.md) vs the sparse
k-sparse-probing path of experiments/confirmatory_p2_saebench.py, on the official 4k BatchTopK and TopK checkpoints."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "phase4"))
import torch
import experiments.confirmatory_p2_saebench as Q
try:
    import absorption as AB
except ImportError:  # the SAEBench adapter is not included (README.md, "SAEBench adapter")
    from saebench_constants import ADAPTER_MISSING
    raise SystemExit(ADAPTER_MISSING)
torch.set_num_threads(3)
P = torch.load(os.path.join(ROOT, "phase4_cache/probe_data.pt"))
out = {}
for arch in ["BatchTopK", "TopK"]:
    s = Q.load_sae(12, arch)
    class Ad:
        W_dec = s.W
        def encode(self, X): return s.encode(X)
    r = AB.evaluate_absorption(Ad(), 1.0, P)
    out[arch] = dict(absorption=r["absorption"], full_absorption=r["full_absorption"], mean_split=r["mean_num_split_feats"])
    print(arch, out[arch], flush=True)
json.dump(out, open(os.path.join(ROOT, "results/confirmatory_dense_port_check.json"), "w"), indent=1)

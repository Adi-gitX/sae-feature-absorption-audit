"""Hyperparameter selection on held-out validation seeds (100-102), disjoint from test seeds."""
import sys, json, time
sys.path.insert(0, ".")
from src.parallel import run_many
VAL = [100, 101, 102]
jobs = []
for l1 in [0.1, 0.2, 0.4, 0.8]:
    jobs += [dict(method="ReLU-L1", seed=s, l1=l1) for s in VAL]
for m in ["OrthoUniform", "CoDI", "ExDI"]:
    for lam in [0.1, 0.3, 1.0, 3.0]:
        jobs += [dict(method=m, seed=s, ortho=lam) for s in VAL]
for lam in [0.003, 0.01, 0.03, 0.1, 0.3]:
    jobs += [dict(method="C2R", seed=s, ortho=lam) for s in VAL]
for lam in [0.3, 1.0]:
    jobs += [dict(method="Matryoshka+CoDI", seed=s, ortho=lam) for s in VAL]
jobs += [dict(method="BatchTopK", seed=s) for s in VAL]
jobs += [dict(method="Matryoshka", seed=s) for s in VAL]
t = time.time()
rs = run_many(jobs)
json.dump(rs, open("results/tuning_raw.json", "w"), indent=1)
print("wall", round(time.time() - t, 1), "runs", len(rs))

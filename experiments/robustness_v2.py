"""Robustness of the Gate-1 contrasts to dictionary width and data statistics (10 seeds each).
lambda is CoDI's validation-selected value; controls are gradient-norm matched to CoDI as in Gate 1."""
import sys, json
sys.path.insert(0, ".")
from experiments.common import run_many

lam = json.load(open("results/v2_tuning.json"))["selected"]["CoDI"]
CONDS = {"m=96": dict(m=96), "m=256": dict(m=256), "rho=0.3": dict(data_overrides=dict(pair_rho=0.3)),
         "p(child|parent)=0.6": dict(data_overrides=dict(p_child_given_parent=0.6))}
ARMS = {"BatchTopK": None, "CoDI": lam, "CoDI_shuffled_gm": lam, "UniDI_matched": lam}
jobs = [dict(method=a, seed=s, ortho=l, tag=f"{c}|{a}", **kw) for c, kw in CONDS.items() for a, l in ARMS.items() for s in range(10)]
rs = run_many(jobs)
json.dump(dict(runs=rs, conditions=list(CONDS), arms=list(ARMS)), open("results/v2_robustness.json", "w"))
print("robustness done", len(rs))

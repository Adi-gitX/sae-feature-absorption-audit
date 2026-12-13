"""OrtSAE's selected strength (2.5) hit the top of its validation grid, so the grid is extended
({5, 10, 25}) with the same pre-declared rule; if a larger value is selected, the 30-seed OrtSAE test runs are
replaced. The extension is reported in the paper (Appendix)."""
import sys, json, time
sys.path.insert(0, ".")
from experiments.common import VAL, TEST30, run_many, select

T = json.load(open("results/v2_tuning.json"))
ext = [5.0, 10.0, 25.0]
jobs = [dict(method="OrtSAE", seed=s, ortho=l) for l in ext for s in VAL]
rs = run_many(jobs)
T["runs"] += rs
sel, base, means = select(T["runs"])
old = T["selected"]["OrtSAE"]
T.update(selected=sel, val_btk_fvu=base, means=means, ortsae_grid_extended=ext, ortsae_selected_before_extension=old)
json.dump(T, open("results/v2_tuning.json", "w"))
print("OrtSAE selection", old, "->", sel["OrtSAE"], flush=True)
G = json.load(open("results/v2_gate1.json"))
if sel["OrtSAE"] != old:
    new = run_many([dict(method="OrtSAE", seed=s, ortho=sel["OrtSAE"], log_every=125) for s in TEST30])
    G["runs"] = [r for r in G["runs"] if r["method"] != "OrtSAE"] + new
    G["lambdas"]["OrtSAE"] = sel["OrtSAE"]
    json.dump(G, open("results/v2_gate1.json", "w"))
S = json.load(open("results/v2_sweep.json"))
S["runs"] += run_many([dict(method="OrtSAE", seed=s, ortho=l, tag=f"OrtSAE@{l}") for l in ext for s in range(10)])
json.dump(S, open("results/v2_sweep.json", "w"))
print("done", flush=True)

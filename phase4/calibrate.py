"""Pre-specified lambda-grid calibration (validation seed only). For each penalty we measure the ratio
R = ||grad_{W_dec} Omega|| / ||grad_{W_dec} reconstruction|| on a BatchTopK SAE after 300 steps, in the synthetic
setting and on Pythia activations, and centre the real-LM grid at lambda_syn * R_syn / R_real (grid = centre x
{0.3, 1, 3, 10}), where lambda_syn is the synthetic validation-selected strength."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import torch
from fast_sae import FastSAE
from src.data import DataConfig, SyntheticSuperposition
torch.set_num_threads(4)
MODES = {"CoDI": "codi", "OrtSAE": "ortsae", "C2R": "c2r"}


def ratios(sae, batches):
    out = {k: [] for k in MODES}
    for x in batches:
        f = sae.encode(x, train=True); sae.update_stats_full(f) if False else None
        rec = (sae.decode(f) - x).pow(2).sum(-1).mean()
        g_rec = torch.autograd.grad(rec, sae.W_dec, retain_graph=True)[0].norm()
        for k, mode in MODES.items():
            pen = sae.penalty(f, mode) if mode != "codi" else sae.incoherence("codi")
            g = torch.autograd.grad(pen, sae.W_dec, retain_graph=True)[0].norm()
            out[k].append(float(g / g_rec))
    return {k: float(np.mean(v)) for k, v in out.items()}


def train_btk(sae, sample, steps=300, lr=1e-3):
    sae.ortho_mode = "codi"; sae.ortho = 0.0           # 'codi' so that co-firing statistics are collected
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    for _ in range(steps):
        loss, _ = sae.loss(sample()); opt.zero_grad(); loss.backward(); opt.step(); sae.normalize_decoder()
    return sae


torch.manual_seed(100)
data = SyntheticSuperposition(DataConfig(seed=1100))
g = torch.Generator().manual_seed(10_100)
syn = train_btk(FastSAE(64, 128, kind="batchtopk", k=5, ortho_mode="codi", gen=torch.Generator().manual_seed(100)),
                lambda: data.sample(1024, g)[0], lr=3e-3)
R_syn = ratios(syn, [data.sample(1024, g)[0] for _ in range(5)])
lam_syn = json.load(open(os.path.join(HERE, "..", "results", "v2_tuning.json")))["selected"]
out = dict(R_syn=R_syn, lam_syn={k: lam_syn[k] for k in MODES})
if len(sys.argv) > 1 and sys.argv[1] == "real":
    C = os.path.join(HERE, "..", "phase4_cache")
    X = np.load(f"{C}/train_acts.npy", mmap_mode="r"); s = float(os.environ["SCALE"]) if "SCALE" in os.environ else json.load(open(f"{C}/meta.json"))["scale"]
    rng = np.random.default_rng(10_100); order = rng.permutation(X.shape[0]); it = iter(range(10**9))
    samp = lambda: torch.from_numpy(np.asarray(X[np.sort(order[next(it) * 1024:][:1024])], dtype=np.float32)) * s
    real = FastSAE(X.shape[1], int(os.environ.get("M", 2048)), kind="batchtopk", k=32, ortho_mode="codi",
                   gen=torch.Generator().manual_seed(100))
    with torch.no_grad():
        real.b_dec.copy_(torch.from_numpy(np.asarray(X[np.sort(order[:16384])], dtype=np.float32)).mean(0) * s)
    train_btk(real, samp)
    R_real = ratios(real, [samp() for _ in range(5)])
    centre = {k: lam_syn[k] * R_syn[k] / R_real[k] for k in MODES}
    def nice(v):
        e = 10 ** np.floor(np.log10(v)); return float(round(v / e, 1) * e)
    grids = {k: [nice(centre[k] * f) for f in (0.3, 1, 3, 10)] for k in MODES}
    out.update(R_real=R_real, centre=centre, grids=grids)
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, "..", "results", "phase4_calibration.json"), "w"), indent=1)

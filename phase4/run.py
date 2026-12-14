"""Phase 4: CoDI vs causal controls and published baselines on real Pythia residual-stream activations.
Usage: python phase4/run.py {pilot|tune|test}  (pre-registered protocol in phase4/PROTOCOL.md)"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import torch
import multiprocessing as mp
import lm
from fast_sae import FastSAE
try:
    from absorption import evaluate_absorption
except ImportError:  # the SAEBench adapter is not included (README.md, "SAEBench adapter")
    from saebench_constants import ADAPTER_MISSING
    raise SystemExit(ADAPTER_MISSING)

C = os.path.join(HERE, "..", "phase4_cache")
R = os.path.join(HERE, "..", "results")
CFG = dict(m=int(os.environ.get("M", 2048)), k=32, batch=1024, steps=int(os.environ.get("STEPS", 1800)), lr=1e-3,
           warmup_ortho=200, lr_decay_at=0.8)
MODE = {"BatchTopK": "none", "CoDI": "codi", "UniDI_matched": "unidi_matched", "ExDI_matched": "exdi_matched",
        "CoDI_shuffled_gm": "codi_shuffled_gm", "CoDI_freq": "codi_freq", "OrtSAE": "ortsae", "C2R": "c2r"}
COST = {"none": 1, "ortsae": 2, "c2r": 2, "codi": 2, "unidi_matched": 3, "exdi_matched": 3, "codi_shuffled_gm": 3.5, "codi_freq": 3}
VAL_SEED, TEST_SEEDS = 100, [0, 1, 2, 3, 4]
GRIDS = {"CoDI": json.loads(os.environ.get("GRID_CODI", "[1, 3, 10, 30]")),
         "OrtSAE": json.loads(os.environ.get("GRID_ORT", "[0.03, 0.1, 0.3, 1.0]")),
         "C2R": json.loads(os.environ.get("GRID_C2R", "[0.03, 0.1, 0.3, 1.0]"))}
FVU_SLACK = 1.25
G = {}


def setup():
    meta = json.load(open(f"{C}/meta.json"))
    G.update(meta=meta, scale=meta["scale"], X=np.load(f"{C}/train_acts.npy", mmap_mode="r"),
             E=np.load(f"{C}/eval_acts.npy", mmap_mode="r"), P=torch.load(f"{C}/probe_data.pt"),
             ce_seqs=torch.load(f"{C}/ce_seqs.pt"))
    G["tok"], G["model"] = lm.load()
    ref = f"{C}/ce_ref.json"
    if not os.path.exists(ref):
        torch.set_num_threads(8)
        seqs = G["ce_seqs"]
        clean = np.mean([lm.ce_loss(G["model"], seqs[i:i + 8]) for i in range(0, len(seqs), 8)])
        zero = np.mean([lm.ce_loss(G["model"], seqs[i:i + 8], patch=_zero_patch) for i in range(0, len(seqs), 8)])
        json.dump(dict(clean=float(clean), zero=float(zero)), open(ref, "w"))
    G["ce_ref"] = json.load(open(ref))


def _zero_patch(x):
    y = x.clone(); y[:, 1:] = 0; return y


@torch.no_grad()
def basic_eval(sae, s):
    E = G["E"]; n = E.shape[0]
    se, st, l0, fired, mu = 0.0, 0.0, 0.0, torch.zeros(sae.m, dtype=torch.bool), None
    # two passes: mean, then errors (FVU = ||x - xhat||^2 / ||x - mean||^2, scale invariant)
    mu = torch.zeros(E.shape[1], dtype=torch.float64)
    for i in range(0, n, 8192):
        mu += torch.from_numpy(np.asarray(E[i:i + 8192], dtype=np.float32)).double().sum(0)
    mu = (mu / n).float() * s
    for i in range(0, n, 8192):
        x = torch.from_numpy(np.asarray(E[i:i + 8192], dtype=np.float32)) * s
        xh, f = sae(x)
        se += float((xh - x).pow(2).sum()); st += float((x - mu).pow(2).sum())
        l0 += float((f > 0).sum()); fired |= (f > 0).any(0)
    return dict(fvu=se / st, l0=l0 / n, dead=float((~fired).float().mean()))


@torch.no_grad()
def ce_eval(sae, s):
    def patch(x):
        y = x.clone()
        B, T, d = x.shape
        xh, _ = sae(x[:, 1:].reshape(-1, d) * s)
        y[:, 1:] = (xh / s).reshape(B, T - 1, d)
        return y
    seqs = G["ce_seqs"]
    ce = float(np.mean([lm.ce_loss(G["model"], seqs[i:i + 8], patch=patch) for i in range(0, len(seqs), 8)]))
    r = G["ce_ref"]
    return dict(ce_sae=ce, ce_clean=r["clean"], ce_zero=r["zero"], ce_recovered=(r["zero"] - ce) / (r["zero"] - r["clean"]))


@torch.no_grad()
def decoder_stats(sae):
    Wn = sae.W_dec / sae.W_dec.norm(dim=1, keepdim=True)
    Gm = Wn @ Wn.t(); m = Gm.shape[0]
    off = 1 - torch.eye(m)
    r = sae.r() if sae.co_fire.abs().sum() > 0 else None
    out = dict(mean_cos2=float((Gm.pow(2) * off).sum() / (m * (m - 1))),
               mean_max_abs_cos=float((Gm.abs() * off).max(1).values.mean()))
    if r is not None:
        out["omega_codi"] = float((r * off * Gm.pow(2)).sum() / m)
    return out


def train_eval(job):
    torch.set_num_threads(1)
    method, seed, lam = job["method"], job["seed"], job.get("ortho", 0.0)
    t0 = time.time()
    X, s, cfg = G["X"], G["scale"], CFG
    N, d = X.shape
    torch.manual_seed(seed)
    sae = FastSAE(d, cfg["m"], kind="batchtopk", k=cfg["k"], ortho=lam, ortho_mode=MODE[method],
                  gen=torch.Generator().manual_seed(seed))
    sae.shuffle_gen.manual_seed(30_000 + seed)
    order = np.random.default_rng(10_000 + seed).permutation(N)
    with torch.no_grad():                                 # b_dec <- mean of 16k training tokens (all arms alike)
        sae.b_dec.copy_(torch.from_numpy(np.asarray(X[np.sort(order[:16384])], dtype=np.float32)).mean(0) * s)
    opt = torch.optim.Adam(sae.parameters(), lr=cfg["lr"])
    B, steps, gn = cfg["batch"], cfg["steps"], []
    for step in range(steps):
        idx = np.sort(order[(np.arange(step * B, (step + 1) * B)) % N])
        x = torch.from_numpy(np.asarray(X[idx], dtype=np.float32)) * s
        sae.ortho = lam * min(1.0, step / max(1, cfg["warmup_ortho"]))
        log_grad = step % 10 == 0
        loss, rec = sae.loss(x, log_grad=log_grad and lam > 0)
        if log_grad and lam > 0 and step >= cfg["warmup_ortho"]:
            gn.append(sae.last_pen_gradnorm)
        opt.zero_grad(); loss.backward(); opt.step()
        sae.normalize_decoder()
        for gp in opt.param_groups:
            gp["lr"] = cfg["lr"] * (1.0 if step < cfg["lr_decay_at"] * steps else 0.1)
    t_train = time.time() - t0
    res = dict(method=job.get("tag", method), base_method=method, seed=seed, ortho=lam, train_seconds=t_train,
               pen_gradnorm=float(np.mean(gn)) if gn else 0.0, final_rec=float(rec))
    res.update(basic_eval(sae, s)); res.update(ce_eval(sae, s)); res.update(decoder_stats(sae))
    res.update(evaluate_absorption(sae, s, G["P"]))
    res["total_seconds"] = time.time() - t0
    print(f"{res['method']:18s} s{seed:<3d} lam={lam:<6g} abs={res['absorption']:.4f} full={res['full_absorption']:.4f} "
          f"fvu={res['fvu']:.4f} ce_rec={res['ce_recovered']:.4f} l0={res['l0']:.1f} dead={res['dead']:.3f} "
          f"t={res['total_seconds']:.0f}s", flush=True)
    if job.get("save"):
        torch.save(sae.state_dict(), job["save"])
    return res


def run_many(jobs, procs=8):
    jobs = sorted(jobs, key=lambda j: -COST[MODE[j["method"]]])
    with mp.get_context("fork").Pool(procs) as pool:
        return pool.map(train_eval, jobs, chunksize=1)


def select(val):
    base = [r for r in val if r["base_method"] == "BatchTopK"][0]["fvu"]
    sel, table = {}, {}
    for meth in GRIDS:
        rs = [r for r in val if r["base_method"] == meth]
        table[meth] = [dict(ortho=r["ortho"], absorption=r["absorption"], fvu=r["fvu"], ce_recovered=r["ce_recovered"],
                            dead=r["dead"], ok=r["fvu"] <= FVU_SLACK * base) for r in sorted(rs, key=lambda r: r["ortho"])]
        ok = [r for r in rs if r["fvu"] <= FVU_SLACK * base]
        if not ok:
            ok = [min(rs, key=lambda r: r["ortho"])]
        sel[meth] = min(ok, key=lambda r: r["absorption"])["ortho"]
    return sel, base, table


if __name__ == "__main__":
    stage = sys.argv[1]
    os.makedirs(R, exist_ok=True)
    t0 = time.time()
    setup()
    print("CFG", CFG, "ce_ref", G["ce_ref"], flush=True)
    if stage == "pilot":      # timing + scale check on the validation seed only
        jobs = [dict(method=m, seed=VAL_SEED, ortho=l) for m, l in json.loads(sys.argv[2])]
        rs = run_many(jobs)
        json.dump(rs, open(f"{R}/phase4_pilot.json", "w"))
    if stage == "tune":
        jobs = [dict(method="BatchTopK", seed=VAL_SEED)]
        for meth, grid in GRIDS.items():
            jobs += [dict(method=meth, seed=VAL_SEED, ortho=l) for l in grid]
        jobs += [dict(method="BatchTopK", seed=s) for s in TEST_SEEDS]       # lambda-independent arm
        rs = run_many(jobs)
        val = [r for r in rs if r["seed"] == VAL_SEED]
        sel, base, table = select(val)
        json.dump(dict(cfg=CFG, grids=GRIDS, rule="lowest validation absorption s.t. FVU <= 1.25 x BatchTopK FVU (seed 100)",
                       selected=sel, val_btk_fvu=base, table=table, runs=val,
                       btk_test=[r for r in rs if r["seed"] != VAL_SEED], seconds=time.time() - t0),
                  open(f"{R}/phase4_tune.json", "w"), indent=1)
        print("selected", sel, "val BTK fvu", base, "elapsed", round(time.time() - t0), flush=True)
    if stage == "test":
        T = json.load(open(f"{R}/phase4_tune.json"))
        sel, lam = T["selected"], T["selected"]["CoDI"]
        arms = {"CoDI": lam, "UniDI_matched": lam, "ExDI_matched": lam, "CoDI_shuffled_gm": lam, "CoDI_freq": lam,
                "OrtSAE": sel["OrtSAE"], "C2R": sel["C2R"]}
        jobs = [dict(method=m, seed=s, ortho=l) for m, l in arms.items() for s in TEST_SEEDS]
        rs = run_many(jobs) + T["btk_test"]
        json.dump(dict(cfg=CFG, meta=G["meta"], ce_ref=G["ce_ref"], lambdas=dict(arms, BatchTopK=0.0), selected=sel,
                       runs=rs, seconds_test=time.time() - t0, seconds_tune=T["seconds"]),
                  open(f"{R}/phase4_pythia.json", "w"), indent=1)
        print("test done", round(time.time() - t0), flush=True)

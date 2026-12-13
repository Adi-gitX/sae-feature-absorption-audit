"""Builds colab_scale_experiments.ipynb: Phase-4 real-LM pilot (Pythia-160M-deduped, layer-8 residual stream,
SAEBench first-letter absorption) for the Gate-1 arms. Re-run after any change to src/."""
import json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}
cells = [md("""
# Phase 4 pilot: does the co-firing mechanism transfer to a real LM?

Companion notebook to *"Which Decoder Pairs Should Be Orthogonal?"*. It trains BatchTopK SAEs on the
**layer-8 residual stream of Pythia-160M-deduped** (the SAEBench Pythia setting) with the same arms as the
synthetic Gate-1 study, then scores them with **SAEBench's first-letter absorption metric** plus FVU, L0,
dead latents and CE-loss recovered.

Arms (identical code to the paper; `src/` is written below, including the v2 Eq. 2 normalisation
`(1/m) * sum_{i!=j} w_ij cos^2(w_i, w_j)` on unit-normalised decoder rows):

| arm | role |
|---|---|
| `BatchTopK` | unregularised reference |
| `CoDI` | co-firing-weighted incoherence, `w = r` (the mechanism under test) |
| `UniDI_matched` | uniform weights, rescaled every step to CoDI's decoder-gradient norm (magnitude control) |
| `ExDI_matched` | exclusive weights `1 - r`, gradient-norm matched (complement control) |
| `CoDI_shuffled_gm` | CoDI's exact weight multiset with pair identities shuffled every step, gradient-norm matched |
| `CoDI_freq` | independence-expected co-firing `pi_i pi_j / min(pi_i, pi_j)`, gradient-norm matched |
| `OrtSAE` | exact OrtSAE (Korznikov et al., 2025, Eq. 4; K = ceil(m/8192) chunks, signed max cosine) |
| `C2R` | faithful C2R (Jin et al., 2026, Eqs. 15-16; full nearest-neighbour search, T = 1) |

All controls use CoDI's selected λ and the same warm-up, exactly as in the synthetic Gate-1 study.

**Runtime → Change runtime type → GPU** (A100/L4 recommended; T4 works with the SMALL preset).
Protocol: (1) pick λ on a validation seed with the *same rule as the paper* (lowest absorption subject to
FVU ≤ 1.25× BatchTopK); (2) run ≥3 test seeds per arm (≥5 for a paper claim); (3) report paired differences.
Nothing here is reported in the paper until it has been run; results are written to `phase4_results.json`.
""")]
cells.append(code("""
import os, sys
os.makedirs("src", exist_ok=True)
!pip -q install transformer_lens sae-bench datasets scipy
"""))
for name in ["__init__.py", "data.py", "saes.py", "metrics.py", "train.py"]:
    src = (R / "src" / name).read_text()
    cells.append(code(f"%%writefile src/{name}\n" + (src if src.strip() else "# package marker\n")))
cells.append(md("## 1. Configuration"))
cells.append(code("""
import torch, json, time, math, numpy as np
sys.path.insert(0, ".")
from src.saes import SAE
from src.train import method_kwargs
dev = "cuda" if torch.cuda.is_available() else "cpu"
MODEL, LAYER = "pythia-160m-deduped", 8
HOOK = f"blocks.{LAYER}.hook_resid_post"
SMALL = not (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 30e9)
CFG = dict(m=4096, k=40, ctx=128, batch=4096, lr=3e-4,
           train_tokens=20_000_000 if SMALL else 100_000_000, warmup_ortho=1000)
ARMS = {"BatchTopK": None, "CoDI": "lam", "UniDI_matched": "lam", "ExDI_matched": "lam",
        "CoDI_shuffled_gm": "lam", "CoDI_freq": "lam", "OrtSAE": "lam_ort", "C2R": "lam_c2r"}
GATE1_CONTROLS = ["UniDI_matched", "ExDI_matched", "CoDI_shuffled_gm", "CoDI_freq"]
CORE_ONLY = False      # True: run only BatchTopK, CoDI, UniDI_matched, CoDI_shuffled_gm (cheapest decisive test)
if CORE_ONLY:
    ARMS = {k: v for k, v in ARMS.items() if k in {"BatchTopK", "CoDI", "UniDI_matched", "CoDI_shuffled_gm"}}
    GATE1_CONTROLS = [c for c in GATE1_CONTROLS if c in ARMS]
VAL_SEED, TEST_SEEDS = 100, [0, 1, 2]
print(dev, "SMALL preset" if SMALL else "full preset", CFG)
"""))
cells.append(md("## 2. Streaming activation buffer (Pile, BOS position excluded)"))
cells.append(code("""
from transformer_lens import HookedTransformer
from datasets import load_dataset
lm = HookedTransformer.from_pretrained_no_processing(MODEL, device=dev, dtype=torch.float32).eval()
D_IN = lm.cfg.d_model

class Buffer:
    def __init__(self, seed, n_seq=64, size=500_000):
        self.ds = iter(load_dataset("monology/pile-uncopyrighted", split="train", streaming=True).shuffle(seed=seed, buffer_size=10_000))
        self.n_seq, self.size, self.g = n_seq, size, torch.Generator(device="cpu").manual_seed(seed)
        self.buf = torch.empty(0, D_IN, device=dev); self.scale = None
    def _fill(self):
        chunks = [self.buf]
        while sum(c.shape[0] for c in chunks) < self.size:
            texts = [next(self.ds)["text"] for _ in range(self.n_seq)]
            toks = lm.to_tokens(texts, prepend_bos=True)[:, :CFG["ctx"]]
            with torch.no_grad():
                _, cache = lm.run_with_cache(toks, names_filter=[HOOK], stop_at_layer=LAYER + 1)
            a = cache[HOOK][:, 1:].reshape(-1, D_IN)            # drop BOS
            mask = (toks[:, 1:] != lm.tokenizer.pad_token_id).reshape(-1)
            chunks.append(a[mask])
        self.buf = torch.cat(chunks)
        if self.scale is None:                                    # fixed norm scaling: E||x|| = sqrt(d)
            self.scale = math.sqrt(D_IN) / self.buf.norm(dim=1).mean().item()
        self.buf = self.buf[torch.randperm(len(self.buf), generator=self.g).to(dev)]
    def next(self, n):
        if self.buf.shape[0] < self.size // 2:
            self._fill()
        x, self.buf = self.buf[:n], self.buf[n:]
        return x * self.scale
"""))
cells.append(md("## 3. Training (same `SAE.loss` as the synthetic study)"))
cells.append(code("""
def train_arm(method, seed, lam=None):
    torch.manual_seed(seed)
    sae = SAE(D_IN, CFG["m"], gen=torch.Generator().manual_seed(seed), **method_kwargs(method, CFG["m"], lam)).to(dev)
    sae.k = CFG["k"]; sae.shuffle_gen.manual_seed(30_000 + seed)
    opt = torch.optim.Adam(sae.parameters(), lr=CFG["lr"]); target = sae.ortho
    buf = Buffer(seed); steps = CFG["train_tokens"] // CFG["batch"]; t0 = time.time()
    for step in range(steps):
        sae.ortho = target * min(1.0, step / CFG["warmup_ortho"])
        loss, rec = sae.loss(buf.next(CFG["batch"]))
        opt.zero_grad(); loss.backward(); opt.step(); sae.normalize_decoder()
        for gp in opt.param_groups: gp["lr"] = CFG["lr"] * (1.0 if step < 0.8 * steps else 0.1)
        if step % 500 == 0:
            print(f"{method} s{seed} step {step}/{steps} rec {rec.item():.4f} ({time.time()-t0:.0f}s)")
    sae.ortho = target
    return sae, buf.scale

@torch.no_grad()
def basic_metrics(sae, scale, n_tokens=200_000):
    buf = Buffer(seed=999); X = buf.next(n_tokens) / buf.scale * scale
    num = den = 0.0; act = torch.zeros(CFG["m"], device=dev); l0 = 0.0; mu = X.mean(0)
    for i in range(0, len(X), 8192):
        x = X[i:i + 8192]; xh, f = sae(x)
        num += (xh - x).pow(2).sum().item(); den += (x - mu).pow(2).sum().item()
        act += (f > 0).float().sum(0); l0 += (f > 0).float().sum().item()
    return dict(fvu=num / den, l0=l0 / len(X), dead=(act == 0).float().mean().item())

@torch.no_grad()
def ce_loss_recovered(sae, scale, n_seq=64):
    ds = iter(load_dataset("monology/pile-uncopyrighted", split="train", streaming=True).shuffle(seed=7, buffer_size=10_000))
    toks = lm.to_tokens([next(ds)["text"] for _ in range(n_seq)], prepend_bos=True)[:, :CFG["ctx"]]
    def splice(a, hook):
        x = a[:, 1:] * scale; xh, _ = sae(x.reshape(-1, D_IN)); a[:, 1:] = xh.reshape(x.shape) / scale; return a
    def zero(a, hook):
        a[:, 1:] = 0; return a
    clean = lm(toks, return_type="loss").item()
    rec = lm.run_with_hooks(toks, return_type="loss", fwd_hooks=[(HOOK, splice)]).item()
    zab = lm.run_with_hooks(toks, return_type="loss", fwd_hooks=[(HOOK, zero)]).item()
    return dict(ce_clean=clean, ce_sae=rec, ce_zero=zab, ce_loss_recovered=(zab - rec) / (zab - clean))
"""))
cells.append(md("## 4. SAEBench first-letter absorption (custom-SAE wrapper)"))
cells.append(code("""
from sae_bench.custom_saes.topk_sae import TopKSAE
from sae_bench.evals.absorption.main import run_eval as run_absorption
from sae_bench.evals.absorption.eval_config import AbsorptionEvalConfig
import sae_bench.sae_bench_utils.activation_collection as activation_collection

def to_saebench(sae, scale):
    # Our SAE acts on x_s = scale * x_raw. Dividing its pre-activations by scale > 0 gives an exactly equivalent
    # SAE on raw residual activations: same W_enc / W_dec (decoder rows stay unit norm, as SAEBench checks),
    # b_enc/scale, b_dec/scale, threshold/scale. Its latents are ours / scale; reconstructions are ours / scale.
    w = TopKSAE(D_IN, CFG["m"], CFG["k"], MODEL, LAYER, torch.device(dev), torch.float32, use_threshold=True)
    with torch.no_grad():
        w.W_enc.copy_(sae.W_enc); w.W_dec.copy_(sae.W_dec)
        w.b_enc.copy_(sae.b_enc / scale); w.b_dec.copy_(sae.b_dec / scale)
        w.threshold.copy_(sae.threshold / scale)
    return w

def absorption_score(name, wrapped, seed=42):
    cfg = AbsorptionEvalConfig(model_name=MODEL, random_seed=seed)
    cfg.llm_batch_size = activation_collection.LLM_NAME_TO_BATCH_SIZE[MODEL]
    cfg.llm_dtype = activation_collection.LLM_NAME_TO_DTYPE[MODEL]
    os.makedirs("eval_results/absorption", exist_ok=True)
    return run_absorption(cfg, [(name, wrapped)], dev, "eval_results/absorption", force_rerun=True)
"""))
cells.append(md("""
**Check before trusting the wrapper:** the next cell verifies that the SAEBench wrapper reproduces our SAE's
reconstruction on raw activations. If the check fails, do not report absorption numbers.
"""))
cells.append(code("""
def check_wrapper(sae, scale):
    wr = to_saebench(sae, scale)
    buf = Buffer(seed=5); x = buf.next(4096) / buf.scale
    with torch.no_grad():
        ours = sae(x * scale)[0] / scale; theirs = wr(x)
    err = (ours - theirs).abs().max().item(); print("wrapper max abs err", err)
    return err < 1e-3, wr
"""))
cells.append(md("## 5. λ selection on the validation seed (same rule as the paper), then test seeds"))
cells.append(code("""
results = []
def evaluate_arm(method, seed, lam):
    sae, scale = train_arm(method, seed, lam)
    r = dict(method=method, seed=seed, lam=lam, **basic_metrics(sae, scale), **ce_loss_recovered(sae, scale))
    ok, wr = check_wrapper(sae, scale); r["wrapper_ok"] = ok
    if ok:
        r["saebench_absorption"] = absorption_score(f"{method}_s{seed}", wr)
    results.append(r); json.dump(results, open("phase4_results.json", "w"), indent=1, default=str)
    print({k: v for k, v in r.items() if k != "saebench_absorption"}); return r

GRID = {"CoDI": [0.1, 0.3, 1.0, 3.0], "OrtSAE": [0.25, 1.0, 2.5, 5.0], "C2R": [0.03, 0.1, 0.3, 1.0]}
val = {"BatchTopK": evaluate_arm("BatchTopK", VAL_SEED, None)}
for meth, grid in GRID.items():
    for lam in grid:
        val[f"{meth}@{lam}"] = evaluate_arm(meth, VAL_SEED, lam)
"""))
cells.append(code("""
def abs_of(r):   # mean absorption fraction reported by SAEBench (key names can differ across versions; inspect r)
    v = r.get("saebench_absorption") or {}
    for res in v.values():
        m = res.get("eval_result_metrics", {}).get("mean", {})
        for key in ["mean_absorption_fraction_score", "mean_full_absorption_score"]:
            if key in m: return m[key]
    return float("nan")
base_fvu = val["BatchTopK"]["fvu"]
def pick(meth):
    c = [(r["lam"], r) for k, r in val.items() if k.startswith(meth + "@") and r["fvu"] <= 1.25 * base_fvu]
    return min(c, key=lambda t: abs_of(t[1]))[0] if c else min(GRID[meth])
LAM = dict(lam=pick("CoDI"), lam_ort=pick("OrtSAE"), lam_c2r=pick("C2R")); print("selected", LAM)
for s in TEST_SEEDS:
    for meth, key in ARMS.items():
        evaluate_arm(meth, s, None if key is None else LAM[key])
"""))
cells.append(code("""
test = [r for r in results if r["seed"] in TEST_SEEDS]
def col(m, k): return {r["seed"]: (abs_of(r) if k == "abs" else r[k]) for r in test if r["method"] == m}
for m in ARMS:
    a = col(m, "abs"); f = col(m, "fvu"); ce = col(m, "ce_loss_recovered")
    print(f"{m:18s} absorption {np.nanmean(list(a.values())):.3f}  FVU {np.mean(list(f.values())):.3f}  CE-rec {np.mean(list(ce.values())):.3f}")
co = col("CoDI", "abs")
for m in ["BatchTopK"] + GATE1_CONTROLS + ["OrtSAE", "C2R"]:
    if m not in ARMS: continue
    o = col(m, "abs"); d = np.array([co[s] - o[s] for s in TEST_SEEDS if s in co and s in o])
    tag = "Gate-1 control" if m in GATE1_CONTROLS else "reference"
    print(f"CoDI - {m:18s} mean diff {d.mean():+.3f}  CoDI lower in {int((d < 0).sum())}/{len(d)} seeds  per-seed {np.round(d, 3)}  [{tag}]")
print("Pilot transfer criterion (pre-registered): CoDI lower than every Gate-1 control in every test seed at FVU within 1.25x BatchTopK.")
"""))
cells.append(md("""
### Interpreting the pilot
* **Transfer of the mechanism** requires CoDI < each Gate-1 control (UniDI_matched, ExDI_matched, CoDI_shuffled_gm,
  CoDI_freq) on SAEBench absorption at comparable FVU / CE-loss recovered, across seeds. Three seeds are a pilot;
  use ≥5 (paired Wilcoxon + Holm over the controls, as in the paper) for a paper claim.
* Shuffled pair identities draw a CPU permutation of m(m-1)/2 weights per step; at m=4096 this adds roughly
  0.1-0.3 s/step. Set `CORE_ONLY=True` for a quicker first look.
* SAEBench absorption is defined for first-letter features only; it is a proxy, not ground truth.
* The m×m co-firing matrix costs 4·m² bytes (64 MB at m=4096). For m ≥ 32k use a chunked variant.
"""))
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(R / "colab_scale_experiments.ipynb", "w"), indent=1)
print("cells", len(cells))

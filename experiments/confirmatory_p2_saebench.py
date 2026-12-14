"""P2: zero-training intervention-based three-channel decomposition of SAEBench first-letter absorption on OFFICIAL SAEBench
checkpoints (Pythia-160M-deduped, resid_post layer 8, widths 2^12 / 2^14 / 2^16, six architectures at matched
L0 ~ 40-55). Reuses the cached SAEBench-faithful first-letter probing data (phase4_cache/probe_data.pt: 34,635 train /
8,659 test ICL prompts, 8,229 absorption prompts, ground-truth logistic probe) and the cached raw L8 activations
(phase4_cache/eval_acts.npy) for L0/FVU. No SAE is trained.

Per checkpoint: k-sparse probing split features (exact port of SAEBench's procedure, run on sparse activations so
65k-wide SAEs fit in RAM), SAEBench absorption fraction & full-absorption rate, then the intervention-based diagnostic of
experiments/confirm_channels.py on every full-absorption prompt."""
import sys, os, json, time, glob
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "phase4"))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "phase4_cache", "hf"))
import numpy as np
import torch
import scipy.sparse as sps
from math import exp, log
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from experiments.confirm_channels import LinSAE, diagnose_letter, channel_table
from saebench_constants import LETTERS, F1_JUMP_THRESHOLD, MAX_K, MIN_GT_PROBE_F1, KSP_L1, KSP_BATCH, KSP_EPOCHS

TAG = os.environ.get("MODEL_TAG", "pythia")
SNAP = os.path.join(ROOT, "phase4_cache/hf/hub")
if TAG == "pythia":
    SEL = {"BatchTopK": 1, "TopK": 1, "JumpRelu": 1, "MatryoshkaBatchTopK": 1, "Standard": 5, "GatedSAE": 4}
    WIDTHS = [12, 14, 16]
else:   # Gemma-2-2B L12 (canrager 0107 release); k = 40 / L0 ~ 40 trainers
    SEL = {"BatchTopK": 1, "TopK": 1, "JumpRelu": 1, "MatryoshkaBatchTopK": 1}
    WIDTHS = [14, 16]
G_NAME = {"BatchTopK": "batch_top_k", "TopK": "top_k", "JumpRelu": "jump_relu", "MatryoshkaBatchTopK": "matryoshka_batch_top_k"}


def gemma_trainer(w, arch):
    return 7 if (arch == "BatchTopK" and w == 14) else SEL[arch]


def ckpt_rel(w, arch):
    if TAG == "pythia":
        return (f"adamkarvonen/saebench_pythia-160m-deduped_width-2pow{w}_date-0108",
                f"{arch}_pythia-160m-deduped__0108/resid_post_layer_8/trainer_{SEL[arch]}/ae.pt")
    return (f"canrager/saebench_gemma-2-2b_width-2pow{w}_date-0107",
            f"gemma-2-2b_{G_NAME[arch]}_width-2pow{w}_date-0107/resid_post_layer_12/trainer_{gemma_trainer(w, arch)}/ae.pt")


def ckpt_path(w, arch):
    repo, rel = ckpt_rel(w, arch)
    g = glob.glob(f"{SNAP}/models--{repo.replace('/', '--')}/snapshots/*/{rel}")
    if not g:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo, rel)
    return g[0]


def load_sae(w, arch, jumprelu_sub_bdec=False):
    sd = torch.load(ckpt_path(w, arch), map_location="cpu")
    if arch in ("BatchTopK", "TopK"):
        E = sd["encoder.weight"].t(); c = sd["encoder.bias"]; Wd = sd["decoder.weight"].t(); bd = sd["b_dec"]
        if arch == "BatchTopK":
            return LinSAE(E, c, Wd, bd, "threshold", thr=float(sd["threshold"]))
        return LinSAE(E, c, Wd, bd, "topk", k=int(sd["k"]))
    if arch == "MatryoshkaBatchTopK":
        return LinSAE(sd["W_enc"], sd["b_enc"], sd["W_dec"], sd["b_dec"], "threshold", thr=float(sd["threshold"]))
    if arch == "JumpRelu":
        E, be, bd = sd["W_enc"], sd["b_enc"], sd["b_dec"]
        c = be if jumprelu_sub_bdec else be + bd @ E        # pre = x @ W_enc + b_enc  ==  (x - b_dec) @ W_enc + (b_enc + b_dec @ W_enc)
        return LinSAE(E, c, sd["W_dec"], bd, "jumprelu", thr=sd["threshold"])
    if arch == "Standard":
        return LinSAE(sd["encoder.weight"].t(), sd["encoder.bias"], sd["decoder.weight"].t(), sd["bias"], "relu")
    if arch == "GatedSAE":
        return LinSAE(sd["encoder.weight"].t(), sd["gate_bias"], sd["decoder.weight"].t(), sd["decoder_bias"], "gated",
                      mag=(sd["r_mag"].exp(), sd["mag_bias"]))
    raise ValueError(arch)


@torch.no_grad()
def recon_stats(sae, X, bs=1024):
    se, l0, n = 0.0, 0.0, 0
    mu = X.mean(0)
    tv = float((X - mu).pow(2).sum())
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        f = sae.encode(xb, bs)
        xh = f @ sae.W + sae.b_dec
        se += float((xb - xh).pow(2).sum()); l0 += float((f > 0).sum()); n += len(xb)
    return dict(fvu=se / tv, frac_var_explained=1 - se / tv, l0=l0 / n)


@torch.no_grad()
def encode_sparse(sae, X, bs=1024):
    rows, cols, vals = [], [], []
    for i in range(0, len(X), bs):
        f = sae.encode(X[i:i + bs], bs)
        nz = f.nonzero()
        rows.append((nz[:, 0] + i).numpy()); cols.append(nz[:, 1].numpy()); vals.append(f[nz[:, 0], nz[:, 1]].numpy())
    return sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(X), sae.m))


def to_torch(csr):
    coo = csr.tocoo()
    return torch.sparse_coo_tensor(np.vstack([coo.row, coo.col]), torch.from_numpy(coo.data).float(), coo.shape).coalesce()


def train_l1_probe_sparse(A_tr, ytr, m, seed=42):
    """Same settings as SAEBench's train_multi_probe (num_probes=26, batch 4096, 50 epochs, lr 1e-2 -> 1e-5 exponential,
    wd 1e-6, BCE with pos_weight, + KSP_L1 * mean_probe(sum|w|)), on sparse activations."""
    torch.manual_seed(seed)
    Y = torch.nn.functional.one_hot(ytr, 26).float()
    lin = torch.nn.Linear(m, 26)
    pos = Y.sum(0)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=(len(Y) - pos) / pos)
    opt = torch.optim.Adam(lin.parameters(), lr=0.01, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=exp(log(1e-5 / 0.01) / KSP_EPOCHS))
    n = A_tr.shape[0]
    for _ in range(KSP_EPOCHS):
        perm = torch.randperm(n).numpy()
        for b in range(0, n, KSP_BATCH):
            idx = perm[b:b + KSP_BATCH]
            xb = to_torch(A_tr[idx])
            out = torch.sparse.mm(xb, lin.weight.t()) + lin.bias
            loss = loss_fn(out, Y[idx]) + KSP_L1 * lin.weight.abs().sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return lin.weight.detach()


def split_features(A_tr, A_te, ytr, yte, m):
    Wl1 = train_l1_probe_sparse(A_tr, ytr, m)
    ytr_np, yte_np = ytr.numpy(), yte.numpy()
    split, f1k1 = {}, {}
    for li, L in enumerate(LETTERS):
        prev, best = -100, []
        for k in range(1, MAX_K + 1):
            ids = Wl1[li].topk(k).indices.numpy()
            Xk = A_tr[:, ids].toarray(); Xt = A_te[:, ids].toarray()
            sk = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xk, (ytr_np == li).astype(np.int64))
            f1 = metrics.f1_score(yte_np == li, Xt @ sk.coef_[0] + sk.intercept_[0] > 0.0)
            if k == 1:
                f1k1[L] = float(f1)
            if f1 > prev + F1_JUMP_THRESHOLD:
                prev, best = f1, ids.tolist()
            else:
                break
        split[L] = best
    return split, f1k1


def letter_boot(per_letter_rows, key_fn, n_boot=2000, seed=0):
    """Cluster bootstrap over letters of a pooled prompt-level share."""
    Ls = [L for L in per_letter_rows if per_letter_rows[L]]
    rng = np.random.default_rng(seed)
    def stat(sel):
        rr = [r for L in sel for r in per_letter_rows[L]]
        return float(np.mean([key_fn(r) for r in rr])) if rr else float("nan")
    bs = [stat([Ls[i] for i in rng.integers(0, len(Ls), len(Ls))]) for _ in range(n_boot)]
    return [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]


def evaluate_ckpt(w, arch, P, Xeval):
    t0 = time.time()
    sae = load_sae(w, arch)
    rs = recon_stats(sae, Xeval)
    A_tr = encode_sparse(sae, P["Xtr"]); A_te = encode_sparse(sae, P["Xte"])
    split, f1k1 = split_features(A_tr, A_te, P["ytr"], P["yte"], sae.m)
    t_split = time.time() - t0
    yab = P["yte"][P["ab_idx"]]
    gen = torch.Generator().manual_seed(1234)
    per_letter, rows_by_letter = {}, {}
    for li, L in enumerate(LETTERS):
        if P["f1_probe"][L] <= MIN_GT_PROBE_F1 or not split[L]:
            continue
        idx = (yab == li).nonzero().flatten()
        if len(idx) == 0:
            continue
        p = P["probe_W"][li] / P["probe_W"][li].norm()
        rows, sm = diagnose_letter(sae, P["Xab"][idx], p, split[L], gen)
        for r in rows:
            r["L"] = L
        per_letter[L] = sm; rows_by_letter[L] = rows
    allrows = [r for L in rows_by_letter for r in rows_by_letter[L]]
    F = [r for r in allrows if r["full"]]
    fullrows_by_letter = {L: [r for r in rr if r["full"]] for L, rr in rows_by_letter.items()}
    ct = channel_table(allrows)
    ci = {}
    if F:
        for c in (1, 2, 3):
            ci[f"share_C{c}"] = letter_boot(fullrows_by_letter, lambda r, c=c: r["channel"] == c)
        for k in ["rest_full", "rest_orth", "rest5_full", "rest5_orth", "restR_full", "restR_orth", "probe_fires", "tied_fires"]:
            ci[k] = letter_boot(fullrows_by_letter, lambda r, k=k: r[k])
    med = lambda k, rr: float(np.median([r[k] for r in rr])) if rr else float("nan")
    sil = [r for r in allrows if r["silent"]]; firing = [r for r in allrows if not r["silent"]]
    nsplit = [len(split[L]) for L in per_letter]
    strat = {}
    for name, cond in [("split1", lambda r: r["n_main"] == 1), ("split_gt1", lambda r: r["n_main"] > 1)]:
        rr = [r for r in allrows if cond(r)]
        strat[name] = dict(n_prompts=len(rr), full_rate=float(np.mean([r["full"] for r in rr])) if rr else float("nan"),
                           n_letters=int(sum(1 for L in per_letter if cond(dict(n_main=len(split[L]))))))
    out = dict(model=TAG, width=2 ** w, arch=arch, trainer=ckpt_rel(w, arch)[1], **rs,
               absorption=float(np.mean([v["absorption"] for v in per_letter.values()])),
               full_absorption=float(np.mean([v["full_rate"] for v in per_letter.values()])),
               n_letters=len(per_letter), mean_split=float(np.mean(nsplit)), split_hist={str(k): int(nsplit.count(k)) for k in sorted(set(nsplit))},
               full_by_split=strat, ksparse_f1_k1=float(np.mean(list(f1k1.values()))),
               channels=ct, channels_ci=ci,
               geometry_full=dict(abs_cos_main_abs=med("abs_cos_main_abs", F), cos_abs_p=med("cos_abs_p", F), cos_main_p=med("cos_main_p", F),
                                  cos_e_main_w_main=med("cos_e_main_w_main", F), cos_e_main_w_abs=med("cos_e_main_w_abs", F),
                                  frac_abs_cos_main_abs_gt_0p3=float(np.mean([r["abs_cos_main_abs"] > 0.3 for r in F])) if F else float("nan")),
               recall=dict(pre_ratio_median_silent=med("pre_ratio", sil), pre_ratio_median_firing=med("pre_ratio", firing),
                           rank_median_silent=med("rank", sil), rank_median_firing=med("rank", firing),
                           rank_median_full=med("rank", F), pre_ratio_median_full=med("pre_ratio", F)),
               per_letter={L: dict(full_rate=v["full_rate"], absorption=v["absorption"], n=v["n"], n_split=len(split[L]),
                                   **{f"share_C{c}": float(np.mean([r["channel"] == c for r in fullrows_by_letter[L]])) if fullrows_by_letter[L] else None for c in (1, 2, 3)})
                           for L, v in per_letter.items()},
               split=split, seconds=time.time() - t0, seconds_split=t_split)
    return out, F


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 8)))
    if TAG == "pythia":
        P = torch.load(os.path.join(ROOT, "phase4_cache/probe_data.pt"))
        Xe = torch.from_numpy(np.asarray(np.load(os.path.join(ROOT, "phase4_cache/eval_acts.npy"), mmap_mode="r")[:20000], dtype=np.float32))
        outp = os.path.join(ROOT, "results/confirmatory_p2_saebench.json")
    else:
        P = torch.load(os.path.join(ROOT, "confirm_cache/gemma/probe_data.pt"))
        Xe = torch.load(os.path.join(ROOT, "confirm_cache/gemma/eval_acts.pt")).float()
        outp = os.path.join(ROOT, "results/confirmatory_p2_saebench_gemma.json")
    only = os.environ.get("ONLY")              # e.g. "12:BatchTopK"
    res = json.load(open(outp)) if os.path.exists(outp) and os.environ.get("RESUME") else dict(checkpoints={}, full_rows={})
    order = [(w, a) for w in WIDTHS for a in SEL]
    for w, a in order:
        key = f"{2 ** w}/{a}"
        if only and f"{w}:{a}" not in only.split(","):
            continue
        if key in res["checkpoints"]:
            continue
        out, F = evaluate_ckpt(w, a, P, Xe)
        res["checkpoints"][key] = out
        res["full_rows"][key] = F
        ch = out["channels"]
        print(key, "L0 %.1f FVE %.3f abs %.4f full %.4f nfull %d C1/C2/C3 %s rest_full %.3f rest_orth %.3f probe %.3f chance %.3f  %.0fs" % (
            out["l0"], out["frac_var_explained"], out["absorption"], out["full_absorption"], ch.get("n_full", 0),
            [round(ch.get(f"share_C{c}", float("nan")), 3) for c in (1, 2, 3)], ch.get("rest_full", float("nan")),
            ch.get("rest_orth", float("nan")), ch.get("probe_fires", float("nan")), ch.get("chance_explained", float("nan")), out["seconds"]), flush=True)
        json.dump(res, open(outp, "w"))
    print("P2 done", flush=True)

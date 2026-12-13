"""SAEBench first-letter absorption (Chanin et al., 2024; SAEBench absorption eval) for an SAE trained on scaled
activations. Port of k_sparse_probing.train_k_sparse_probes / build_metrics_df / add_feature_splits_to_metrics_df,
feature_absorption_calculator.FeatureAbsorptionCalculator.calculate_absorption and main._aggregate_results_df.
SAE activations are reported in raw-activation units (norm-scaling factor folded in, as SAELens does), so
probe projections of latents and of the raw residual are commensurate."""
import numpy as np
import torch
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from saebench_port import (LETTERS, train_multi_probe, ABSORPTION_FRACTION_PROBE_COS_THRESHOLD as AF_COS,
                           FULL_ABSORPTION_PROBE_COS_THRESHOLD as FULL_COS,
                           ABSORPTION_PROBE_PROJECTION_PROPORTION_THRESHOLD as PROP,
                           ABSORPTION_FRACTION_MAX_ABSORBING_LATENTS as MAXABS, TOPK_FEATS, EPS_CALC,
                           F1_JUMP_THRESHOLD, MAX_K, MIN_GT_PROBE_F1, MIN_FEATS_FOR_EVAL, KSP_L1, KSP_BATCH, KSP_EPOCHS)


def word_absorption(sae_acts, cos_sims, act_probe_proj, main_ids):
    """Exactly FeatureAbsorptionCalculator.calculate_absorption for one prompt. Returns (fraction, is_full)."""
    proj = sae_acts * cos_sims
    main_proj = float(proj[main_ids].sum())
    mask = torch.ones(proj.numel(), dtype=torch.bool)
    mask[main_ids] = False
    mask &= cos_sims >= AF_COS
    mask &= proj > 0
    pot = proj[mask]
    top = pot.topk(min(MAXABS, pot.numel())).values
    top_tot = float(top.sum())
    prop = top_tot / act_probe_proj
    if main_proj >= act_probe_proj or prop < PROP:
        af = 0.0
    elif main_proj <= 0.0:
        af = 1.0
    else:
        unacc = act_probe_proj - main_proj
        ab = min(top_tot, unacc)
        af = float(np.clip(ab / (ab + main_proj), 0.0, 1.0))
    # full absorption with a single absorbing latent
    k = min(TOPK_FEATS, proj.numel())
    top_feats = proj.topk(k).indices
    full = True
    if not all(float(sae_acts[i]) < EPS_CALC for i in main_ids):
        full = False
    elif float(cos_sims[top_feats[0]]) < FULL_COS:
        full = False
    elif act_probe_proj < 0:
        full = False
    elif float(proj[top_feats[0]]) / act_probe_proj < PROP:
        full = False
    return af, full


@torch.no_grad()
def encode_raw(sae, X, scale, bs=8192):
    return torch.cat([sae.encode(X[i:i + bs] * scale) / scale for i in range(0, len(X), bs)])


def evaluate_absorption(sae, scale, P, seed=42):
    torch.manual_seed(seed)
    m = sae.W_dec.shape[0]
    A_tr = encode_raw(sae, P["Xtr"], scale)
    A_te = encode_raw(sae, P["Xte"], scale)
    ytr, yte = P["ytr"], P["yte"]
    with torch.enable_grad():
        l1 = train_multi_probe(A_tr, torch.nn.functional.one_hot(ytr, 26), num_probes=26, batch_size=KSP_BATCH,
                               num_epochs=KSP_EPOCHS, lr=0.01, end_lr=1e-5, weight_decay=1e-6,
                               extra_loss_fn=lambda p, _x, _y: KSP_L1 * p.weights.abs().sum(dim=-1).mean(), probe_dim=m)
    Wl1 = l1.weights.detach()
    ytr_np, yte_np = ytr.numpy(), yte.numpy()
    split_feats, f1_k1 = {}, {}
    for li, L in enumerate(LETTERS):
        prev, best = -100, []
        for k in range(1, MAX_K + 1):
            ids = Wl1[li].topk(k).indices
            Xk = A_tr[:, ids].numpy()
            sk = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xk, (ytr_np == li).astype(np.int64))
            score = A_te[:, ids].numpy() @ sk.coef_[0] + sk.intercept_[0]
            f1 = metrics.f1_score(yte_np == li, score > 0.0)
            if k == 1:
                f1_k1[L] = float(f1)
            if f1 > prev + F1_JUMP_THRESHOLD:
                prev, best = f1, ids.tolist()
            else:
                break
        split_feats[L] = best
    # absorption calculator on cached prompts
    Wn = sae.W_dec.detach() / sae.W_dec.detach().norm(dim=1, keepdim=True)
    A_ab = encode_raw(sae, P["Xab"], scale)
    yab = yte[P["ab_idx"]]
    per_letter = {}
    for li, L in enumerate(LETTERS):
        if P["f1_probe"][L] <= MIN_GT_PROBE_F1:
            continue
        pdir = P["probe_W"][li] / P["probe_W"][li].norm()
        cos = torch.nn.functional.cosine_similarity(pdir[None], Wn, dim=-1)
        rows = (yab == li).nonzero().flatten()
        if len(rows) == 0:
            continue
        afs, fulls = [], []
        for r in rows.tolist():
            app = float(P["Xab"][r] @ pdir)
            af, full = word_absorption(A_ab[r], cos, app, split_feats[L])
            afs.append(af); fulls.append(full)
        per_letter[L] = dict(mean_absorption_fraction=float(np.sum(afs) / len(afs)),
                             full_absorption_rate=float(np.sum(fulls) / len(afs)), n=len(afs),
                             num_split_feats=len(split_feats[L]))
    n_ok = sum(v > MIN_GT_PROBE_F1 for v in P["f1_probe"].values())
    valid = n_ok >= MIN_FEATS_FOR_EVAL
    return dict(
        absorption=float(np.mean([v["mean_absorption_fraction"] for v in per_letter.values()])) if valid else float("nan"),
        full_absorption=float(np.mean([v["full_absorption_rate"] for v in per_letter.values()])) if valid else float("nan"),
        mean_num_split_feats=float(np.mean([v["num_split_feats"] for v in per_letter.values()])),
        ksparse_f1_k1=float(np.mean(list(f1_k1.values()))), n_letters=len(per_letter), absorption_valid=valid,
        per_letter=per_letter)

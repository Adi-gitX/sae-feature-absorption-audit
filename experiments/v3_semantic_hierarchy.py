"""V3-3: the intervention-based three-channel decomposition on a NON-first-letter, semantic parent->child hierarchy.

Hierarchy: 13 WordNet-verified parent categories (animal, country, occupation, food, body_part, vehicle, clothing,
plant, sport, emotion, city, building, material), 658 child words, each a single token (with leading space) in BOTH
the Pythia and Gemma tokenizers and unique across categories (experiments/v3_semantic_build_words.py ->
experiments/v3_semantic_hierarchy_words.json). Each word is read at its own (final) token in 8 neutral context
templates. Words are split 70/30 per category (seed 0), so probes / k-sparse probing never see test words.

Pipeline (identical machinery to the first-letter study, parent = category instead of letter):
  1. residual activations (Pythia-160M resid_post L8; Gemma-2-2B resid_post L12, unsloth mirror) at the word token;
  2. 13-way one-vs-rest L2-regularised (weight decay) linear GT probes (SAEBench's train_multi_probe, via the SAEBench adapter), test-word
     F1 / AUROC reported;
  3. "absorption prompts" = test prompts whose true-category probe score > 0 (SAEBench convention);
  4. per official SAEBench checkpoint: SAEBench k-sparse probing (exact port, L1 batch 512 instead of 4096 so the
     number of optimizer steps per epoch matches the first-letter run on this 10x smaller dataset) -> split latents;
     SAEBench absorption / full absorption; the pre-specified intervention-based diagnostic (experiments/confirm_channels.py)
     -> C1 (absorber-subtraction restoration), C2 (calibrated probe-only encoder recall) and C3 (permuted-cosine
     null chance share); plus the V3-1 strict FPR-matched C2 test and wrong-category control.
Run: python experiments/v3_semantic_hierarchy.py [pythia|gemma|analyze]."""
import os, sys, json, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import torch
from math import exp, log
from sklearn import metrics
from sklearn.linear_model import LogisticRegression

TEMPLATES = ["Here is a word:", "The next word is", "She said the word", "He wrote about", "My notes mention",
             "The text was about", "They talked about", "Look at this:"]
CKPTS = {"pythia": [(w, a) for w in (12, 14, 16) for a in ("BatchTopK", "JumpRelu", "Standard", "MatryoshkaBatchTopK")],
         "gemma": [(w, a) for w in (14, 16) for a in ("BatchTopK", "JumpRelu", "MatryoshkaBatchTopK")]}
KSP_BATCH_SEM = 512


def build_data(model, ROOT):
    cache = os.path.join(ROOT, f"v3_cache/semantic_{model}.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    sys.path.insert(0, os.path.join(ROOT, "phase4"))
    W = json.load(open(os.path.join(ROOT, "experiments/v3_semantic_hierarchy_words.json")))["words"]
    cats = list(W.keys())
    if model == "pythia":
        from lm import load, resid
        tok, lm = load(); BOS = 0; enc = lambda s: tok(s)["input_ids"]
        fwd = lambda ids, am: resid(lm, ids)
    else:
        from lm_gemma import load, resid
        tok, lm = load(); BOS = 2; enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        fwd = lambda ids, am: resid(lm, ids, am)
    rows = []
    for ci, c in enumerate(cats):
        for w in W[c]:
            wid = enc(" " + w); assert len(wid) == 1, w
            for ti, t in enumerate(TEMPLATES):
                rows.append((ci, w, ti, [BOS] + enc(t) + wid))
    acts = []
    BS = 64
    for b in range(0, len(rows), BS):
        chunk = rows[b:b + BS]
        L = max(len(r[3]) for r in chunk)
        ids = torch.zeros(len(chunk), L, dtype=torch.long); am = torch.zeros(len(chunk), L, dtype=torch.long)
        for i, r in enumerate(chunk):
            ids[i, :len(r[3])] = torch.tensor(r[3]); am[i, :len(r[3])] = 1
        x = fwd(ids, am)
        acts.append(torch.stack([x[i, len(r[3]) - 1].float() for i, r in enumerate(chunk)]))
    X = torch.cat(acts)
    y = torch.tensor([r[0] for r in rows]); words = [r[1] for r in rows]; tmpl = torch.tensor([r[2] for r in rows])
    rng = np.random.default_rng(0)
    test_words = set()
    for c in cats:
        ws = list(W[c]); rng.shuffle(ws); test_words |= set(ws[:int(round(0.3 * len(ws)))])
    te = np.array([w in test_words for w in words]); tr = ~te
    K = len(cats)
    torch.manual_seed(42)
    try:
        from saebench_port import train_multi_probe
    except ImportError:  # the SAEBench adapter is not included (README.md, "SAEBench adapter")
        from saebench_constants import ADAPTER_MISSING
        raise RuntimeError(ADAPTER_MISSING) from None
    probe = train_multi_probe(X[tr], torch.nn.functional.one_hot(y[tr], K), num_probes=K, batch_size=64, num_epochs=50,
                              lr=1e-2, weight_decay=1e-4)
    with torch.no_grad():
        s_te = probe(X[te])
    yte = y[te]
    f1 = {c: float(metrics.f1_score((yte == i).numpy(), (s_te[:, i] > 0).numpy())) for i, c in enumerate(cats)}
    auc = {c: float(metrics.roc_auc_score((yte == i).numpy(), s_te[:, i].numpy())) for i, c in enumerate(cats)}
    ab_idx = [i for i in range(len(yte)) if s_te[i, yte[i]] > 0]
    D = dict(cats=cats, Xtr=X[tr], ytr=y[tr], Xte=X[te], yte=yte, wtr=[w for w, k in zip(words, tr) if k],
             wte=[w for w, k in zip(words, te) if k], probe_W=probe.weights.detach().clone(), probe_b=probe.biases.detach().clone(),
             f1_probe=f1, auroc_probe=auc, ab_idx=ab_idx, Xab=X[te][ab_idx], templates=TEMPLATES,
             n_words=len(set(words)), n_test_words=len(test_words))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    torch.save(D, cache)
    return D


def train_l1_probe_sparse(A_tr, ytr, m, K, seed=42):
    from experiments.confirmatory_p2_saebench import to_torch
    from saebench_constants import KSP_L1, KSP_EPOCHS
    torch.manual_seed(seed)
    Y = torch.nn.functional.one_hot(ytr, K).float()
    lin = torch.nn.Linear(m, K)
    pos = Y.sum(0)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=(len(Y) - pos) / pos)
    opt = torch.optim.Adam(lin.parameters(), lr=0.01, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=exp(log(1e-5 / 0.01) / KSP_EPOCHS))
    n = A_tr.shape[0]
    for _ in range(KSP_EPOCHS):
        perm = torch.randperm(n).numpy()
        for b in range(0, n, KSP_BATCH_SEM):
            idx = perm[b:b + KSP_BATCH_SEM]
            out = torch.sparse.mm(to_torch(A_tr[idx]), lin.weight.t()) + lin.bias
            loss = loss_fn(out, Y[idx]) + KSP_L1 * lin.weight.abs().sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return lin.weight.detach()


def split_features(A_tr, A_te, ytr, yte, m, cats):
    from saebench_constants import F1_JUMP_THRESHOLD, MAX_K
    Wl1 = train_l1_probe_sparse(A_tr, ytr, m, len(cats))
    ytr_np, yte_np = ytr.numpy(), yte.numpy()
    split, f1k1 = {}, {}
    for ci, c in enumerate(cats):
        prev, best = -100, []
        for k in range(1, MAX_K + 1):
            ids = Wl1[ci].topk(k).indices.numpy()
            sk = LogisticRegression(max_iter=500, class_weight="balanced").fit(A_tr[:, ids].toarray(), (ytr_np == ci).astype(np.int64))
            f1 = metrics.f1_score(yte_np == ci, A_te[:, ids].toarray() @ sk.coef_[0] + sk.intercept_[0] > 0.0)
            if k == 1:
                f1k1[c] = float(f1)
            if f1 > prev + F1_JUMP_THRESHOLD:
                prev, best = f1, ids.tolist()
            else:
                break
        split[c] = best
    return split, f1k1


def run_ckpt(p2, D, w, a):
    from experiments.confirm_channels import diagnose_letter, channel_table
    from v3_c2_specificity import batch_fire, fpr_matched_tau
    from saebench_constants import MIN_GT_PROBE_F1
    t0 = time.time()
    cats = D["cats"]
    sae = p2.load_sae(w, a)
    A_tr = p2.encode_sparse(sae, D["Xtr"]); A_te = p2.encode_sparse(sae, D["Xte"])
    split, f1k1 = split_features(A_tr, A_te, D["ytr"], D["yte"], sae.m, cats)
    yab = D["yte"][D["ab_idx"]].numpy(); X = D["Xab"]
    gen = torch.Generator().manual_seed(1234)
    evald = [c for c in cats if D["f1_probe"][c] > MIN_GT_PROBE_F1 and split[c]]
    U = sorted({j for c in evald for j in split[c]}); col = {j: q for q, j in enumerate(U)}
    _, _, fire = batch_fire(sae, X, U)
    per, rows_by = {}, {}
    hits = dict(fprm=0, wrong=0, full=0, silent=0, fprm_sil=0)
    for k_, c in enumerate(evald):
        ci = cats.index(c)
        idx = np.nonzero(yab == ci)[0]
        if len(idx) == 0:
            continue
        p = D["probe_W"][ci] / D["probe_W"][ci].norm()
        rows, sm = diagnose_letter(sae, X[torch.from_numpy(idx)], p, split[c], gen)
        for r in rows:
            r["cat"] = c
        rows_by[c] = rows
        # strict FPR-matched C2 + wrong-category control
        pos = yab == ci; neg = ~pos
        main_fire = fire[:, [col[j] for j in split[c]]].any(1).numpy()
        fpr_main = float((main_fire & neg).sum() / max(1, neg.sum()))
        s = (X @ p).numpy()
        tau = fpr_matched_tau(s[neg], fpr_main)
        fullm = np.array([r["full"] for r in rows]); silm = np.array([r["silent"] for r in rows])
        c2 = evald[(k_ + 1) % len(evald)]; c2i = cats.index(c2)
        pw = D["probe_W"][c2i] / D["probe_W"][c2i].norm(); sw = (X @ pw).numpy()
        negw = (yab != ci) & (yab != c2i)
        tau_w = fpr_matched_tau(sw[negw], fpr_main)
        sp = s[idx]; swp = sw[idx]
        tp, fp, fn = int((main_fire & pos).sum()), int((main_fire & neg).sum()), int((~main_fire & pos).sum())
        pm = s > tau
        tp3, fp3, fn3 = int((pm & pos).sum()), int((pm & neg).sum()), int((~pm & pos).sum())
        f1m = 2 * tp / max(1, 2 * tp + fp + fn); f1p = 2 * tp3 / max(1, 2 * tp3 + fp3 + fn3)
        hits["fprm"] += int((sp[fullm] > tau).sum()); hits["wrong"] += int((swp[fullm] > tau_w).sum())
        hits["full"] += int(fullm.sum()); hits["silent"] += int(silm.sum()); hits["fprm_sil"] += int((sp[silm] > tau).sum())
        per[c] = dict(n=len(idx), absorption=sm["absorption"], full_rate=sm["full_rate"], n_split=len(split[c]),
                      n_full=int(fullm.sum()), fpr_main=fpr_main, fpr_probe_fprm=float((s[neg] > tau).mean()),
                      f1_main=f1m, f1_probe_fprm=f1p,
                      fprm_recall_full=float((sp[fullm] > tau).mean()) if fullm.any() else None,
                      wrong_recall_full=float((swp[fullm] > tau_w).mean()) if fullm.any() else None,
                      share_C1=float(np.mean([r["channel"] == 1 for r in rows if r["full"]])) if fullm.any() else None,
                      share_C2=float(np.mean([r["channel"] == 2 for r in rows if r["full"]])) if fullm.any() else None,
                      share_C3=float(np.mean([r["channel"] == 3 for r in rows if r["full"]])) if fullm.any() else None)
    allrows = [r for c in rows_by for r in rows_by[c]]
    ct = channel_table(allrows)
    F = {c: [r for r in rr if r["full"]] for c, rr in rows_by.items()}
    ci95 = {}
    if any(F.values()):
        from experiments.confirmatory_p2_saebench import letter_boot
        for cc in (1, 2, 3):
            ci95[f"share_C{cc}"] = letter_boot(F, lambda r, cc=cc: r["channel"] == cc)
        for k in ("rest_full", "rest_orth", "probe_fires", "restR_full"):
            ci95[k] = letter_boot(F, lambda r, k=k: r[k])
    out = dict(width=2 ** w, arch=a, n_cats_evaluated=len(per),
               absorption=float(np.mean([v["absorption"] for v in per.values()])) if per else None,
               full_absorption=float(np.mean([v["full_rate"] for v in per.values()])) if per else None,
               mean_split=float(np.mean([len(split[c]) for c in per])) if per else None, ksparse_f1_k1=float(np.mean(list(f1k1.values()))),
               channels=ct, channels_ci=ci95,
               C2_fprm_recall_full=hits["fprm"] / max(1, hits["full"]), C2_fprm_recall_silent=hits["fprm_sil"] / max(1, hits["silent"]),
               wrong_recall_full=hits["wrong"] / max(1, hits["full"]),
               fpr_main=float(np.mean([v["fpr_main"] for v in per.values()])), fpr_probe_fprm=float(np.mean([v["fpr_probe_fprm"] for v in per.values()])),
               f1_main=float(np.mean([v["f1_main"] for v in per.values()])), f1_probe_fprm=float(np.mean([v["f1_probe_fprm"] for v in per.values()])),
               per_category=per, split=split, seconds=time.time() - t0)
    return out


def worker(model):
    import v3_common as cw
    p2 = cw.setup(model)
    D = build_data(model, cw.ROOT)
    outp = os.path.join(cw.ROOT, f"results/v3_semantic_hierarchy_{model}.json")
    res = json.load(open(outp)) if os.path.exists(outp) else dict(checkpoints={})
    res["data"] = dict(cats=D["cats"], n_words=D["n_words"], n_test_words=D["n_test_words"], n_train_prompts=len(D["ytr"]),
                       n_test_prompts=len(D["yte"]), n_absorption_prompts=len(D["ab_idx"]), f1_probe=D["f1_probe"],
                       auroc_probe=D["auroc_probe"], mean_f1=float(np.mean(list(D["f1_probe"].values()))),
                       mean_auroc=float(np.mean(list(D["auroc_probe"].values()))), templates=D["templates"])
    print(model, "probe mean F1 %.3f min %.3f | AUROC mean %.4f min %.4f | n_ab %d" % (
        res["data"]["mean_f1"], min(D["f1_probe"].values()), res["data"]["mean_auroc"], min(D["auroc_probe"].values()), len(D["ab_idx"])), flush=True)
    for w, a in CKPTS[model]:
        key = f"{2 ** w}/{a}"
        if key in res["checkpoints"]:
            continue
        o = run_ckpt(p2, D, w, a)
        res["checkpoints"][key] = o
        ch = o["channels"]
        print(model, key, "abs %.3f full %.3f nfull %d | C1/C2/C3 %s | rest_full %.3f probe %.3f chance %.3f | FPRm-C2 %.3f wrong %.3f FPR %.4f | %.0fs" % (
            o["absorption"], o["full_absorption"], ch.get("n_full", 0), [round(ch.get(f"share_C{c}", float("nan")), 3) for c in (1, 2, 3)],
            ch.get("rest_full", float("nan")), ch.get("probe_fires", float("nan")), ch.get("chance_explained", float("nan")),
            o["C2_fprm_recall_full"], o["wrong_recall_full"], o["fpr_main"], o["seconds"]), flush=True)
        json.dump(res, open(outp, "w"))


def analyze():
    import v3_common as cw
    from scipy import stats
    res = dict(models={}, aggregate={})
    for m in ("pythia", "gemma"):
        f = os.path.join(cw.ROOT, f"results/v3_semantic_hierarchy_{m}.json")
        if os.path.exists(f):
            res["models"][m] = json.load(open(f))
    for m, R in list(res["models"].items()) + [("all", None)]:
        cks = [c for mm, RR in res["models"].items() for c in RR["checkpoints"].values()] if R is None else list(R["checkpoints"].values())
        cks = [c for c in cks if c["channels"].get("n_full", 0) > 0]
        g = lambda k: [c["channels"][k] for c in cks]
        nf = sum(c["channels"]["n_full"] for c in cks)
        pooled = lambda k: sum(c["channels"][k] * c["channels"]["n_full"] for c in cks) / max(1, nf)
        A = {k: cw.mean_ci(g(k)) for k in ("share_C1", "share_C2", "share_C3", "rest_full", "rest_orth", "probe_fires", "chance_explained_capped", "restR_full")}
        A.update({k: cw.mean_ci([c[k] for c in cks]) for k in ("full_absorption", "absorption", "C2_fprm_recall_full", "wrong_recall_full", "fpr_main", "fpr_probe_fprm", "f1_main", "f1_probe_fprm")})
        A["pooled"] = {k: pooled(k) for k in ("share_C1", "share_C2", "share_C3", "rest_full", "probe_fires")}
        A["pooled"]["C2_fprm_recall_full"] = sum(c["C2_fprm_recall_full"] * c["channels"]["n_full"] for c in cks) / max(1, nf)
        A["pooled"]["wrong_recall_full"] = sum(c["wrong_recall_full"] * c["channels"]["n_full"] for c in cks) / max(1, nf)
        A["n_full_total"] = nf; A["n_checkpoints"] = len(cks)
        ws = [np.log2(c["width"]) for c in cks]
        if len(cks) >= 4:
            A["spearman_width_full"] = list(map(float, stats.spearmanr(ws, [c["full_absorption"] for c in cks])))
            A["spearman_width_chance"] = list(map(float, stats.spearmanr(ws, g("chance_explained_capped"))))
        res["aggregate"][m] = A
    json.dump(res, open(os.path.join(cw.ROOT, "results/v3_semantic_hierarchy.json"), "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("pythia", "gemma"):
        worker(sys.argv[1]); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        analyze(); sys.exit()
    for m in ("pythia", "gemma"):
        subprocess.run([sys.executable, __file__, m], check=True)
    analyze()

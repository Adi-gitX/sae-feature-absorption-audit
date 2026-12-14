"""V3-1: Channel-2 other-letter specificity / precision control on ALL official SAEBench checkpoints
(18 Pythia-160M L8 + 8 Gemma-2-2B L12). Closes mock-review weakness #1 ("the probe-only encoder may just fire on
everything").

For every checkpoint and every evaluable letter L (GT-probe F1 > MIN_GT_PROBE_F1 and non-empty official split; split
latents are the stored ones from the P2 run), on the cached SAEBench absorption prompts (all letters):
  positives  = prompts of letter L;   negatives = prompts of every other letter (same ICL template/distribution).
  * SAE main-latent classifier: "any split[L] latent fires" -> TPR/FPR/precision/F1.
  * Calibrated probe-only encoder (exactly as in the P2 diagnostic): per main j, a_p fitted on L-prompts where j fires
    and af == 0; fires if a_p (x-b_dec).p + c_j > thr_j(x). -> TPR, recall on silent / full-absorption L-prompts,
    FPR/precision/F1.
  * STRICT FPR-matched test: score s = x.p, threshold tau = the (k+1)-th largest negative score with
    k = floor(FPR_main * n_neg), so FPR_probe <= FPR_main exactly (at least as selective as the SAE's own main).
    Report recall on silent full-absorption prompts (FPR-matched C2 recall), silent prompts, all positives,
    precision, F1.
  * Wrong-letter negative control: the same FPR-matched procedure with the probe of a different letter L'
    (next evaluable letter), negatives = prompts of letters not in {L, L'}; recall on L's full-absorption prompts.
  * AUROC of s (L vs other letters; full-absorption L-prompts vs other letters).
Run: python experiments/v3_c2_specificity.py   (both models, ~10 min CPU)."""
import os, sys, json, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import torch
from sklearn import metrics


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp > 0 else float("nan")
    r = tp / (tp + fn) if tp + fn > 0 else float("nan")
    f = 2 * p * r / (p + r) if (tp + fp > 0 and tp + fn > 0 and p + r > 0) else 0.0
    return p, r, f


def fpr_matched_tau(neg_scores, fpr_budget):
    s = np.sort(np.asarray(neg_scores))[::-1]
    k = int(np.floor(fpr_budget * len(s) + 1e-9))
    return float(s[k]) if k < len(s) else -np.inf


@torch.no_grad()
def batch_fire(sae, X, U, bs=1024):
    """pre, per-row firing threshold and firing flags of latents U on rows X."""
    U_t = torch.tensor(U, dtype=torch.long)
    pre_o, thr_o, fire_o = [], [], []
    for i in range(0, len(X), bs):
        Pb = sae.pre(X[i:i + bs])
        F, _ = sae.fires_and_acts(Pb)
        pu = Pb[:, U_t]
        if sae.kind == "topk":
            Rv = Pb.clamp_min(0).topk(sae.k + 1, dim=-1).values         # [n,k+1]
            inK = F[:, U_t]
            thr = torch.where(inK, Rv[:, sae.k:sae.k + 1].expand_as(pu), Rv[:, sae.k - 1:sae.k].expand_as(pu)).clamp_min(0)
        elif sae.kind == "threshold":
            thr = torch.full_like(pu, max(float(sae.thr), 0.0))
        elif sae.kind == "jumprelu":
            thr = sae.thr[U_t][None, :].clamp_min(0).expand_as(pu).clone()
        else:
            thr = torch.zeros_like(pu)
        pre_o.append(pu); thr_o.append(thr); fire_o.append(F[:, U_t])
    return torch.cat(pre_o), torch.cat(thr_o), torch.cat(fire_o)


def run_ckpt(p2, cw, P, R, key):
    from experiments.confirm_channels import word_absorption
    from saebench_constants import LETTERS, MIN_GT_PROBE_F1
    t0 = time.time()
    w, a = p2_parse(key)
    sae = p2.load_sae(w, a)
    split = R["checkpoints"][key]["split"]
    X = P["Xab"]; yab = P["yte"][P["ab_idx"]].numpy()
    letters = [L for L in LETTERS if P["f1_probe"][L] > MIN_GT_PROBE_F1 and split.get(L)]
    U = sorted({j for L in letters for j in split[L]})
    col = {j: q for q, j in enumerate(U)}
    pre, thr, fire = batch_fire(sae, X, U)
    Xc = X - sae.b_dec
    per = {}
    for li_, L in enumerate(letters):
        li = LETTERS.index(L)
        mains = split[L]; mc = [col[j] for j in mains]
        pos = yab == li; neg = ~pos
        if pos.sum() == 0:
            continue
        p = P["probe_W"][li] / P["probe_W"][li].norm()
        s = (X @ p).numpy()
        zp = (Xc @ p)
        main_fire = fire[:, mc].any(1).numpy()
        # full-absorption flags on L prompts (official SAEBench criterion, same as P2)
        idx = np.nonzero(pos)[0]
        A = sae.encode(X[torch.from_numpy(idx)])
        cos = sae.W @ p
        afs, fulls = [], []
        for r in range(len(idx)):
            af, full, _ = word_absorption(A[r], cos, float(s[idx[r]]), mains)
            afs.append(af); fulls.append(full)
        afs = np.array(afs); fulls = np.array(fulls)
        full_mask = np.zeros(len(X), bool); full_mask[idx[fulls]] = True
        silent_mask = pos & ~main_fire
        # calibrated probe-only encoder (identical to confirm_channels.diagnose_letter)
        probe_fire = np.zeros(len(X), bool)
        for j, q in zip(mains, mc):
            okm = np.zeros(len(X), bool); okm[idx] = fire[idx, q].numpy() & (afs == 0)
            if okm.sum() < 5:
                continue
            mk = torch.from_numpy(okm)
            y = pre[:, q] - sae.c[j]
            a_p = float((zp[mk] * y[mk]).sum() / (zp[mk] ** 2).sum().clamp_min(1e-12))
            probe_fire |= ((a_p * zp + sae.c[j]) > thr[:, q]).numpy()
        n_neg = int(neg.sum())
        # SAE main
        tp, fp, fn = int((main_fire & pos).sum()), int((main_fire & neg).sum()), int((~main_fire & pos).sum())
        mp_, mr_, mf_ = prf(tp, fp, fn); fpr_main = fp / n_neg
        # calibrated probe
        tp2, fp2, fn2 = int((probe_fire & pos).sum()), int((probe_fire & neg).sum()), int((~probe_fire & pos).sum())
        cp_, cr_, cf_ = prf(tp2, fp2, fn2)
        # FPR-matched probe
        tau = fpr_matched_tau(s[neg], fpr_main)
        pm = s > tau
        tp3, fp3, fn3 = int((pm & pos).sum()), int((pm & neg).sum()), int((~pm & pos).sum())
        fp_, fr_, ff_ = prf(tp3, fp3, fn3)
        # wrong-letter control
        L2 = letters[(li_ + 1) % len(letters)]; l2 = LETTERS.index(L2)
        p_w = P["probe_W"][l2] / P["probe_W"][l2].norm()
        sw = (X @ p_w).numpy()
        neg_w = (yab != li) & (yab != l2)
        tau_w = fpr_matched_tau(sw[neg_w], fpr_main)
        nf = int(full_mask.sum()); ns = int(silent_mask.sum())
        auc = float(metrics.roc_auc_score(pos[pos | neg], s[pos | neg]))
        auc_full = float(metrics.roc_auc_score(np.r_[np.ones(nf), np.zeros(n_neg)], np.r_[s[full_mask], s[neg]])) if nf else None
        per[L] = dict(n_pos=int(pos.sum()), n_neg=n_neg, n_full=nf, n_silent=ns, n_split=len(mains),
                      main=dict(tpr=mr_, fpr=fpr_main, precision=mp_, f1=mf_),
                      probe_cal=dict(tpr=cr_, fpr=fp2 / n_neg, precision=cp_, f1=cf_,
                                     hits_full=int((probe_fire & full_mask).sum()), hits_silent=int((probe_fire & silent_mask).sum())),
                      probe_fprm=dict(tau=tau, tpr=fr_, fpr=fp3 / n_neg, precision=fp_, f1=ff_,
                                      hits_full=int((pm & full_mask).sum()), hits_silent=int((pm & silent_mask).sum())),
                      wrong=dict(letter=L2, fpr=float((sw[neg_w] > tau_w).mean()), hits_full=int((sw[full_mask] > tau_w).sum()),
                                 hits_silent=int((sw[silent_mask] > tau_w).sum())),
                      auroc=auc, auroc_full_vs_neg=auc_full)
    # pooled per-checkpoint summary
    S = lambda f: sum(f(v) for v in per.values())
    nfull, nsil = S(lambda v: v["n_full"]), S(lambda v: v["n_silent"])
    mac = lambda f: float(np.nanmean([f(v) for v in per.values()]))
    summ = dict(n_letters=len(per), n_full=nfull, n_silent=nsil,
                C2_cal_recall_full=S(lambda v: v["probe_cal"]["hits_full"]) / max(1, nfull),
                C2_fprm_recall_full=S(lambda v: v["probe_fprm"]["hits_full"]) / max(1, nfull),
                C2_fprm_recall_silent=S(lambda v: v["probe_fprm"]["hits_silent"]) / max(1, nsil),
                wrong_recall_full=S(lambda v: v["wrong"]["hits_full"]) / max(1, nfull),
                wrong_recall_silent=S(lambda v: v["wrong"]["hits_silent"]) / max(1, nsil),
                fpr_main=mac(lambda v: v["main"]["fpr"]), fpr_probe_cal=mac(lambda v: v["probe_cal"]["fpr"]),
                fpr_probe_fprm=mac(lambda v: v["probe_fprm"]["fpr"]), fpr_wrong=mac(lambda v: v["wrong"]["fpr"]),
                f1_main=mac(lambda v: v["main"]["f1"]), f1_probe_cal=mac(lambda v: v["probe_cal"]["f1"]), f1_probe_fprm=mac(lambda v: v["probe_fprm"]["f1"]),
                prec_main=mac(lambda v: v["main"]["precision"]), prec_probe_cal=mac(lambda v: v["probe_cal"]["precision"]),
                prec_probe_fprm=mac(lambda v: v["probe_fprm"]["precision"]),
                tpr_main=mac(lambda v: v["main"]["tpr"]), tpr_probe_fprm=mac(lambda v: v["probe_fprm"]["tpr"]),
                max_fpr_excess=float(max(v["probe_fprm"]["fpr"] - v["main"]["fpr"] for v in per.values())),
                auroc=mac(lambda v: v["auroc"]), auroc_full=mac(lambda v: v["auroc_full_vs_neg"] if v["auroc_full_vs_neg"] is not None else np.nan),
                p2_share_C2=R["checkpoints"][key]["channels"].get("share_C2"),
                p2_probe_fires=R["checkpoints"][key]["channels"].get("probe_fires"), seconds=time.time() - t0)
    return dict(summary=summ, per_letter=per)


def p2_parse(key):
    from v3_common import parse_key
    return parse_key(key)


def worker(model):
    import v3_common as cw
    p2 = cw.setup(model)
    P, Xe, R = cw.load_data(model)
    out = {}
    for key in cw.ckpt_list(R):
        out[key] = run_ckpt(p2, cw, P, R, key)
        s = out[key]["summary"]
        print(model, key, "nfull %d | FPR main %.4f cal %.4f fprm %.4f | C2 cal %.3f (P2 %.3f) FPRm %.3f wrong %.3f | F1 main %.3f fprm %.3f | %.0fs" % (
            s["n_full"], s["fpr_main"], s["fpr_probe_cal"], s["fpr_probe_fprm"], s["C2_cal_recall_full"], s["p2_probe_fires"],
            s["C2_fprm_recall_full"], s["wrong_recall_full"], s["f1_main"], s["f1_probe_fprm"], s["seconds"]), flush=True)
    json.dump(out, open(os.path.join(cw.ROOT, f"results/v3_c2_specificity_{model}.json"), "w"))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(sys.argv[1]); sys.exit()
    import v3_common as cw
    for m in ("pythia", "gemma"):
        if not os.path.exists(os.path.join(cw.ROOT, f"results/v3_c2_specificity_{m}.json")) or os.environ.get("FORCE"):
            subprocess.run([sys.executable, __file__, m], check=True)
    res = dict(checkpoints={})
    for m in ("pythia", "gemma"):
        for k, v in json.load(open(os.path.join(cw.ROOT, f"results/v3_c2_specificity_{m}.json"))).items():
            res["checkpoints"][f"{m}/{k}"] = v
    agg = {}
    groups = {"pythia": lambda k: k.startswith("pythia/"), "gemma": lambda k: k.startswith("gemma/"), "all": lambda k: True}
    fields = ["C2_cal_recall_full", "C2_fprm_recall_full", "C2_fprm_recall_silent", "wrong_recall_full", "fpr_main",
              "fpr_probe_cal", "fpr_probe_fprm", "fpr_wrong", "f1_main", "f1_probe_cal", "f1_probe_fprm", "prec_main",
              "prec_probe_fprm", "tpr_main", "tpr_probe_fprm", "auroc", "auroc_full", "max_fpr_excess"]
    for g, fn in groups.items():
        ks = [k for k in res["checkpoints"] if fn(k)]
        agg[g] = {f: cw.mean_ci([res["checkpoints"][k]["summary"][f] for k in ks]) for f in fields}
        agg[g]["n_checkpoints"] = len(ks)
        # pooled over all full-absorption prompts of the group
        nf = sum(res["checkpoints"][k]["summary"]["n_full"] for k in ks)
        agg[g]["pooled_C2_fprm_recall_full"] = sum(res["checkpoints"][k]["summary"]["C2_fprm_recall_full"] * res["checkpoints"][k]["summary"]["n_full"] for k in ks) / nf
        agg[g]["pooled_wrong_recall_full"] = sum(res["checkpoints"][k]["summary"]["wrong_recall_full"] * res["checkpoints"][k]["summary"]["n_full"] for k in ks) / nf
        agg[g]["n_full_total"] = nf
        agg[g]["n_ckpt_fprm_recall_gt_wrong"] = int(sum(res["checkpoints"][k]["summary"]["C2_fprm_recall_full"] > res["checkpoints"][k]["summary"]["wrong_recall_full"] for k in ks))
    res["aggregate"] = agg
    json.dump(res, open(os.path.join(cw.ROOT, "results/v3_c2_specificity.json"), "w"), indent=1)
    for g in agg:
        a = agg[g]
        print(g, {f: (round(a[f]["mean"], 4), [round(x, 4) for x in a[f]["ci95"]], round(a[f]["min"], 4), round(a[f]["max"], 4)) for f in ["C2_fprm_recall_full", "wrong_recall_full", "fpr_main", "fpr_probe_fprm", "f1_main", "f1_probe_fprm", "C2_cal_recall_full", "fpr_probe_cal"]})

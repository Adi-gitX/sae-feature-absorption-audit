"""V5 probe-selection-bias validation (no SAE is trained; frozen official checkpoints; cached activations).

Residual selection steps in the SAEBench-faithful pipeline (Exp. 3/4) that this script quantifies:
 (A) k-sparse parent selection: the L1 probe and the per-k logistic regressions are fit on TRAIN words, but k (the F1-jump
     stopping rule, SAEBench's own procedure) is chosen by F1 on the TEST split, whose words are the same words from which
     the absorption prompts are built (different ICL contexts). HELD-OUT protocol: a seeded, word-disjoint 80/20 split of
     the TRAIN words (train'/val); L1 probe + logistic regressions fit on train', k chosen on val, and every absorption
     metric evaluated on the untouched test-word absorption prompts. Both the official split (stored in the P2 JSON) and
     the held-out split are re-evaluated here with identical code.
 (B) FPR-matched probe threshold (Exp. 4): tau and the main latents' FPR budget are computed on the same other-letter
     negatives on which FPR is reported. HELD-OUT protocol: negatives split word-disjointly 50/50 (seeded); FPR budget
     and tau are set on half A; main-latent FPR, probe FPR and recall on full-absorption prompts are reported with that
     tau, FPRs measured on the held-out half B. (Positives never enter tau.)
Usage: [SPLIT_SEED=s] python experiments/v5_probe_bias_validation.py {pythia,gemma}  -> results/v5_probe_bias_validation_{model}[_seed{s}].json"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import numpy as np
import v3_common as cw

MODEL = sys.argv[1] if len(sys.argv) > 1 else "pythia"
p2 = cw.setup(MODEL)
import torch
from experiments.confirm_channels import diagnose_letter, channel_table
from saebench_constants import LETTERS, MIN_GT_PROBE_F1
from v3_c2_specificity import batch_fire, fpr_matched_tau, prf

SEED = int(os.environ.get("SPLIT_SEED", 0))   # seeds 1, 2: split-seed sensitivity of the held-out selection
P, Xe, R = cw.load_data(MODEL)
OUT = os.path.join(ROOT, f"results/v5_probe_bias_validation_{MODEL}" + (f"_seed{SEED}" if SEED else "") + ".json")


def word_split(words, frac, seed):
    u = sorted(set(words)); rng = np.random.default_rng(seed); rng.shuffle(u)
    hold = set(u[:int(round(frac * len(u)))])
    return np.array([w in hold for w in words])


va_mask = word_split(P["wtr"], 0.2, SEED)
ytr = P["ytr"]
yab = P["yte"][P["ab_idx"]]
ab_words = [P["wte"][i] for i in P["ab_idx"]]
negA_mask = ~word_split(ab_words, 0.5, SEED + 1)          # True = calibration half A


def eval_split(sae, split):
    gen = torch.Generator().manual_seed(1234)
    per_letter, rows_by = {}, {}
    for li, L in enumerate(LETTERS):
        if P["f1_probe"][L] <= MIN_GT_PROBE_F1 or not split.get(L):
            continue
        idx = (yab == li).nonzero().flatten()
        if len(idx) == 0:
            continue
        p = P["probe_W"][li] / P["probe_W"][li].norm()
        rows, sm = diagnose_letter(sae, P["Xab"][idx], p, split[L], gen)
        per_letter[L] = sm; rows_by[L] = rows
    allrows = [r for L in rows_by for r in rows_by[L]]
    ct = channel_table(allrows)
    return dict(full_absorption=float(np.mean([v["full_rate"] for v in per_letter.values()])),
                absorption=float(np.mean([v["absorption"] for v in per_letter.values()])),
                n_letters=len(per_letter), **{k: ct.get(k) for k in ["n_full", "share_C1", "share_C2", "share_C3", "rest_full",
                                                                     "rest_orth", "probe_fires", "chance_explained"]})


def fpr_heldout(sae, split):
    X = P["Xab"]; y = yab.numpy()
    letters = [L for L in LETTERS if P["f1_probe"][L] > MIN_GT_PROBE_F1 and split.get(L)]
    U = sorted({j for L in letters for j in split[L]}); col = {j: q for q, j in enumerate(U)}
    _, _, fire = batch_fire(sae, X, U)
    from experiments.confirm_channels import word_absorption
    tot = dict(n_full=0, hits_insample=0, hits_heldout_tau=0)
    per = {}
    for L in letters:
        li = LETTERS.index(L); mains = split[L]; mc = [col[j] for j in mains]
        pos = y == li; neg = ~pos
        if pos.sum() == 0:
            continue
        p = P["probe_W"][li] / P["probe_W"][li].norm()
        s = (X @ p).numpy()
        main_fire = fire[:, mc].any(1).numpy()
        idx = np.nonzero(pos)[0]
        A = sae.encode(X[torch.from_numpy(idx)]); cos = sae.W @ p
        fulls = np.array([word_absorption(A[r], cos, float(s[idx[r]]), mains)[1] for r in range(len(idx))])
        full_mask = np.zeros(len(X), bool); full_mask[idx[fulls]] = True
        nA, nB = neg & negA_mask, neg & ~negA_mask
        fpr_all = float(main_fire[neg].mean()); tau_all = fpr_matched_tau(s[neg], fpr_all)
        fprA = float(main_fire[nA].mean()); tauA = fpr_matched_tau(s[nA], fprA)
        per[L] = dict(n_full=int(full_mask.sum()), fpr_main_all=fpr_all, fpr_probe_insample=float((s[neg] > tau_all).mean()),
                      fpr_main_A=fprA, fpr_main_B=float(main_fire[nB].mean()), fpr_probe_B=float((s[nB] > tauA).mean()),
                      hits_insample=int((s[full_mask] > tau_all).sum()), hits_heldout_tau=int((s[full_mask] > tauA).sum()))
        for k in tot:
            tot[k] += per[L][k]
    ex = [v["fpr_probe_B"] - v["fpr_main_B"] for v in per.values()]
    return dict(n_letters=len(per), n_full=tot["n_full"],
                fprm_recall_full_insample=tot["hits_insample"] / max(1, tot["n_full"]),
                fprm_recall_full_heldout_tau=tot["hits_heldout_tau"] / max(1, tot["n_full"]),
                mean_fpr_main_B=float(np.mean([v["fpr_main_B"] for v in per.values()])),
                mean_fpr_probe_B=float(np.mean([v["fpr_probe_B"] for v in per.values()])),
                mean_fpr_excess_B=float(np.mean(ex)), max_fpr_excess_B=float(np.max(ex)),
                n_letters_probe_fpr_gt_main_B=int(sum(e > 0 for e in ex)), per_letter=per)


res = json.load(open(OUT)) if os.path.exists(OUT) else dict(model=MODEL, protocol=__doc__, seed=SEED,
        n_train_words=int(len(set(P["wtr"]))), n_val_words=int(len(set(np.array(P["wtr"])[va_mask]))),
        n_train_prompts_fit=int((~va_mask).sum()), n_val_prompts=int(va_mask.sum()),
        n_test_words=int(len(set(P["wte"]))), n_absorption_prompts=int(len(yab)),
        train_test_word_overlap=int(len(set(P["wtr"]) & set(P["wte"]))), checkpoints={})
for key in cw.ckpt_list(R):
    if key in res["checkpoints"]:
        continue
    t0 = time.time()
    w, a = cw.parse_key(key)
    sae = p2.load_sae(w, a)
    A_tr = p2.encode_sparse(sae, P["Xtr"])
    tr_idx = np.nonzero(~va_mask)[0]; va_idx = np.nonzero(va_mask)[0]
    split_ho, f1k1 = p2.split_features(A_tr[tr_idx], A_tr[va_idx], ytr[torch.from_numpy(tr_idx)], ytr[torch.from_numpy(va_idx)], sae.m)
    split_off = R["checkpoints"][key]["split"]
    common = [L for L in split_off if L in split_ho]
    same = sum(sorted(split_off[L]) == sorted(split_ho[L]) for L in common)
    jac = [len(set(split_off[L]) & set(split_ho[L])) / len(set(split_off[L]) | set(split_ho[L])) for L in common]
    off = eval_split(sae, split_off); ho = eval_split(sae, split_ho)
    fb = fpr_heldout(sae, split_off)
    res["checkpoints"][key] = dict(official=off, heldout=ho, delta={k: (ho[k] - off[k]) if isinstance(off[k], float) and isinstance(ho[k], float) else None for k in off},
                                   p2_reported=dict(full_absorption=R["checkpoints"][key]["full_absorption"], n_full=R["checkpoints"][key]["channels"].get("n_full"),
                                                    share_C1=R["checkpoints"][key]["channels"].get("share_C1"), share_C2=R["checkpoints"][key]["channels"].get("share_C2")),
                                   split_identical_letters=int(same), split_letters=len(common), split_mean_jaccard=float(np.mean(jac)),
                                   mean_split_official=float(np.mean([len(split_off[L]) for L in common])), mean_split_heldout=float(np.mean([len(split_ho[L]) for L in common])),
                                   split_heldout=split_ho, fpr_heldout=fb, seconds=time.time() - t0)
    print(MODEL, key, "full off %.4f ho %.4f | C1 %.3f/%.3f C2 %.3f/%.3f C3 %.3f/%.3f | rest_full %.4f/%.4f | same %d/%d jac %.2f | FPRm recall in %.3f ho %.3f | FPR_B main %.4f probe %.4f max_ex %.4f | %.0fs" % (
        off["full_absorption"], ho["full_absorption"], off["share_C1"], ho["share_C1"], off["share_C2"], ho["share_C2"], off["share_C3"], ho["share_C3"],
        off["rest_full"], ho["rest_full"], same, len(common), np.mean(jac), fb["fprm_recall_full_insample"], fb["fprm_recall_full_heldout_tau"],
        fb["mean_fpr_main_B"], fb["mean_fpr_probe_B"], fb["max_fpr_excess_B"], time.time() - t0), flush=True)
    json.dump(res, open(OUT, "w"))
print("done", MODEL, flush=True)

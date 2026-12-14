"""Gemma-2-2B L12 first-letter probing data for P2 (same SAEBench-faithful construction as phase4/prepare.py:
template '{word} has the first letter:', token position -6, 10 ICL examples, 80/20 vocab split, GT logistic probe,
absorption prompts = test words with probe score > 0, ICL examples drawn from the full vocab).
Pre-specified computational reduction for CPU: after the seeded 80/20 split, 8,000 train words and 3,000 test words
are used (SAEBench uses all). Also caches 64 x 128-token pile-10k windows (BOS dropped) for L0 / FVU validation.
Right padding (exact for a causal LM at the read position)."""
import sys, os, json, time, random
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "phase4"))
import numpy as np, torch
from lm_gemma import load, resid, LAYER, MODEL
try:
    from saebench_port import get_alpha_tokens_with_ids, create_icl_prompt, train_multi_probe, LETTERS
except ImportError:  # the SAEBench adapter is not included (README.md, "SAEBench adapter")
    from saebench_constants import ADAPTER_MISSING
    raise SystemExit(ADAPTER_MISSING)
torch.set_num_threads(int(os.environ.get("THREADS", 8)))
C = os.path.join(ROOT, "confirm_cache", "gemma")
os.makedirs(C, exist_ok=True)
TEMPLATE, POS, BOS = "{word} has the first letter:", -6, 2
N_TR, N_TE, BS = 8000, 3000, 32
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
tok, model = load()
d = model.config.hidden_size

random.seed(42)
vocab, word2id = get_alpha_tokens_with_ids(tok)
log("alpha vocab", len(vocab))


def prompt_acts(prompts):
    toks, keep = [], []
    for i, p in enumerate(prompts):
        ids = [BOS] + tok(p.base, add_special_tokens=False)["input_ids"]
        if len(ids) >= 6 and ids[POS] == word2id[p.word]:
            toks.append(ids); keep.append(i)
    order = sorted(range(len(toks)), key=lambda j: len(toks[j]))
    acts = torch.zeros(len(toks), d)
    for b in range(0, len(order), BS):
        jj = order[b:b + BS]
        L = max(len(toks[j]) for j in jj)
        ids = torch.zeros(len(jj), L, dtype=torch.long); am = torch.zeros(len(jj), L, dtype=torch.long)
        for r, j in enumerate(jj):
            ids[r, :len(toks[j])] = torch.tensor(toks[j]); am[r, :len(toks[j])] = 1
        x = resid(model, ids, am)
        for r, j in enumerate(jj):
            acts[j] = x[r, len(toks[j]) + POS]
        if (b // BS) % 50 == 0:
            log("  batch", b // BS, "/", (len(order) + BS - 1) // BS)
    return acts, keep


shuffled = random.sample(vocab, len(vocab))
split = int(len(shuffled) * 0.8)
tr_v, te_v = shuffled[:split], shuffled[split:]
rs = random.Random(7)
tr_s, te_s = rs.sample(tr_v, N_TR), rs.sample(te_v, N_TE)
tr_p = [create_icl_prompt(w, tr_v, TEMPLATE, max_icl_examples=10, prepend_separator_to_first_example=True) for w in tr_s]
te_p = [create_icl_prompt(w, te_v, TEMPLATE, max_icl_examples=10, prepend_separator_to_first_example=True) for w in te_s]
Xtr, ktr = prompt_acts(tr_p); log("train acts", Xtr.shape)
Xte, kte = prompt_acts(te_p); log("test acts", Xte.shape)
lab = lambda p: LETTERS.index(p.answer.strip().lower())
ytr = torch.tensor([lab(tr_p[i]) for i in ktr]); yte = torch.tensor([lab(te_p[i]) for i in kte])
wtr = [tr_p[i].word for i in ktr]; wte = [te_p[i].word for i in kte]
torch.manual_seed(42)
probe = train_multi_probe(Xtr, torch.nn.functional.one_hot(ytr, 26), num_probes=26, batch_size=64, num_epochs=50,
                          lr=1e-2, weight_decay=1e-4)
from sklearn import metrics
with torch.no_grad():
    s_te = probe(Xte)
f1 = {L: float(metrics.f1_score((yte == i).numpy(), (s_te[:, i] > 0).numpy())) for i, L in enumerate(LETTERS)}
log("GT probe F1", {k: round(v, 3) for k, v in f1.items()}, "n>0.6:", sum(v > 0.6 for v in f1.values()))
cand = [i for i, w in enumerate(wte) if s_te[i, yte[i]] > 0]
ab_p = [create_icl_prompt(wte[i], vocab, TEMPLATE, max_icl_examples=10, prepend_separator_to_first_example=True) for i in cand]
Xab, kab = prompt_acts(ab_p)
ab_idx = [cand[j] for j in kab]
log("absorption prompts", Xab.shape)
torch.save(dict(Xtr=Xtr, ytr=ytr, wtr=wtr, Xte=Xte, yte=yte, wte=wte, probe_W=probe.weights.detach().clone(),
                probe_b=probe.biases.detach().clone(), probe_scores_te=s_te, f1_probe=f1, Xab=Xab, ab_idx=ab_idx,
                ab_prompts=[ab_p[j].base for j in kab]), f"{C}/probe_data.pt")
# generic text activations for L0 / FVU validation
from datasets import load_dataset
ds = load_dataset("NeelNanda/pile-10k", split="train")
order = np.random.default_rng(0).permutation(len(ds))[9000:]
seqs = []
for i in order:
    ids = tok(ds[int(i)]["text"], add_special_tokens=False)["input_ids"]
    if len(ids) >= 127:
        seqs.append([BOS] + ids[:127])
    if len(seqs) >= 64:
        break
E = []
for b in range(0, 64, 16):
    E.append(resid(model, torch.tensor(seqs[b:b + 16]))[:, 1:].reshape(-1, d))
torch.save(torch.cat(E).half(), f"{C}/eval_acts.pt")
json.dump(dict(model=MODEL, layer=LAYER, d=d, vocab=len(vocab), n_train_words=N_TR, n_test_words=N_TE, probe_train=len(ytr),
               probe_test=len(yte), f1_probe=f1, n_letters_f1_gt_0p6=sum(v > 0.6 for v in f1.values()),
               n_absorption_prompts=int(Xab.shape[0]), dtype="bfloat16", seconds=time.time() - t0), open(f"{C}/meta.json", "w"), indent=1)
log("done")

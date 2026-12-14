"""Phase-4 data preparation (run once): caches Pythia residual activations from The Pile (NeelNanda/pile-10k),
held-out CE-eval sequences, and the SAEBench first-letter probing data + ground-truth probe.
Faithful to SAEBench sae_bench/evals/absorption (vocab.get_alpha_tokens, prompting.create_icl_prompt,
probing.create_dataset_probe_training / train_multi_probe, template '{word} has the first letter:', pos -6)."""
import sys, os, json, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from lm import load, resid, BOS, LAYER, MODEL
try:
    from saebench_port import get_alpha_tokens_with_ids, create_icl_prompt, train_multi_probe, LETTERS
except ImportError:  # the SAEBench adapter is not included (README.md, "SAEBench adapter")
    from saebench_constants import ADAPTER_MISSING
    raise SystemExit(ADAPTER_MISSING)

C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase4_cache")
CTX = 128
N_TRAIN_TOK = int(os.environ.get("N_TRAIN_TOK", 2_100_000))
N_EVAL_TOK = 100_000
N_CE_SEQ = 128
TEMPLATE, POS = "{word} has the first letter:", -6
torch.set_num_threads(8)
t0 = time.time()
tok, model = load()
d = model.config.hidden_size


def log(*a):
    print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ corpus activations
from datasets import load_dataset
ds = load_dataset("NeelNanda/pile-10k", split="train")
order = np.random.default_rng(0).permutation(len(ds))
train_docs, eval_docs = order[:9000], order[9000:]


def windows(doc_ids, max_seqs):
    out = []
    for i in doc_ids:
        ids = tok(ds[int(i)]["text"])["input_ids"]
        for s in range(0, len(ids) - (CTX - 1) + 1, CTX - 1):
            out.append([BOS] + ids[s:s + CTX - 1])
            if len(out) >= max_seqs:
                return torch.tensor(out)
    return torch.tensor(out)


def cache_acts(seqs, path):
    n = seqs.shape[0] * (CTX - 1)
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n, d))
    bs, j = 64, 0
    for b in range(0, len(seqs), bs):
        x = resid(model, seqs[b:b + bs])[:, 1:]          # drop BOS position (as SAEBench / SAELens do)
        x = x.reshape(-1, d).numpy().astype(np.float16)
        mm[j:j + len(x)] = x; j += len(x)
    mm.flush()
    return n


if not os.path.exists(f"{C}/train_acts.npy"):
    tr = windows(train_docs, N_TRAIN_TOK // (CTX - 1) + 1)
    log("train seqs", tr.shape)
    cache_acts(tr, f"{C}/train_acts.npy")
    ev = windows(eval_docs, N_EVAL_TOK // (CTX - 1) + 1 + N_CE_SEQ)
    ce_seqs, ev = ev[-N_CE_SEQ:], ev[:-N_CE_SEQ]
    torch.save(ce_seqs, f"{C}/ce_seqs.pt")
    cache_acts(ev, f"{C}/eval_acts.npy")
    log("cached corpus", tr.shape, ev.shape, ce_seqs.shape)
X = np.load(f"{C}/train_acts.npy", mmap_mode="r")
sub = torch.from_numpy(np.asarray(X[:200_000], dtype=np.float32))
scale = float((d / sub.pow(2).sum(1).mean()).sqrt())      # SAELens-style: E||s x||^2 = d
norms = sub.norm(dim=1)
log("scale", scale, "norm pct 50/99/99.9/max", [float(norms.quantile(q)) for q in (0.5, 0.99, 0.999)], float(norms.max()))

# ------------------------------------------------------------------ SAEBench first-letter probing data
random.seed(42)
vocab, word2id = get_alpha_tokens_with_ids(tok)
log("alpha vocab", len(vocab))


def prompt_acts(prompts):
    """Tokenise each prompt (BOS-prefixed), keep those whose position -6 is the single word token,
    batch by length, return (acts (n,d), kept index list)."""
    toks, keep = [], []
    for i, p in enumerate(prompts):
        ids = [BOS] + tok(p.base)["input_ids"]
        if len(ids) >= 6 and ids[POS] == word2id[p.word]:
            toks.append(ids); keep.append(i)
    bylen = {}
    for j, ids in enumerate(toks):
        bylen.setdefault(len(ids), []).append(j)
    acts = torch.zeros(len(toks), d)
    for L, js in bylen.items():
        for b in range(0, len(js), 128):
            jj = js[b:b + 128]
            acts[jj] = resid(model, torch.tensor([toks[j] for j in jj]))[:, POS]
    return acts, keep


# create_dataset_probe_training: shuffle vocab, 80/20 split, ICL examples drawn from the same split
shuffled = random.sample(vocab, len(vocab))
split = int(len(shuffled) * 0.8)
tr_v, te_v = shuffled[:split], shuffled[split:]
tr_p = [create_icl_prompt(w, tr_v, TEMPLATE, max_icl_examples=10, prepend_separator_to_first_example=True) for w in tr_v]
te_p = [create_icl_prompt(w, te_v, TEMPLATE, max_icl_examples=10, prepend_separator_to_first_example=True) for w in te_v]
Xtr, ktr = prompt_acts(tr_p); Xte, kte = prompt_acts(te_p)
lab = lambda p: LETTERS.index(p.answer.strip().lower())
ytr = torch.tensor([lab(tr_p[i]) for i in ktr]); yte = torch.tensor([lab(te_p[i]) for i in kte])
wtr = [tr_p[i].word for i in ktr]; wte = [te_p[i].word for i in kte]
log("probe data", Xtr.shape, Xte.shape, "dropped", len(tr_p) - len(ktr), len(te_p) - len(kte))
# GT probe: train_and_save_probes defaults (batch 64, 50 epochs, lr 1e-2 -> 1e-5 exp decay, wd 1e-4, Adam, BCE w/ pos_weight)
torch.manual_seed(42)
probe = train_multi_probe(Xtr, torch.nn.functional.one_hot(ytr, 26), num_probes=26, batch_size=64, num_epochs=50,
                          lr=1e-2, weight_decay=1e-4)
from sklearn import metrics
with torch.no_grad():
    s_te = probe(Xte)
f1 = {L: float(metrics.f1_score((yte == i).numpy(), (s_te[:, i] > 0).numpy())) for i, L in enumerate(LETTERS)}
log("GT probe F1", {k: round(v, 3) for k, v in f1.items()}, "n>0.6:", sum(v > 0.6 for v in f1.values()))

# Absorption-calculator prompts (FeatureAbsorptionCalculator: ICL examples from the FULL vocab, 10 examples,
# shuffled). Candidate words = test words with true letter L and probe score_L > 0 (SAE-independent),
# so their LM activations are cached once and shared by every SAE (identical prompts across arms).
cand = [i for i, w in enumerate(wte) if s_te[i, yte[i]] > 0]
ab_p = [create_icl_prompt(wte[i], vocab, TEMPLATE, max_icl_examples=10, prepend_separator_to_first_example=True) for i in cand]
Xab, kab = prompt_acts(ab_p)
ab_idx = [cand[j] for j in kab]
log("absorption prompts", Xab.shape, "dropped", len(ab_p) - len(kab))
torch.save(dict(Xtr=Xtr, ytr=ytr, wtr=wtr, Xte=Xte, yte=yte, wte=wte, probe_W=probe.weights.detach().clone(),
                probe_b=probe.biases.detach().clone(), probe_scores_te=s_te, f1_probe=f1, Xab=Xab, ab_idx=ab_idx,
                ab_prompts=[ab_p[j].base for j in kab]), f"{C}/probe_data.pt")
json.dump(dict(model=MODEL, layer=LAYER, d=d, ctx=CTX, scale=scale, n_train_tok=int(X.shape[0]),
               n_eval_tok=int(np.load(f"{C}/eval_acts.npy", mmap_mode="r").shape[0]), n_ce_seq=N_CE_SEQ,
               corpus="NeelNanda/pile-10k (docs split 9000 train / 1000 held-out)", vocab=len(vocab),
               probe_train=len(ytr), probe_test=len(yte), f1_probe=f1, n_letters_f1_gt_0p6=sum(v > 0.6 for v in f1.values()),
               n_absorption_prompts=int(Xab.shape[0]), seconds=time.time() - t0), open(f"{C}/meta.json", "w"), indent=1)
log("done")

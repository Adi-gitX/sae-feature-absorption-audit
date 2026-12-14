"""V4-3 data: Gemma-2-2B first-letter probing data at resid_post layers 5, 12 and 20 in ONE forward pass (unsloth/gemma-2-2b
mirror, bf16, forward stopped after layer 20). Identical SAEBench-faithful construction and seeds as
scripts/confirm_gemma_prepare.py (template '{word} has the first letter:', position -6, 10 ICL examples, seeded 80/20
vocab split, 8,000 train / 3,000 test words, per-layer GT logistic probe with the same hyper-parameters).
Absorption prompts: one fresh ICL prompt (full vocab) for EVERY test word, encoded once at all three layers; per layer,
the absorption set is the test words whose true-letter probe score at that layer is > 0 (SAEBench convention).
Also caches 64 x 127 pile-10k tokens per layer for L0 / FVE. Layer 12 doubles as a reproduction check against
confirm_cache/gemma (identical train/test prompts -> activations must match).
Output: v4_cache/gemma_L{5,12,20}/{probe_data.pt, eval_acts.pt, meta.json}."""
import sys, os, json, time, random
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "phase4"))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "phase4_cache", "hf"))
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from saebench_port import get_alpha_tokens_with_ids, create_icl_prompt, train_multi_probe, LETTERS
except ImportError:  # the SAEBench adapter is not included (README.md, "SAEBench adapter")
    from saebench_constants import ADAPTER_MISSING
    raise SystemExit(ADAPTER_MISSING)
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
MODEL = "unsloth/gemma-2-2b"
LAYERS = [5, 12, 20]
OUT = os.path.join(ROOT, "v4_cache")
TEMPLATE, POS, BOS = "{word} has the first letter:", -6, 2
N_TR, N_TE, BS = 8000, 3000, 32
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="eager").eval()
model.model.layers = model.model.layers[:max(LAYERS) + 1]
d = model.config.hidden_size


class _Stop(Exception):
    pass


@torch.no_grad()
def resid_multi(ids, am=None):
    box, hs = {}, []
    for L in LAYERS:
        def hook(_m, _i, o, L=L):
            box[L] = (o[0] if isinstance(o, (tuple, list)) else o).detach().float().clone()
            if L == max(LAYERS):
                raise _Stop
        hs.append(model.model.layers[L].register_forward_hook(hook))
    try:
        model(input_ids=ids, attention_mask=am)
    except _Stop:
        pass
    finally:
        for h in hs:
            h.remove()
    return box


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
    acts = {L: torch.zeros(len(toks), d) for L in LAYERS}
    for b in range(0, len(order), BS):
        jj = order[b:b + BS]
        Lmax = max(len(toks[j]) for j in jj)
        ids = torch.zeros(len(jj), Lmax, dtype=torch.long); am = torch.zeros(len(jj), Lmax, dtype=torch.long)
        for r, j in enumerate(jj):
            ids[r, :len(toks[j])] = torch.tensor(toks[j]); am[r, :len(toks[j])] = 1
        X = resid_multi(ids, am)
        for L in LAYERS:
            for r, j in enumerate(jj):
                acts[L][j] = X[L][r, len(toks[j]) + POS]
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
Xtr, ktr = prompt_acts(tr_p); log("train acts", Xtr[12].shape)
Xte, kte = prompt_acts(te_p); log("test acts", Xte[12].shape)
lab = lambda p: LETTERS.index(p.answer.strip().lower())
ytr = torch.tensor([lab(tr_p[i]) for i in ktr]); yte = torch.tensor([lab(te_p[i]) for i in kte])
wtr = [tr_p[i].word for i in ktr]; wte = [te_p[i].word for i in kte]
# one absorption-style prompt (ICL from full vocab) per test word; seeded independently of the probe training
ra_state = random.getstate(); random.seed(4242)
ab_all = [create_icl_prompt(w, vocab, TEMPLATE, max_icl_examples=10, prepend_separator_to_first_example=True) for w in wte]
random.setstate(ra_state)
Xab_all, kab = prompt_acts(ab_all); log("absorption-candidate acts", Xab_all[12].shape)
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
EV = {L: [] for L in LAYERS}
for b in range(0, 64, 16):
    X = resid_multi(torch.tensor(seqs[b:b + 16]))
    for L in LAYERS:
        EV[L].append(X[L][:, 1:].reshape(-1, d))
from sklearn import metrics
for L in LAYERS:
    C = os.path.join(OUT, f"gemma_L{L}"); os.makedirs(C, exist_ok=True)
    torch.manual_seed(42)
    probe = train_multi_probe(Xtr[L], torch.nn.functional.one_hot(ytr, 26), num_probes=26, batch_size=64, num_epochs=50,
                              lr=1e-2, weight_decay=1e-4)
    with torch.no_grad():
        s_te = probe(Xte[L])
    f1 = {Lt: float(metrics.f1_score((yte == i).numpy(), (s_te[:, i] > 0).numpy())) for i, Lt in enumerate(LETTERS)}
    log(f"L{L} GT probe F1 mean %.3f n>0.6: %d" % (np.mean(list(f1.values())), sum(v > 0.6 for v in f1.values())))
    sel = [q for q, i in enumerate(kab) if s_te[i, yte[i]] > 0]          # rows of Xab_all
    ab_idx = [kab[q] for q in sel]
    Xab = Xab_all[L][torch.tensor(sel)]
    torch.save(dict(Xtr=Xtr[L], ytr=ytr, wtr=wtr, Xte=Xte[L], yte=yte, wte=wte, probe_W=probe.weights.detach().clone(),
                    probe_b=probe.biases.detach().clone(), probe_scores_te=s_te, f1_probe=f1, Xab=Xab, ab_idx=ab_idx,
                    ab_prompts=[ab_all[i].base for i in ab_idx]), f"{C}/probe_data.pt")
    torch.save(torch.cat(EV[L]).half(), f"{C}/eval_acts.pt")
    json.dump(dict(model=MODEL, layer=L, d=d, n_train=len(ytr), n_test=len(yte), f1_probe=f1,
                   n_letters_f1_gt_0p6=sum(v > 0.6 for v in f1.values()), n_absorption_prompts=int(Xab.shape[0]),
                   seconds=time.time() - t0), open(f"{C}/meta.json", "w"), indent=1)
    log(f"L{L} absorption prompts", Xab.shape)
# reproduction check vs the cached L12 data used in P2
ref = torch.load(os.path.join(ROOT, "confirm_cache/gemma/probe_data.pt"))
same_tr = (ref["Xtr"].shape == Xtr[12].shape) and float((ref["Xtr"] - Xtr[12]).abs().max()) if ref["Xtr"].shape == Xtr[12].shape else None
json.dump(dict(xtr_shape_match=ref["Xtr"].shape == Xtr[12].shape, xtr_max_abs_diff=same_tr,
               xtr_rel_diff=float((ref["Xtr"] - Xtr[12]).norm() / ref["Xtr"].norm()) if ref["Xtr"].shape == Xtr[12].shape else None,
               ytr_match=bool((ref["ytr"] == ytr).all()) if ref["ytr"].shape == ytr.shape else False),
          open(os.path.join(OUT, "L12_repro_check.json"), "w"), indent=1)
log("done")

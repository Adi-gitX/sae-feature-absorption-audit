"""Screen (model, layer) for SAEBench first-letter probe quality (needs >= 20 letters with GT-probe F1 > 0.6).
Same prompt construction/probe as prepare.py; uses a random 50% of the alpha vocabulary for speed (conservative)."""
import sys, os, json, random, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from lm import load, BOS
try:
    from saebench_port import get_alpha_tokens_with_ids, create_icl_prompt, train_multi_probe, LETTERS
except ImportError:  # the SAEBench adapter is not included (README.md, "SAEBench adapter")
    from saebench_constants import ADAPTER_MISSING
    raise SystemExit(ADAPTER_MISSING)
from sklearn import metrics
name, layers, th = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(th)
tok, model = load(name)
TEMPLATE, POS = "{word} has the first letter:", -6
random.seed(42)
vocab, w2id = get_alpha_tokens_with_ids(tok)
vocab = random.sample(vocab, len(vocab) // 2)
split = int(len(vocab) * 0.8); tr_v, te_v = vocab[:split], vocab[split:]
def build(ws, ex):
    ps = [create_icl_prompt(w, ex, TEMPLATE, max_icl_examples=10, prepend_separator_to_first_example=True) for w in ws]
    toks, ys = [], []
    for p in ps:
        ids = [BOS] + tok(p.base)["input_ids"]
        if ids[POS] == w2id[p.word]:
            toks.append(ids); ys.append(LETTERS.index(p.answer.strip().lower()))
    bylen = {}
    for j, ids in enumerate(toks): bylen.setdefault(len(ids), []).append(j)
    H = {L: torch.zeros(len(toks), model.config.hidden_size) for L in layers}
    mx = max(layers)
    with torch.no_grad():
        for _, js in bylen.items():
            for b in range(0, len(js), 64):
                jj = js[b:b + 64]
                hs = model.gpt_neox(torch.tensor([toks[j] for j in jj]), output_hidden_states=True).hidden_states
                for L in layers: H[L][jj] = hs[L + 1][:, POS]
    return H, torch.tensor(ys)
t0 = time.time()
Htr, ytr = build(tr_v, tr_v); Hte, yte = build(te_v, te_v)
out = {}
for L in layers:
    torch.manual_seed(42)
    pr = train_multi_probe(Htr[L], torch.nn.functional.one_hot(ytr, 26), num_probes=26, batch_size=64, num_epochs=50, lr=1e-2, weight_decay=1e-4)
    with torch.no_grad(): s = pr(Hte[L])
    f1 = [metrics.f1_score((yte == i).numpy(), (s[:, i] > 0).numpy()) for i in range(26)]
    out[L] = dict(n_gt_0p6=int(sum(f > 0.6 for f in f1)), mean_f1=float(sum(f1) / 26))
    print(name, "layer", L, out[L], round(time.time() - t0), flush=True)

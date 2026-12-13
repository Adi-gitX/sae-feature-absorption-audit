import sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_sae import FastSAE
torch.set_num_threads(1)
d, m, B = 768, 2048, 1024
sae = FastSAE(d, m, kind="batchtopk", k=32, ortho=0.1, ortho_mode="codi")
x = torch.randn(B, d)
f = sae.encode(x, train=True)
def T(fn, n=5):
    fn(); t = time.time()
    for _ in range(n): fn()
    return round((time.time() - t) / n, 4)
a = (f > 0).float()
print("dense C", T(lambda: a.t() @ a))
def sp():
    idx = a.nonzero().t()
    a_s = torch.sparse_coo_tensor(idx[[1, 0]], torch.ones(idx.shape[1]), (m, B))
    return torch.sparse.mm(a_s, a)
print("sparse C", T(sp))
def ix():
    C = torch.zeros(m, m)
    rows = [r.nonzero().flatten() for r in a]
    return C
def via_index():
    # per-sample outer products via index_put accumulate
    nz = a.nonzero()
    b, j = nz[:, 0], nz[:, 1]
    counts = torch.bincount(b, minlength=B)
    return None
print("update_stats", T(lambda: sae.update_stats(f)))
print("pair_grad", T(lambda: sae.pair_grad()))
print("r()", T(lambda: sae.r()))
print("gram", T(lambda: sae.W_dec.detach() @ sae.W_dec.detach().t()))
print("encode", T(lambda: sae.encode(x, train=True)))

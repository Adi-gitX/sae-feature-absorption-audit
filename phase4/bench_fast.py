import sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_sae import FastSAE
torch.set_num_threads(1)
d, m, B = int(sys.argv[1]), int(sys.argv[2]), 1024
for mode in ["none", "codi", "unidi_matched", "codi_shuffled_gm", "codi_freq", "ortsae", "c2r"]:
    sae = FastSAE(d, m, kind="batchtopk", k=32, ortho=0.1 if mode != "none" else 0, ortho_mode=mode)
    opt = torch.optim.Adam(sae.parameters(), 1e-3); x = torch.randn(B, d)
    for s in range(6):
        if s == 1: t = time.time()
        loss, rec = sae.loss(x); opt.zero_grad(); loss.backward(); opt.step(); sae.normalize_decoder()
    print(d, m, mode, "s/step", round((time.time() - t) / 5, 3), flush=True)

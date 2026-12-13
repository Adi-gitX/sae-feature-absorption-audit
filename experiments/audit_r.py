"""Phase-1 audit checks that need a trained model: EMA vs. large-batch co-firing ratio, and penalty
normalisation facts. Writes results/v2_audit.json."""
import sys, json
sys.path.insert(0, ".")
import torch, numpy as np
from src.train import method_kwargs
from src.data import DataConfig, SyntheticSuperposition
from src.saes import SAE, cofire_ratio

torch.set_num_threads(4)
out = []
for seed in [0, 1, 2]:
    data = SyntheticSuperposition(DataConfig(seed=1000 + seed))
    sae = SAE(64, 128, gen=torch.Generator().manual_seed(seed), **method_kwargs("CoDI", 128, 1.0))
    opt = torch.optim.Adam(sae.parameters(), lr=3e-3); g = torch.Generator().manual_seed(10_000 + seed)
    for step in range(2500):
        sae.ortho = min(1.0, step / 200)
        x, _ = data.sample(1024, g)
        loss, _ = sae.loss(x); opt.zero_grad(); loss.backward(); opt.step(); sae.normalize_decoder()
        for gp in opt.param_groups: gp["lr"] = 3e-3 * (1.0 if step < 2000 else 0.1)
    with torch.no_grad():
        x, _ = data.sample(100_000, torch.Generator().manual_seed(5))
        f = sae.encode(x, train=True)          # training-mode (BatchTopK) masks, as the penalty sees them
        a = (f > 0).float()
        r_big = cofire_ratio(a.mean(0), a.t() @ a / a.shape[0])
        x1, _ = data.sample(1024, torch.Generator().manual_seed(6))
        a1 = (sae.encode(x1, train=True) > 0).float()
        r_b1 = cofire_ratio(a1.mean(0), a1.t() @ a1 / a1.shape[0])
    r_ema = sae.r()
    off = ~torch.eye(128, dtype=torch.bool)
    live = (a.mean(0) > 0)
    msk = off & live[:, None] & live[None, :]
    def stat(r):
        d = (r - r_big)[msk]
        return dict(mae=float(d.abs().mean()), corr=float(np.corrcoef(r[msk].numpy(), r_big[msk].numpy())[0, 1]))
    out.append(dict(seed=seed, ema_vs_100k=stat(r_ema), batch1024_vs_100k=stat(r_b1),
                    frac_pairs_r_gt_0p5=float((r_big[msk] > 0.5).float().mean()),
                    frac_pairs_r_eq_0=float((r_big[msk] == 0).float().mean())))
json.dump(out, open("results/v2_audit.json", "w"), indent=1)
print(json.dumps(out, indent=1))

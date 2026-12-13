"""Training loop, method registry, trajectory logging and mid-training interventions."""
import time
import torch
from .data import DataConfig, SyntheticSuperposition
from .saes import SAE
from .metrics import evaluate

K = 5
LAM_DEFAULT = 1.0


def method_kwargs(name, m, ortho=None, l1=None):
    q = m // 8
    lam = LAM_DEFAULT if ortho is None else ortho
    btk = dict(kind="batchtopk", k=K)
    reg = {
        "ReLU-L1": dict(kind="relu", l1=0.2 if l1 is None else l1),
        "TopK": dict(kind="topk", k=K),
        "BatchTopK": dict(btk),
        "Matryoshka": dict(btk, prefixes=[q, 2 * q, 4 * q, m]),
        "UniDI": dict(btk, ortho=lam, ortho_mode="unidi"),
        "CoDI": dict(btk, ortho=lam, ortho_mode="codi"),
        "ExDI": dict(btk, ortho=lam, ortho_mode="exdi"),
        "UniDI_matched": dict(btk, ortho=lam, ortho_mode="unidi_matched"),
        "ExDI_matched": dict(btk, ortho=lam, ortho_mode="exdi_matched"),
        "CoDI_shuffled": dict(btk, ortho=lam, ortho_mode="codi_shuffled"),
        "CoDI_shuffled_gm": dict(btk, ortho=lam, ortho_mode="codi_shuffled_gm"),
        "CoDI_freq": dict(btk, ortho=lam, ortho_mode="codi_freq"),
        "CoDI_frozen": dict(btk, ortho=lam, ortho_mode="codi_frozen"),
        "OrtSAE": dict(btk, ortho=lam, ortho_mode="ortsae"),
        "C2R": dict(btk, ortho=lam, ortho_mode="c2r"),
    }
    return reg[name]


MODE_OF = {"BatchTopK": "none", "CoDI": "codi", "ExDI": "exdi", "UniDI": "unidi",
           "CoDI_shuffled_gm": "codi_shuffled_gm", "UniDI_matched": "unidi_matched"}


def run(method, seed, m=128, steps=2500, batch=1024, lr=3e-3, ortho=None, l1=None, data_overrides=None,
        n_eval=40000, warmup_ortho=200, threads=1, log_every=0, schedule=None, tag=None, full_eval=True):
    """schedule: optional list of (step, method_name) switching the penalty mode mid-training
    (the penalty strength is re-warmed for warmup_ortho steps after each switch)."""
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    dcfg = DataConfig(seed=1000 + seed, **(data_overrides or {}))
    data = SyntheticSuperposition(dcfg)
    g_init = torch.Generator().manual_seed(seed)
    g_train = torch.Generator().manual_seed(10_000 + seed)
    g_eval = torch.Generator().manual_seed(20_000 + seed)
    kw = method_kwargs(method, m, ortho, l1)
    sae = SAE(dcfg.d, m, gen=g_init, **kw)
    sae.shuffle_gen.manual_seed(30_000 + seed)
    lam = ortho if ortho is not None else (LAM_DEFAULT if "ortho" in kw else 0.0)
    if schedule:
        sae.ortho_mode = MODE_OF[schedule[0][1]]
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    traj, gn = [], []
    x_tr, z_tr = (data.sample(8192, torch.Generator().manual_seed(40_000 + seed)) if log_every else (None, None))
    last_switch = 0
    sw = dict(schedule[1:]) if schedule else {}
    t0 = time.time()
    for step in range(steps):
        if step in sw:
            sae.ortho_mode = MODE_OF[sw[step]]; last_switch = step
        sae.ortho = lam * min(1.0, (step - last_switch) / max(1, warmup_ortho))
        if sae.ortho_mode == "codi_frozen" and step == warmup_ortho:
            sae.freeze_r()
        x, _ = data.sample(batch, g_train)
        log_grad = step % 10 == 0
        loss, rec = sae.loss(x, log_grad=log_grad)
        if log_grad and step >= warmup_ortho:
            gn.append(sae.last_pen_gradnorm)
        opt.zero_grad(); loss.backward(); opt.step()
        sae.normalize_decoder()
        for gp in opt.param_groups:
            gp["lr"] = lr * (1.0 if step < 0.8 * steps else 0.1)
        if log_every and (step % log_every == 0 or step == steps - 1):
            e = evaluate(sae, data, x_tr, z_tr, full=False)
            # EMA co-firing rate r between matched parent and child latents (what the penalty sees)
            Wn = sae.W_dec / sae.W_dec.norm(dim=1, keepdim=True)
            mt = (data.D @ Wn.t()).argmax(1)
            rr = sae.r()
            r_pc = float(torch.stack([rr[mt[p], mt[c]] for p, ch in zip(data.parents, data.children) for c in ch]).mean())
            traj.append(dict(step=step, absorption=e["absorption"], fvu=e["fvu"], parent_child_cos=e["parent_child_cos"],
                             contamination=e["child_contamination"], coact=e["coact_parent_child"], r_pc=r_pc,
                             frac_partial=e["frac_partial"], frac_full=e["frac_full"], frac_faithful=e["frac_faithful"],
                             dead=e["dead"], pen_gradnorm=sae.last_pen_gradnorm if log_grad else None))
    x, z = data.sample(n_eval, g_eval)
    res = evaluate(sae, data, x, z, full=full_eval)
    res.update(method=tag or method, base_method=method, seed=seed, m=m, steps=steps, ortho=lam,
               data=data_overrides or {}, train_seconds=time.time() - t0,
               pen_gradnorm=float(sum(gn) / len(gn)) if gn else 0.0, schedule=schedule, traj=traj)
    return res

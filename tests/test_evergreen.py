"""Focused tests for the evergreen experiments (surgery, absorbed initialisation, stress generator, theory checks)."""
import sys, os, math
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import torch
from src.data import DataConfig, SyntheticSuperposition
from src.saes import SAE
from src.train import run, method_kwargs
from experiments.evergreen_common import (train, eval_set, extra_metrics, StressConfig, StressSuperposition, make_data,
                                          project_out, inject, pair_edits, maxcos_match, adapt_encoder, abs_fixed,
                                          per_pair_absorption, paired, cluster_spearman, unit)


def test_train_replicates_src_run_exactly():
    for meth, lam in [("BatchTopK", None), ("CoDI", 1.0), ("UniDI_matched", 1.0)]:
        a = run(meth, 2, steps=30, ortho=lam, full_eval=False, n_eval=5000)
        sae, data, _ = train(meth, 2, steps=30, ortho=lam)
        x, z = eval_set(data, 2, n_eval=5000)
        b = extra_metrics(sae, data, x, z)
        assert a["absorption"] == b["absorption"] and a["fvu"] == b["fvu"]


def test_stress_default_is_identical_to_benchmark():
    d1, d2 = SyntheticSuperposition(DataConfig(seed=9)), StressSuperposition(StressConfig(seed=9))
    assert torch.equal(d1.D, d2.D)
    x1, z1 = d1.sample(500, torch.Generator().manual_seed(3)); x2, z2 = d2.sample(500, torch.Generator().manual_seed(3))
    assert torch.equal(x1, x2) and torch.equal(z1, z2)


def test_stress_knobs_hit_their_targets():
    d = StressSuperposition(StressConfig(seed=4, pair_q=0.8, p_parent_given_child=0.7, child_parent_cos=0.6, n_pairs=36, n_indep=8))
    assert d.cfg.n_features == 128
    _, z = d.sample(200_000, torch.Generator().manual_seed(0)); on = z > 0
    for p, ch in zip(d.parents, d.children):
        for c in ch:
            assert abs(float(d.D[p] @ d.D[c]) - 0.6) < 1e-5
    p, c = d.parents[0], d.children[0][0]
    assert abs((on[:, p] & on[:, c]).sum().item() / on[:, c].sum().item() - 0.7) < 0.03
    a, b = d.pairs[0]
    assert abs((on[:, a] & on[:, b]).sum().item() / on[:, a].sum().item() - 0.8) < 0.03


def test_zipf_overcomplete_generator():
    d = StressSuperposition(StressConfig(seed=1, d=128, n_families=48, n_pairs=36, n_indep=248, p_parent=0.015, p_pair_joint=0.005,
                                         p_pair_single=0.005, p_indep=0.0075, zipf=1.0))
    assert d.cfg.n_features == 512
    assert float(d.p_ind.max() / d.p_ind.min()) > 50
    _, z = d.sample(20_000, torch.Generator().manual_seed(0))
    assert 2.5 < float((z > 0).float().sum(1).mean()) < 5.5


def test_project_out_and_inject():
    g = torch.Generator().manual_seed(0)
    W = unit(torch.randn(10, 6, generator=g))
    W = W / W.norm(dim=1, keepdim=True)
    u = torch.randn(6, generator=g)
    W2 = project_out(W, [(3, u)])
    assert abs(float(W2[3] @ unit(u))) < 1e-6 and abs(float(W2[3].norm()) - 1) < 1e-6
    assert torch.equal(W2[[0, 1, 2, 4]], W[[0, 1, 2, 4]])
    W3 = inject(W, [(3, u)], 0.0)
    assert torch.allclose(W3, W, atol=1e-7)
    c0 = float(W[3] @ unit(u)); cs = [float(inject(W, [(3, u)], a)[3] @ unit(u)) for a in [0.1, 0.3, 0.7]]
    assert all(b > a for a, b in zip([c0] + cs, cs))


def test_surgery_pipeline_and_encoder_adaptation_freeze_decoder():
    sae, data, _ = train("BatchTopK", 0, steps=200)
    x, z = eval_set(data, 0, n_eval=4000)
    mt = maxcos_match(sae, data)
    edits, skipped = pair_edits(data, mt, sae.W_dec.detach(), "gt")
    assert len(edits) + skipped >= 1 and len({c for c, _ in edits} & {int(mt[p]) for p in data.parents}) >= 0
    before = abs_fixed(sae, data, x, z, mt)
    import copy
    s2 = copy.deepcopy(sae); s2.W_dec.data.copy_(project_out(sae.W_dec.detach(), edits))
    imm = abs_fixed(s2, data, x, z, mt)
    assert imm["absorption"] == before["absorption"]          # encoder untouched -> firing absorption unchanged
    Wd = s2.W_dec.detach().clone()
    adapt_encoder(s2, data, 0, steps=20)
    assert torch.equal(s2.W_dec.detach(), Wd)
    pp = per_pair_absorption(sae, data, x, z)
    assert pp.shape == (36,)


def test_absorbed_initialisations():
    import experiments.evergreen_self_blinding as B
    B.INIT["partial"]["beta"], B.INIT["full"]["beta"] = 0.5, 2.0
    data = make_data(0)
    x, z = data.sample(20_000, torch.Generator().manual_seed(1))
    res = {}
    for kind in ["partial", "full"]:
        sae = SAE(64, 128, gen=torch.Generator().manual_seed(0), **method_kwargs("BatchTopK", 128))
        B.absorbed_init(kind, 0)(sae, data)
        res[kind] = B.state(sae, data, x, z)
    assert res["full"]["absorption"] > 0.7 and res["full"]["r_pc_exact"] < 0.1
    assert 0.2 < res["partial"]["absorption"] < res["full"]["absorption"] and res["partial"]["r_pc_exact"] > 2 * res["full"]["r_pc_exact"]


def test_self_blinding_gradient_and_stability():
    import evergreen_theory_check as T
    a = T.check_autograd()
    assert a["grad_exactly_zero_at_r0"] and a["max_abs_err"] < 1e-12
    assert abs(T.t_star(1.0, 3.0, 0.0) - math.pi / 4) < 1e-12        # CoDI at full absorption: t* = 45 deg for any lambda
    assert T.t_star(1.0, 3.0, 1.0) < math.pi / 4                      # ungated penalty pulls contamination down
    assert T.check_lrec(50_000)["max_abs_err"] < 5e-3


def test_stats_helpers():
    p = paired([1, 2, 3, 4], [2, 3, 4, 5])
    assert p["diff"] == -1 and p["ci_excludes_zero"] and p["frac_a_lower"] == 1
    xs = [np.arange(10.0) for _ in range(4)]
    cs = cluster_spearman(xs, xs, n_boot=50)
    assert abs(cs["rho"] - 1) < 1e-12

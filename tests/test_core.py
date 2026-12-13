import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import math
import numpy as np
import torch
import pytest
from src.data import DataConfig, SyntheticSuperposition
from src.saes import (SAE, cofire_ratio, weighted_incoherence, ortsae_penalty, c2r_penalty, unit_rows)
from src.metrics import evaluate, matchings
from src.train import run


@pytest.fixture(scope="module")
def data():
    return SyntheticSuperposition(DataConfig(seed=7))


def _sae_with_stats(m=32, d=16, mode="codi", seed=0, dead=(0,)):
    sae = SAE(d, m, ortho=1.0, ortho_mode=mode, gen=torch.Generator().manual_seed(seed))
    g = torch.Generator().manual_seed(seed + 1)
    for _ in range(5):
        f = torch.relu(torch.randn(256, m, generator=g) - 0.5)
        f[:, list(dead)] = 0
        sae.update_stats(f)
    return sae


# ---------------- data ----------------
def test_feature_counts_and_unit_dirs(data):
    assert data.D.shape == (128, 64)
    assert torch.allclose(data.D.norm(dim=1), torch.ones(128), atol=1e-5)


def test_pair_cosine_exact(data):
    for a, b in data.pairs:
        assert abs((data.D[a] @ data.D[b]).item() - data.cfg.pair_rho) < 1e-5


def test_child_implies_parent(data):
    _, z = data.sample(20000, torch.Generator().manual_seed(0))
    for p, ch in zip(data.parents, data.children):
        child_on = (z[:, ch] > 0).any(1)
        assert bool(((z[:, p] > 0) | ~child_on).all())
        assert int((z[:, ch] > 0).sum(1).max()) <= 1


def test_x_equals_z_times_D(data):
    x, z = data.sample(500, torch.Generator().manual_seed(1))
    assert torch.allclose(x, z @ data.D, atol=1e-5)


# ---------------- Eq. 2: co-firing ratio ----------------
def test_r_range_symmetry_and_zero_guard():
    sae = _sae_with_stats(dead=(0, 3))
    r = sae.r()
    assert torch.isfinite(r).all()
    assert torch.allclose(r, r.t(), atol=1e-6)
    assert ((r >= 0) & (r <= 1)).all()
    assert (r[0] == 0).all() and (r[:, 3] == 0).all()     # never-firing latents get weight 0, no NaN
    # EMA preserves C_ij <= min(p_i, p_j) so no clipping is needed beyond float error
    pmin = torch.minimum(sae.p_fire[:, None], sae.p_fire[None, :])
    assert (sae.co_fire <= pmin + 1e-6).all()


def test_r_diagonal_is_one_for_live_latents():
    sae = _sae_with_stats(dead=(0,))
    d = sae.r().diagonal()
    assert torch.allclose(d[1:], torch.ones_like(d[1:]), atol=1e-6)


def test_r_scale_invariant():
    m = 24
    a = SAE(8, m, gen=torch.Generator().manual_seed(0)); b = SAE(8, m, gen=torch.Generator().manual_seed(0))
    f = torch.relu(torch.randn(500, m, generator=torch.Generator().manual_seed(2)))
    a.update_stats(f); b.update_stats(37.0 * f)
    assert torch.allclose(a.r(), b.r())


def test_r_matches_definition_single_batch():
    m = 10
    f = (torch.rand(1000, m, generator=torch.Generator().manual_seed(4)) < 0.3).float()
    sae = SAE(4, m, gen=torch.Generator().manual_seed(0)); sae.update_stats(f)
    i, j = 2, 7
    expect = (f[:, i] * f[:, j]).mean() / min(f[:, i].mean(), f[:, j].mean())
    assert abs(sae.r()[i, j].item() - expect.item()) < 1e-6


def test_cofire_ratio_all_zero():
    r = cofire_ratio(torch.zeros(5), torch.zeros(5, 5))
    assert torch.equal(r, torch.zeros(5, 5))


# ---------------- exact decomposition UniDI = CoDI + ExDI ----------------
def test_exact_decomposition_value_and_gradient():
    torch.set_default_dtype(torch.float64)
    try:
        sae = _sae_with_stats(m=48, d=20)
        sae = sae.double()
        vals, grads = {}, {}
        for mode in ["unidi", "codi", "exdi"]:
            sae.W_dec.grad = None
            v = sae.incoherence(mode)
            v.backward()
            vals[mode] = v.item(); grads[mode] = sae.W_dec.grad.clone()
        assert abs(vals["unidi"] - vals["codi"] - vals["exdi"]) < 1e-12
        assert torch.allclose(grads["unidi"], grads["codi"] + grads["exdi"], atol=1e-12)
    finally:
        torch.set_default_dtype(torch.float32)


def test_weights_stop_gradient_and_range():
    sae = _sae_with_stats()
    for mode in ["unidi", "codi", "exdi", "codi_shuffled", "codi_freq", "codi_frozen"]:
        w = sae.pair_weights(mode)
        assert not w.requires_grad
        assert torch.allclose(w, w.t(), atol=1e-6)
        assert (w.diagonal() == 0).all() and ((w >= 0) & (w <= 1 + 1e-6)).all()


def test_shuffled_preserves_weight_multiset():
    sae = _sae_with_stats(m=40)
    w0 = sae.pair_weights("codi"); w1 = sae.pair_weights("codi_shuffled")
    iu = torch.triu_indices(40, 40, 1)
    a = w0[iu[0], iu[1]].sort().values; b = w1[iu[0], iu[1]].sort().values
    assert torch.allclose(a, b)
    assert not torch.allclose(w0, w1)                    # identities actually permuted


def test_freq_weights_formula():
    sae = _sae_with_stats(m=12)
    p = sae.p_fire; w = sae.pair_weights("codi_freq")
    i, j = 4, 9
    assert abs(w[i, j].item() - min(1.0, (p[i] * p[j] / min(p[i], p[j])).item())) < 1e-6


def test_gradient_norm_matching():
    for mode in ["unidi_matched", "exdi_matched", "codi_shuffled_gm", "codi_freq"]:
        sae = _sae_with_stats(m=32, mode=mode)
        f = torch.zeros(4, 32)
        pen = sae.penalty(f)
        g = torch.autograd.grad(pen, sae.W_dec)[0].norm()
        ref = torch.autograd.grad(sae.incoherence("codi"), sae.W_dec)[0].norm()
        assert abs(g.item() - ref.item()) / ref.item() < 1e-4, mode


def test_frozen_r_does_not_track():
    sae = _sae_with_stats(mode="codi_frozen")
    sae.freeze_r(); w0 = sae.pair_weights().clone()
    sae.update_stats(torch.relu(torch.randn(256, 32)))
    assert torch.equal(sae.pair_weights(), w0)
    assert not torch.allclose(sae.pair_weights("codi"), w0)


def test_penalty_scale_invariant_to_decoder_norm():
    W = torch.randn(16, 8); w = torch.rand(16, 16); w = (w + w.t()) / 2
    assert abs(weighted_incoherence(W, w).item() - weighted_incoherence(5 * W, w).item()) < 1e-5


# ---------------- baselines: exact OrtSAE and C2R ----------------
def test_ortsae_matches_eq4_bruteforce():
    W = torch.randn(20, 6, generator=torch.Generator().manual_seed(0))
    Wn = unit_rows(W)
    expect = np.mean([max((Wn[i] @ Wn[j]).item() for j in range(20) if j != i) ** 2 for i in range(20)])
    assert abs(ortsae_penalty(W).item() - expect) < 1e-6


def test_ortsae_chunked_is_mean_over_chunks():
    W = torch.randn(32, 6, generator=torch.Generator().manual_seed(1))
    g = torch.Generator().manual_seed(5)
    v = ortsae_penalty(W, chunk_size=8, gen=g)
    perm = torch.randperm(32, generator=torch.Generator().manual_seed(5))
    Wn = unit_rows(W); vals = []
    for idx in perm.chunk(4):
        G = Wn[idx] @ Wn[idx].t(); G.fill_diagonal_(-2)
        vals.append(G.max(1).values.pow(2).mean().item())
    assert abs(v.item() - np.mean(vals)) < 1e-6


def test_ortsae_uses_signed_max_cos():
    W = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    # latent 0's max cos over {1,2} is 0 (not |-1|), so penalty = (0^2 + 0^2 + 0^2)/3
    assert abs(ortsae_penalty(W).item()) < 1e-7


def test_c2r_matches_eq16_bruteforce_and_gradients():
    g = torch.Generator().manual_seed(3)
    W = torch.randn(10, 5, generator=g, requires_grad=True)
    Z = torch.relu(torch.randn(64, 10, generator=g)).requires_grad_(True)
    v = c2r_penalty(W, Z)
    Wn = unit_rows(W.detach()); tot = 0.0
    for i in range(10):
        cs = [(Wn[i] @ Wn[j]).item() if j != i else -9 for j in range(10)]
        j = int(np.argmax(cs))
        tot += max(cs[j], 0) ** 2 * (Z[:, i].norm() + Z[:, j].norm()).item()
    assert abs(v.item() - tot / 10) < 1e-5
    gW, gZ = torch.autograd.grad(v, [W, Z])
    assert gW.abs().sum() > 0 and gZ.abs().sum() > 0      # both orthogonality and consistency gradients


# ---------------- SAE mechanics ----------------
def test_batchtopk_total_budget():
    sae = SAE(64, 128, kind="batchtopk", k=5, gen=torch.Generator().manual_seed(0))
    f = sae.encode(torch.randn(40, 64), train=True)
    assert int((f > 0).sum()) <= 5 * 40 and sae.threshold.item() > 0


def test_decoder_normalisation():
    sae = SAE(64, 128, gen=torch.Generator().manual_seed(0))
    sae.W_dec.data *= 3.0; sae.normalize_decoder()
    assert torch.allclose(sae.W_dec.norm(dim=1), torch.ones(128), atol=1e-5)


# ---------------- matching audit ----------------
def test_hungarian_is_one_to_one(data):
    sae = SAE(64, 128, gen=torch.Generator().manual_seed(0))
    x, z = data.sample(2000, torch.Generator().manual_seed(0))
    _, f = sae(x)
    M, _, _ = matchings(sae, data, f, z)
    assert len(set(M["hungarian"].tolist())) == 128


def test_oracle_decoder_matches_identity(data):
    sae = SAE(64, 128, gen=torch.Generator().manual_seed(0))
    sae.W_dec.data = data.D.clone()
    x, z = data.sample(4000, torch.Generator().manual_seed(0))
    M, _, _ = matchings(sae, data, z, z)                 # activations = ground truth
    assert (M["maxcos"] == np.arange(128)).all() and (M["hungarian"] == np.arange(128)).all()
    assert (M["actcorr"] == np.arange(128)).all()


# ---------------- end-to-end ----------------
def test_short_run_and_schedule():
    r = run("BatchTopK", 0, steps=60, n_eval=2000, log_every=30, schedule=[(0, "BatchTopK"), (30, "CoDI")])
    assert 0 <= r["absorption"] <= 1 and r["pen_gradnorm"] >= 0 and len(r["traj"]) == 3
    for k in ["abs_maxcos", "abs_hungarian", "abs_actcorr"]:
        assert 0 <= r[k] <= 1

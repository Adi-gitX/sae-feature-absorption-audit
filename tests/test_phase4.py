"""Phase-4 (real LM) equivalence and metric tests."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase4"))
import pytest
import torch
from src.saes import SAE
from fast_sae import FastSAE

MODES = ["codi", "unidi_matched", "exdi_matched", "codi_shuffled_gm", "codi_freq", "unidi", "exdi", "codi_shuffled"]


def _pair(mode, seed=0, d=16, m=48, k=4):
    g1, g2 = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed)
    a = SAE(d, m, kind="batchtopk", k=k, ortho=0.7, ortho_mode=mode, gen=g1)
    b = FastSAE(d, m, kind="batchtopk", k=k, ortho=0.7, ortho_mode=mode, gen=g2)
    return a, b


@pytest.mark.parametrize("mode", MODES)
def test_fast_sae_gradient_equivalence(mode):
    torch.manual_seed(0)
    a, b = _pair(mode)
    xs = [torch.randn(64, 16) for _ in range(4)]
    for x in xs[:3]:                       # build up identical EMA statistics
        a.update_stats(a.encode(x, train=True)); b.update_stats(b.encode(x, train=True))
    assert torch.allclose(a.co_fire, b.co_fire, atol=1e-6) and torch.allclose(a.p_fire, b.p_fire)
    la, ra = a.loss(xs[3], log_grad=True); la.backward()
    lb, rb = b.loss(xs[3], log_grad=True); lb.backward()
    assert torch.allclose(ra, rb, atol=1e-6)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.allclose(pa.grad, pb.grad, atol=1e-5, rtol=1e-4), mode
    assert abs(a.last_pen_gradnorm - b.last_pen_gradnorm) < 1e-4 * max(1.0, a.last_pen_gradnorm)
    assert torch.equal(a.shuffle_gen.get_state(), b.shuffle_gen.get_state())


@pytest.mark.parametrize("mode", ["none", "ortsae", "c2r"])
def test_fast_sae_nonpair_modes_identical(mode):
    a, b = _pair(mode)
    x = torch.randn(64, 16)
    la, _ = a.loss(x); lb, _ = b.loss(x)
    assert torch.allclose(la, lb)


def test_absorption_fraction_rules():
    word_absorption = pytest.importorskip("absorption", reason="SAEBench adapter not included (README.md, 'SAEBench adapter')").word_absorption
    cos = torch.tensor([0.9, 0.5, 0.05, 0.3])
    main = [0]
    # main latent fires and explains the probe projection -> no absorption
    af, full = word_absorption(torch.tensor([2.0, 0.0, 0.0, 0.0]), cos, 1.5, main)
    assert af == 0.0 and not full
    # main latent silent, latent 1 carries the probe direction -> full absorption, fraction 1
    af, full = word_absorption(torch.tensor([0.0, 2.0, 0.0, 0.0]), cos, 1.2, main)
    assert af == 1.0 and full
    # partial: main explains 0.45, absorber 0.6 of total 1.0 -> 0.55/(0.55+0.45)
    af, full = word_absorption(torch.tensor([0.5, 1.2, 0.0, 0.0]), cos, 1.0, main)
    assert abs(af - 0.55) < 1e-6 and not full
    # absorber below the 0.1 cosine threshold is ignored (fraction) -> 0
    af, _ = word_absorption(torch.tensor([0.0, 0.0, 10.0, 0.0]), cos, 1.0, main)
    assert af == 0.0

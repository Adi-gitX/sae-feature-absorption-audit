"""CPU-efficient, numerically equivalent version of src.saes.SAE for the Phase-4 (real-LM) study.

Two changes, both exact (verified in tests/test_phase4.py against src.saes.SAE):
 1. co-firing statistics C = a^T a / B are computed with a sparse matmul (a has only k*B non-zeros), and only
    for the pairwise modes that read them;
 2. for the pairwise penalties Omega_w(W) = (1/m) sum_{i!=j} w_ij cos(w_i,w_j)^2 the decoder gradient is computed
    in closed form, dOmega/dW_n = (2/m)(M + M^T) W_n with M = w*off*G, projected through the row normalisation.
    One Gram matrix is shared by the penalty and (for gradient-norm-matched controls) the CoDI reference, and the
    gradient is injected through the surrogate <W_dec, g.detach()>, which has exactly the same gradient as
    lambda * scale * Omega_w. Shuffle RNG consumption is identical to src.saes.SAE.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from src.saes import SAE, PAIR_MODES, GN_MATCHED, DELTA


class FastSAE(SAE):
    @torch.no_grad()
    def update_stats(self, f):
        a = (f > 0).float()
        B = a.shape[0]
        p = a.mean(0)
        if self.ortho_mode in PAIR_MODES:
            idx = a.nonzero().t()
            a_s = torch.sparse_coo_tensor(idx[[1, 0]], torch.ones(idx.shape[1]), (a.shape[1], B))
            C = torch.sparse.mm(a_s, a) / B
        else:
            C = None
        if self.n_updates == 0:
            self.p_fire.copy_(p)
            if C is not None:
                self.co_fire.copy_(C)
        else:
            self.p_fire.mul_(self.ema).add_((1 - self.ema) * p)
            if C is not None:
                self.co_fire.mul_(self.ema).add_((1 - self.ema) * C)
        self.n_updates += 1
        self.since_fired.add_(1).mul_((a.sum(0) == 0).float())

    @torch.no_grad()
    def pair_grad(self):
        """Gradient wrt W_dec of the (unscaled, gradient-norm-matched where applicable) pairwise penalty.
        All pair-weight matrices used here are exactly symmetric with zero diagonal, so (M + M^T) = 2M."""
        W = self.W_dec.detach()
        m = W.shape[0]
        n = W.norm(dim=1, keepdim=True)
        Wn = W / n.clamp_min(DELTA)
        G = Wn @ Wn.t()

        def grad_W(w):
            gn = (4.0 / m) * ((w * G) @ Wn)
            gW = (gn - Wn * (gn * Wn).sum(1, keepdim=True)) / n.clamp_min(DELTA)
            return torch.where(n > DELTA, gW, gn / DELTA)

        mode = self.ortho_mode
        g = grad_W(self.pair_weights(mode))
        if mode in GN_MATCHED:
            g_ref = grad_W(self.pair_weights("codi"))
            g = g * (g_ref.norm() / g.norm().clamp_min(1e-12))
        return g

    def pair_weights(self, mode=None):
        mode = mode or self.ortho_mode
        if not hasattr(self, "_off") or self._off.shape[0] != self.m:
            self._off = 1 - torch.eye(self.m, device=self.W_dec.device)
        off = self._off
        if mode in {"unidi", "unidi_matched"}:
            return off
        if mode == "codi":
            return self.r() * off
        if mode in {"exdi", "exdi_matched"}:
            return (1 - self.r()) * off
        return super().pair_weights(mode)

    def loss(self, x, log_grad=False):
        if self.ortho_mode not in PAIR_MODES or self.ortho <= 0:
            return super().loss(x, log_grad=log_grad)
        f = self.encode(x, train=True)
        self.update_stats(f)
        rec = (self.decode(f) - x).pow(2).sum(-1).mean()
        total = rec
        if self.aux_coef > 0:
            total = total + self.aux_coef * self.aux_loss(x, f)
        g = self.ortho * self.pair_grad()
        if log_grad:
            self.last_pen_gradnorm = float(g.norm())
        total = total + (self.W_dec * g).sum()
        return total, rec

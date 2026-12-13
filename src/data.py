"""Synthetic superposition benchmark with ground-truth hierarchical and correlated features.

Feature groups (N = 128 by default, embedded in d = 64 dims):
  * hierarchical families: one parent + n_children children. A child can only be
    active when its parent is active (child => parent), the setting in which
    feature absorption occurs (Chanin et al., 2024).
  * correlated co-occurring pairs: two features whose true directions have cosine
    rho and which usually fire together (not hierarchical).
  * independent features.
"""
from dataclasses import dataclass, field
import torch


@dataclass
class DataConfig:
    d: int = 64
    n_families: int = 12
    n_children: int = 3
    p_parent: float = 0.06
    p_child_given_parent: float = 0.8
    n_pairs: int = 10
    pair_rho: float = 0.6
    p_pair_joint: float = 0.02
    p_pair_single: float = 0.02
    n_indep: int = 60
    p_indep: float = 0.03
    mag_lo: float = 0.5
    mag_hi: float = 1.5
    seed: int = 0

    @property
    def n_features(self) -> int:
        return self.n_families * (1 + self.n_children) + 2 * self.n_pairs + self.n_indep


class SyntheticSuperposition:
    def __init__(self, cfg: DataConfig):
        self.cfg = cfg
        g = torch.Generator().manual_seed(cfg.seed)
        N, d = cfg.n_features, cfg.d
        D = torch.randn(N, d, generator=g)
        D = D / D.norm(dim=1, keepdim=True)
        # indices
        self.parents, self.children = [], []  # children[i] = list of child idx of parent i
        idx = 0
        for _ in range(cfg.n_families):
            p = idx; idx += 1
            ch = list(range(idx, idx + cfg.n_children)); idx += cfg.n_children
            self.parents.append(p); self.children.append(ch)
        self.pairs = []
        for _ in range(cfg.n_pairs):
            a, b = idx, idx + 1; idx += 2
            # make cos(D[a], D[b]) = rho exactly
            u = D[a]
            v = D[b] - (D[b] @ u) * u
            v = v / v.norm()
            D[b] = cfg.pair_rho * u + (1 - cfg.pair_rho ** 2) ** 0.5 * v
            self.pairs.append((a, b))
        self.indep = list(range(idx, idx + cfg.n_indep)); idx += cfg.n_indep
        assert idx == N
        self.D = D  # (N, d) unit rows

    def sample(self, n: int, generator: torch.Generator):
        """Return (x, z): x (n,d) activations, z (n,N) ground-truth feature magnitudes."""
        c = self.cfg
        N = c.n_features
        z = torch.zeros(n, N)
        mag = c.mag_lo + (c.mag_hi - c.mag_lo) * torch.rand(n, N, generator=generator)
        # families
        for p, ch in zip(self.parents, self.children):
            pa = torch.rand(n, generator=generator) < c.p_parent
            has_child = pa & (torch.rand(n, generator=generator) < c.p_child_given_parent)
            which = torch.randint(0, len(ch), (n,), generator=generator)
            z[pa, p] = 1.0
            for k, ci in enumerate(ch):
                z[has_child & (which == k), ci] = 1.0
        for a, b in self.pairs:
            u = torch.rand(n, generator=generator)
            joint = u < c.p_pair_joint
            only_a = (u >= c.p_pair_joint) & (u < c.p_pair_joint + c.p_pair_single)
            only_b = (u >= c.p_pair_joint + c.p_pair_single) & (u < c.p_pair_joint + 2 * c.p_pair_single)
            z[joint | only_a, a] = 1.0
            z[joint | only_b, b] = 1.0
        ind = torch.tensor(self.indep)
        z[:, ind] = (torch.rand(n, len(ind), generator=generator) < c.p_indep).float()
        z = z * mag
        x = z @ self.D
        return x, z

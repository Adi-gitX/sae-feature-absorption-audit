"""Experiment B2 (focus: stationary-point / stability of the fully absorbed fixed point under decoder regularisers;
the standard-SAE absorption threshold itself is prior work and is not re-derived here): single-family gradient balance for CoDI / UniDI, the self-blinding fixed point, and checks against data.

Derivation (one parent p, one child c, orthonormal ground truth d_p, d_c; magnitudes m ~ U[0.5,1.5], mu1 = E m = 1,
mu2 = E m^2 = 13/12). Child decoder w_c = cos(t) d_c + sin(t) d_p (t = contamination angle), parent decoder w_p = d_p.
Let pi_c = P(child), A = fraction of child events on which the parent latent is silent (per-pair absorption).
  Reconstruction: when the parent latent is silent, the child latent alone (optimal activation x.w_c) leaves residual
      E||x||^2 - E(x.w_c)^2 = 2 mu2 - (mu2 + mu1^2 sin 2t) = mu2 - mu1^2 sin 2t;
  when the parent fires the plane is spanned and the residual does not depend on t. Hence
      L_rec(t) = pi_c A (mu2 - mu1^2 sin 2t),       dL_rec/dt = -2 pi_c A mu1^2 cos 2t   (pull toward t = 45 deg).
  Penalty: Omega_w = (1/m) sum_{i!=j} w_ij cos^2(w_i,w_j) contains the pair twice: (2 lam / m) w_pc sin^2 t,
      d/dt = (2 lam / m) w_pc sin 2t.   CoDI: w_pc = r_pc;  UniDI: w_pc = 1.
  Closure: the child latent fires on child events and the parent latent on a fraction (1-A) of them, and the child is
      the rarer latent, so r_pc = C_pc / min(pi_p, pi_c) = 1 - A.
  Stationary point:  tan 2t* = pi_c mu1^2 m A / (lam w_pc)
      CoDI : tan 2t* = pi_c mu1^2 m A / (lam (1 - A))  ->  at A = 1 (full absorption) r_pc = 0, the CoDI force is
             exactly zero for every lam, and t* = 45 deg (maximal contamination) is a fixed point: SELF-BLINDING.
      UniDI: tan 2t* = pi_c mu1^2 m A / lam            ->  finite for every lam > 0 (no blind spot).
  Critical strength (contamination angle halved, t* = 22.5 deg, tan 2t* = 1):
      lam*_CoDI = pi_c mu1^2 m A0 / (1 - A0),   lam*_UniDI = pi_c mu1^2 m A0.
Checks: (1) autograd through src.saes.weighted_incoherence reproduces d/dt and is exactly 0 at r = 0;
(2) Monte-Carlo check of L_rec; (3) gradient descent on t with the real penalty code converges to t*;
(4) closure r_pc = 1 - A on trained SAEs; (5) per-pair stationarity on trained SAEs (CoDI/UniDI at several lam);
(6) predicted lam* vs the empirical transition in results/v2_sweep.json. Writes results/evergreen_theory.json."""
import sys, os, json, math, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import numpy as np
import torch
import multiprocessing as mp
from scipy import stats
from src.saes import weighted_incoherence
from src.data import DataConfig
from experiments.evergreen_common import train, eval_set, maxcos_match, per_pair_absorption, summ

cfg = DataConfig()
PI_C = cfg.p_parent * cfg.p_child_given_parent / cfg.n_children
MU1, MU2 = 1.0, (cfg.mag_hi ** 3 - cfg.mag_lo ** 3) / (3 * (cfg.mag_hi - cfg.mag_lo))
M = 128


def t_star(A, lam, w, pi_c=PI_C, m=M):
    if lam == 0 or w == 0:
        return math.pi / 4 if A > 0 else 0.0
    return 0.5 * math.atan2(pi_c * MU1 ** 2 * m * A, lam * w)


def check_autograd():
    out = []
    for r in [0.0, 0.25, 0.5, 1.0]:
        for t in [0.1, 0.4, 0.785]:
            th = torch.tensor(t, dtype=torch.float64, requires_grad=True)
            W = torch.stack([torch.tensor([0.0, 1.0], dtype=torch.float64), torch.stack([torch.cos(th), torch.sin(th)])])  # rows: parent=d_p=(0,1)? use d_c=(1,0)
            w = torch.tensor([[0.0, r], [r, 0.0]], dtype=torch.float64)
            om = weighted_incoherence(W, w) * W.shape[0] / M      # rescale 1/m_toy -> 1/M
            g, = torch.autograd.grad(om, th)
            out.append(dict(r=r, t=t, autograd=float(g), analytic=float(2 / M * r * math.sin(2 * t))))
    err = max(abs(o["autograd"] - o["analytic"]) for o in out)
    return dict(points=out, max_abs_err=err, grad_exactly_zero_at_r0=all(o["autograd"] == 0.0 for o in out if o["r"] == 0.0))


def check_lrec(n=400_000):
    g = np.random.default_rng(0)
    mp_, mc = g.uniform(0.5, 1.5, n), g.uniform(0.5, 1.5, n)
    res = []
    for t in [0.0, 0.3, math.pi / 8, math.pi / 4, 1.0]:
        proj = mc * math.cos(t) + mp_ * math.sin(t)
        mc_resid = float(np.mean(mp_ ** 2 + mc ** 2 - proj ** 2))
        res.append(dict(t=t, monte_carlo=mc_resid, formula=MU2 - MU1 ** 2 * math.sin(2 * t)))
    return dict(points=res, max_abs_err=max(abs(r["monte_carlo"] - r["formula"]) for r in res), mu2=MU2)


def check_gd():
    """Minimise L_rec(t) + lam * Omega(t) (Omega through the real penalty code) by gradient descent."""
    out = []
    for A in [0.1, 0.2, 0.5, 0.9, 0.99, 1.0]:
        for lam in [0.1, 0.3, 1.0, 3.0]:
            for mode in ["codi", "unidi"]:
                w = (1 - A) if mode == "codi" else 1.0
                th = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
                opt = torch.optim.SGD([th], lr=2.0)
                for _ in range(6000):
                    W = torch.stack([torch.tensor([0.0, 1.0], dtype=torch.float64), torch.stack([torch.cos(th), torch.sin(th)])])
                    ww = torch.tensor([[0.0, w], [w, 0.0]], dtype=torch.float64)
                    J = PI_C * A * (MU2 - MU1 ** 2 * torch.sin(2 * th)) + lam * weighted_incoherence(W, ww) * 2 / M
                    opt.zero_grad(); J.backward(); opt.step()
                out.append(dict(A=A, lam=lam, mode=mode, t_gd_deg=math.degrees(float(th)), t_formula_deg=math.degrees(t_star(A, lam, w))))
    return dict(points=out, max_abs_err_deg=max(abs(o["t_gd_deg"] - o["t_formula_deg"]) for o in out))


@torch.no_grad()
def pair_state(sae, data, x, z):
    mt = maxcos_match(sae, data)
    Wn = sae.W_dec / sae.W_dec.norm(dim=1, keepdim=True)
    A = per_pair_absorption(sae, data, x, z, mt)
    r = sae.r()
    rows, k = [], 0
    for p, ch in zip(data.parents, data.children):
        for c in ch:
            lp, lc = int(mt[p]), int(mt[c])
            sp, sc = float(Wn[lc] @ data.D[p]), float(Wn[lc] @ data.D[c])
            rows.append(dict(A=float(A[k]), r=float(r[lp, lc]), collision=lp == lc, t_obs=math.atan2(abs(sp), abs(sc)),
                             contamination=abs(sp)))
            k += 1
    return rows


def job(j):
    torch.set_num_threads(1)
    sae, data, info = train(j["method"], j["seed"], ortho=j["lam"] if j["lam"] > 0 else None)
    x, z = eval_set(data, j["seed"])
    return dict(**j, pairs=pair_state(sae, data, x, z))


# ===================================================================================== stability of the absorbed fixed point
STABILITY_DOC = """Local stability of the FULLY ABSORBED fixed point (A = 1) under decoder regularisers (objective vs dynamics).
State (t, A): t = child-decoder contamination angle, A = fraction of child events with the parent latent silent.
Effective dynamics with the stop-gradient pair weight w(A) used by every pairwise penalty:
    dt/ds = -dJ/dt = 2 pi_c A mu1^2 cos 2t - (2 lam / m) w(A) sin 2t
    dA/ds = -pi_c [ (mu2 - mu1^2 sin 2t) - kappa ]      (A in [0,1])
where mu2 - mu1^2 sin 2t is the extra reconstruction error per child event when the parent is silent (gain of firing it)
and kappa > 0 is the shadow price of one extra active latent under the TopK/BatchTopK budget (penalties are detached
from firing, so they enter dA/ds only through t). The unregularised SAE has the absorbed point stable iff kappa > mu2-mu1^2.
At A = 1:  t*(1) solves tan 2t* = pi_c mu1^2 m / (lam w(1)).
  * gated weights with w(1) = 0 (CoDI: w = r_pc = 1 - A): t*(1) = 45 deg for EVERY lam, dA/ds identical to the unregularised
    SAE -> the absorbed point is locally stable for all lam whenever it is stable without the penalty. CoDI only shrinks
    its basin: from (t*(A0), A0) the parent re-fires iff A0 < A_crit(lam) = 1 / (1 + lam tan(2 t_c) / (pi_c mu1^2 m)).
    Moreover, the penalty VALUE is 0 at A = 1 and >= 0 elsewhere, so in objective terms CoDI can only make full absorption
    relatively more attractive.
  * ungated weights with w(1) > 0 (UniDI w = 1; OrtSAE: nearest-neighbour cos^2, w = 1 for the parent-child pair when
    they are mutual nearest neighbours; C2R: weight (||Z_i|| + ||Z_j*||) > 0 whenever both latents fire somewhere):
    t*(1) < 45 deg and decreasing in lam; the absorbed point loses stability once mu2 - mu1^2 sin 2t*(1) > kappa, i.e.
    lam > lam_esc(kappa) = pi_c mu1^2 m / (w(1) tan 2t_c),  sin 2t_c = (mu2 - kappa) / mu1^2.
  * eigenvalue along t at the fixed point: -(4 pi_c A mu1^2 sin 2t* + (4 lam w / m) cos 2t*) < 0 (always stable in t)."""


def stability_analysis():
    out = dict(doc=STABILITY_DOC, table=[])
    for kappa in [0.1, 0.15, 0.25, 0.5]:
        s = (MU2 - kappa) / MU1 ** 2
        if not (0 < s < 1):
            continue
        tc = 0.5 * math.asin(s)
        row = dict(kappa=kappa, t_c_deg=math.degrees(tc), unregularised_absorbed_stable=bool(kappa > MU2 - MU1 ** 2),
                   lam_esc_ungated_w1=PI_C * MU1 ** 2 * M / math.tan(2 * tc), lam_esc_codi="inf (never)")
        row["codi_A_crit"] = {str(l): 1 / (1 + l * math.tan(2 * tc) / (PI_C * MU1 ** 2 * M)) for l in [0.1, 0.3, 1.0, 3.0, 10.0, 100.0]}
        # integrate the 2-D flow from a nearly fully absorbed state
        sims = []
        for mode in ["codi", "ungated"]:
            for lam in [0.1, 0.3, 1.0, 3.0, 10.0]:
                for A0 in [0.999, 0.95, 0.8]:
                    t, A = math.pi / 4, A0
                    for _ in range(200_000):
                        w = (1 - A) if mode == "codi" else 1.0
                        dt = 2 * PI_C * A * MU1 ** 2 * math.cos(2 * t) - 2 * lam / M * w * math.sin(2 * t)
                        dA = -PI_C * ((MU2 - MU1 ** 2 * math.sin(2 * t)) - kappa)
                        t = min(max(t + 5.0 * dt, 0.0), math.pi / 2); A = min(max(A + 5.0 * dA, 0.0), 1.0)
                    sims.append(dict(mode=mode, lam=lam, A0=A0, A_final=A, t_final_deg=math.degrees(t)))
        row["flow_simulations"] = sims
        out["table"].append(row)
    # numerical Jacobian of the t-flow at the absorbed point (real penalty code, CoDI vs UniDI weights)
    jac = []
    for lam in [0.3, 1.0, 3.0]:
        for mode in ["codi", "unidi"]:
            w = 0.0 if mode == "codi" else 1.0
            ts = t_star(1.0, lam, w)
            def grad_t(t):
                th = torch.tensor(t, dtype=torch.float64, requires_grad=True)
                W = torch.stack([torch.tensor([0.0, 1.0], dtype=torch.float64), torch.stack([torch.cos(th), torch.sin(th)])])
                ww = torch.tensor([[0.0, w], [w, 0.0]], dtype=torch.float64)
                J = PI_C * 1.0 * (MU2 - MU1 ** 2 * torch.sin(2 * th)) + lam * weighted_incoherence(W, ww) * 2 / M
                return float(torch.autograd.grad(J, th)[0])
            h = 1e-5
            jac.append(dict(lam=lam, mode=mode, t_star_deg=math.degrees(ts), grad_at_t_star=grad_t(ts),
                            hessian_t=(grad_t(ts + h) - grad_t(ts - h)) / (2 * h),
                            parent_refire_gain=MU2 - MU1 ** 2 * math.sin(2 * ts)))
    out["absorbed_point_hessian"] = jac
    return out


def main():
    t0 = time.time()
    out = dict(constants=dict(pi_c=PI_C, mu1=MU1, mu2=MU2, m=M))
    out["autograd_check"] = check_autograd()
    out["lrec_monte_carlo_check"] = check_lrec()
    out["gradient_descent_check"] = check_gd()
    out["absorbed_fixed_point_stability"] = stability_analysis()
    # ---- trained SAEs: closure and per-pair stationarity
    seeds = [0, 1, 2, 3, 4]
    jobs = [dict(method="BatchTopK", lam=0.0, seed=s) for s in seeds]
    jobs += [dict(method=meth, lam=l, seed=s) for meth in ["CoDI", "UniDI"] for l in [0.1, 0.3, 1.0, 3.0] for s in seeds]
    with mp.get_context("fork").Pool(int(os.environ.get("PROCS", 8))) as pool:
        runs = pool.map(job, jobs, chunksize=1)
    closure, station = [], {}
    for rr in runs:
        for p in rr["pairs"]:
            if not p["collision"] and np.isfinite(p["A"]):
                closure.append((rr["method"], p["A"], p["r"]))
    cl = np.array([(a, r) for _, a, r in closure])
    out["closure_r_eq_1_minus_A"] = dict(n_pairs=len(cl), pearson_r_vs_1mA=float(np.corrcoef(cl[:, 1], 1 - cl[:, 0])[0, 1]),
                                         mean_abs_err=float(np.mean(np.abs(cl[:, 1] - (1 - cl[:, 0])))),
                                         note="non-collision parent/child pairs, EMA r at end of training vs 1 - per-pair absorption, all 45 runs")
    for meth in ["BatchTopK", "CoDI", "UniDI"]:
        for lam in sorted({j["lam"] for j in jobs if j["method"] == meth}):
            P = [p for rr in runs if rr["method"] == meth and rr["lam"] == lam for p in rr["pairs"] if not p["collision"] and np.isfinite(p["A"])]
            if meth == "BatchTopK":
                pred = [t_star(p["A"], 0.0, 1.0) for p in P]
            elif meth == "CoDI":
                pred = [t_star(p["A"], lam, p["r"]) for p in P]
            else:
                pred = [t_star(p["A"], lam, 1.0) for p in P]
            obs = [p["t_obs"] for p in P]
            key = f"{meth}@{lam}"
            station[key] = dict(n_pairs=len(P), mean_obs_deg=float(np.degrees(np.mean(obs))), mean_pred_deg=float(np.degrees(np.mean(pred))),
                                median_obs_deg=float(np.degrees(np.median(obs))), median_pred_deg=float(np.degrees(np.median(pred))),
                                spearman=float(stats.spearmanr(pred, obs).statistic) if np.std(pred) > 0 else None,
                                mean_A=float(np.mean([p["A"] for p in P])), mean_contamination=float(np.mean([p["contamination"] for p in P])),
                                frac_collision_pairs=float(np.mean([p["collision"] for rr in runs if rr["method"] == meth and rr["lam"] == lam for p in rr["pairs"]])))
    out["per_pair_stationarity"] = station
    # self-blinding on trained CoDI SAEs: pairs with A >= 0.95 (full absorption) and their r
    full_pairs = [p for rr in runs if rr["method"] == "CoDI" for p in rr["pairs"] if not p["collision"] and p["A"] >= 0.95]
    out["trained_codi_full_absorption_pairs"] = dict(n=len(full_pairs), mean_r=float(np.mean([p["r"] for p in full_pairs])) if full_pairs else None,
                                                     mean_contamination_deg=float(np.degrees(np.mean([p["t_obs"] for p in full_pairs]))) if full_pairs else None)
    # ---- lambda* vs empirical transition (results/v2_sweep.json, 10 seeds; BatchTopK from v2_gate1 seeds 0-9)
    sw = json.load(open(os.path.join(ROOT, "results/v2_sweep.json")))["runs"]
    g1 = json.load(open(os.path.join(ROOT, "results/v2_gate1.json")))["runs"]
    A0 = float(np.mean([r["absorption"] for r in g1 if r["method"] == "BatchTopK" and r["seed"] < 10]))
    trans = dict(A0_btk_absorption=A0)
    for meth in ["CoDI", "UniDI"]:
        lams = sorted({r["ortho"] for r in sw if r["base_method"] == meth})
        ab = [float(np.mean([r["absorption"] for r in sw if r["base_method"] == meth and r["ortho"] == l])) for l in lams]
        lo = min(ab); mid = (A0 + lo) / 2
        lam_half = None
        pts = [(0.0, A0)] + list(zip(lams, ab))
        for (l1, a1), (l2, a2) in zip(pts, pts[1:]):
            if a1 >= mid >= a2:
                if l1 == 0.0:
                    lam_half = l2 * (a1 - mid) / (a1 - a2)       # linear from lam=0
                else:
                    f = (a1 - mid) / (a1 - a2); lam_half = float(math.exp(math.log(l1) + f * (math.log(l2) - math.log(l1))))
                break
        pred = PI_C * MU1 ** 2 * M * A0 / ((1 - A0) if meth == "CoDI" else 1.0)
        trans[meth] = dict(lambdas=lams, mean_absorption=ab, plateau=lo, midpoint=mid, empirical_lambda_half=lam_half,
                           predicted_lambda_star=pred, ratio_pred_over_emp=(pred / lam_half) if lam_half else None)
    trans["note"] = ("lam* defined by halving the contamination angle (t*=22.5 deg) at the BatchTopK absorption level A0; "
                     "empirical lam_half = log-interpolated lambda at which mean absorption is midway between BatchTopK and the "
                     "lowest swept value. These are different (if related) operationalisations; treat agreement as order-of-magnitude.")
    out["lambda_star_vs_v2_sweep"] = trans
    out["runs"] = runs
    out["seconds"] = time.time() - t0
    json.dump(out, open(os.path.join(ROOT, "results/evergreen_theory.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k not in ("runs", "absorbed_fixed_point_stability", "gradient_descent_check", "autograd_check", "lrec_monte_carlo_check")}, indent=1, default=float))
    print("autograd max err", out["autograd_check"]["max_abs_err"], "zero at r=0", out["autograd_check"]["grad_exactly_zero_at_r0"],
          "lrec err", out["lrec_monte_carlo_check"]["max_abs_err"], "gd err deg", out["gradient_descent_check"]["max_abs_err_deg"])


if __name__ == "__main__":
    main()

"""P1: planted three-channel positive control for the intervention-based absorption diagnostic (experiments/confirm_channels.py).

Synthetic world (per seed): d = 768 (as Pythia-160M), N = 64 ground-truth features (8 families = parent + 3
children, 32 context features), oracle SAE with m = 2N = 128 latents (64 GT latents + 64 spare latents whose
encoders read a dense background component, giving a realistic long tail of small pre-activations and chance
probe cosines). Probe p = unit(0.958 d_p + 0.287 g), g random _|_ d_p (an imperfect linear probe).
Absorption prompts: parent on + exactly one child on + 6 context features + background noise.
Two firing rules: 'threshold' (BatchTopK inference, tau = 0.3) and 'topk' (k = 10).

Planted conditions (child c1 of every family is the planted absorber; c2, c3 are clean):
  clean      no plant (should yield ~no full-absorption prompts)
  C1         absorber crowding: w_c1 = unit(d_c1 + 0.8 d_p), e_c1 = 1.28 d_c1, parent encoder e_p = d_p - 1.5 d_c1
             (direct inhibitory overlap e_p.w_c1 < 0; under 'topk' the absorber also occupies a slot)
  C2         encoder recall failure, aligned decoy absorber: same w_c1 / e_c1 as C1 (absorber present and
             probe-aligned) but e_p = unit(d_p + u), u _|_ all GT dirs, x contains s*u, s ~ N(0, 0.6)
             (probe-orthogonal interference not attributable to any active latent)
  C2clean    as C2 but clean child decoders (w_c = d_c), as in the pre-specification
  C3         chance-cosine artifact: clean decoders/encoders, parent magnitude weak (U(0.05, 0.25)) on 40% of
             prompts (no absorber; the feature is barely present)
Ground-truth per-prompt cause (GT intervention in feature space, independent of the diagnostic):
  GT1 = parent fires after removing the c1 child component a_c d_c1 from x;  GT2 = fires after removing s*u;
  GT3 = neither (fires only if the parent magnitude is restored to 1).
Pre-specified pass criterion: on every planted condition, >= 85% of SAEBench-full prompts receive the planted
channel and every off-diagonal cross-talk cell is <= 10%."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
from experiments.confirm_channels import LinSAE, diagnose_letter, channel_table
from experiments.evergreen_common import boot_ci

D, NF, NCH, NCTX = 768, 8, 3, 32
N = NF * (1 + NCH) + NCTX
M = 2 * N
NSPARE = M - N
PROMPTS_PER_FAMILY = 1500
SEEDS = list(range(10))
TAU, K_TOPK = 0.3, 10
CONDS = ["clean", "C1", "C2", "C2clean", "C3"]
KINDS = ["threshold", "topk"]


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def build(seed, cond, kind):
    g = torch.Generator().manual_seed(1000 * seed + 7)
    Q, _ = torch.linalg.qr(torch.randn(D, N + 2 + NSPARE, generator=g))
    Dir = Q[:, :N].t().contiguous()                     # GT directions (orthonormal)
    u = Q[:, N]                                         # nuisance direction (_|_ all GT)
    bg_basis = Q[:, N + 1:].t()                         # spare / background directions (_|_ GT)
    parents = [f * (1 + NCH) for f in range(NF)]
    children = [[p + 1 + i for i in range(NCH)] for p in parents]
    ctx = list(range(NF * (1 + NCH), N))
    Wdec = torch.zeros(M, D); E = torch.zeros(D, M)
    Wdec[:N] = Dir; E[:, :N] = Dir.t()
    # spare latents: decoder = random mixture (chance probe cosines), encoder reads background component
    Wdec[N:] = unit(torch.randn(NSPARE, D, generator=g))
    E[:, N:] = bg_basis[:NSPARE].t()
    c = torch.zeros(M)
    for p, ch in zip(parents, children):
        c1 = ch[0]
        if cond in ("C1", "C2"):
            Wdec[c1] = unit(Dir[c1] + 0.8 * Dir[p]); E[:, c1] = 1.28 * Dir[c1]
        if cond == "C1":
            E[:, p] = Dir[p] - 1.5 * Dir[c1]
        if cond in ("C2", "C2clean"):
            E[:, p] = unit(Dir[p] + u)
    sae = LinSAE(E, c, Wdec, torch.zeros(D), kind, thr=TAU if kind == "threshold" else None, k=K_TOPK)
    probes = {}
    for p in parents:
        gg = torch.randn(D, generator=g); gg = unit(gg - (gg @ Dir[p]) * Dir[p])
        probes[p] = unit(0.958 * Dir[p] + 0.287 * gg)
    return dict(sae=sae, Dir=Dir, u=u, bg=bg_basis[:NSPARE], parents=parents, children=children, ctx=ctx, g=g, probes=probes)


def sample(W, cond, fam, n, g):
    """Absorption prompts for one family. Returns X, and the GT pieces needed for interventions."""
    p, ch = W["parents"][fam], W["children"][fam]
    Dir = W["Dir"]
    a_p = 0.8 + 0.4 * torch.rand(n, generator=g)
    weak = torch.zeros(n, dtype=torch.bool)
    if cond == "C3":
        weak = torch.rand(n, generator=g) < 0.4
        a_p = torch.where(weak, 0.05 + 0.2 * torch.rand(n, generator=g), a_p)
    which = torch.randint(0, NCH, (n,), generator=g)
    a_c = 0.8 + 0.4 * torch.rand(n, generator=g)
    X = a_p[:, None] * Dir[p][None] + a_c[:, None] * Dir[torch.tensor(ch)[which]]
    child_part = a_c[:, None] * Dir[torch.tensor(ch)[which]]
    ctx = torch.tensor(W["ctx"])
    for _ in range(6):
        j = ctx[torch.randint(len(ctx), (n,), generator=g)]
        X = X + (1.0 + 1.0 * torch.rand(n, generator=g))[:, None] * Dir[j]
    # dense background (read by spare latents): coefficients N(0, 0.12) on background basis + isotropic noise
    X = X + (0.12 * torch.randn(n, NSPARE, generator=g)) @ W["bg"] + 0.01 * torch.randn(n, D, generator=g)
    s = torch.zeros(n)
    if cond in ("C2", "C2clean"):
        s = 0.6 * torch.randn(n, generator=g)
        X = X + s[:, None] * W["u"][None]
    return X, dict(a_p=a_p, weak=weak, which=which, child_part=child_part, s=s)


def gt_cause(W, X, info, fam, cond):
    sae = W["sae"]; p = W["parents"][fam]
    fires = lambda Xp: sae.fires_and_acts(sae.pre(Xp))[0][:, p]
    is_c1 = info["which"] == 0
    g1 = fires(X - info["child_part"] * is_c1[:, None].float())
    g2 = fires(X - info["s"][:, None] * W["u"][None])
    lab = torch.full((X.shape[0],), 3)
    lab[g2] = 2
    lab[g1 & ~g2] = 1
    lab[g1 & g2] = 12                                    # both interventions restore (ambiguous)
    return lab


def run(seed, cond, kind):
    W = build(seed, cond, kind)
    gen = torch.Generator().manual_seed(77 + seed)
    rows_all = []
    for fam in range(NF):
        X, info = sample(W, cond, fam, PROMPTS_PER_FAMILY, W["g"])
        p = W["parents"][fam]
        rows, _ = diagnose_letter(W["sae"], X, W["probes"][p], [p], gen)
        gt = gt_cause(W, X, info, fam, cond)
        for r, gl, wh in zip(rows, gt.tolist(), info["which"].tolist()):
            r["gt"] = gl; r["fam"] = fam; r["child"] = wh
        rows_all += rows
    return rows_all




PLANTED = {"C1": 1, "C2": 2, "C2clean": 2, "C3": 3}


def analyze(res):
    out = {}
    for kind in KINDS:
        for cond in CONDS:
            per_seed = [res[(kind, cond, s)] for s in SEEDS]
            F = [[r for r in rows if r["full"]] for rows in per_seed]
            nfull = [len(f) for f in F]
            ent = dict(n_full_per_seed=nfull, n_full_total=int(sum(nfull)),
                       manip_silent_rate=float(np.mean([np.mean([r["silent"] for r in rows]) for rows in per_seed])))
            if sum(nfull) > 0:
                mat = {c: [float(np.mean([r["channel"] == c for r in f])) if f else float("nan") for f in F] for c in (1, 2, 3)}
                ent["diag_share"] = {f"C{c}": dict(mean=float(np.nanmean(v)), ci=boot_ci([x for x in v if np.isfinite(x)]) if any(np.isfinite(v)) else None,
                                                   pooled=float(np.mean([r["channel"] == c for f in F for r in f]))) for c, v in mat.items()}
                pooled = [r for f in F for r in f]
                gts = sorted(set(r["gt"] for r in pooled))
                ent["gt_vs_diag_pooled"] = {f"GT{g}": {f"C{c}": int(sum(1 for r in pooled if r["gt"] == g and r["channel"] == c)) for c in (1, 2, 3)} for g in gts}
                gt_ok = [r for r in pooled if r["gt"] in (1, 2, 3)]
                ent["gt_accuracy_pooled"] = float(np.mean([r["gt"] == r["channel"] for r in gt_ok])) if gt_ok else float("nan")
                ent["channel_table_pooled"] = channel_table([r for rows in per_seed for r in rows])
                if cond in PLANTED:
                    pc = PLANTED[cond]
                    rec = [x for x in mat[pc] if np.isfinite(x)]
                    ent["recovery"] = dict(mean=float(np.mean(rec)), ci=boot_ci(rec), pooled=ent["diag_share"][f"C{pc}"]["pooled"])
                    ent["max_crosstalk"] = float(max(ent["diag_share"][f"C{c}"]["pooled"] for c in (1, 2, 3) if c != pc))
                    ent["pass"] = bool(ent["recovery"]["pooled"] >= 0.85 and ent["max_crosstalk"] <= 0.10)
            out[f"{kind}/{cond}"] = ent
    evaluable = {k: v for k, v in out.items() if k.split("/")[1] in PLANTED and v.get("n_full_total", 0) >= 20}
    out["not_evaluable"] = [k for k, v in out.items() if k.split("/")[1] in PLANTED and v.get("n_full_total", 0) < 20]
    out["PASS_ALL_EVALUABLE"] = bool(all(v.get("pass", False) for v in evaluable.values()))
    out["clean_control_full_prompts"] = {k: v.get("n_full_total", 0) for k, v in out.items() if k.endswith("/clean")}
    return out


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    t0 = time.time()
    res = {}
    for kind in KINDS:
        for cond in CONDS:
            for s in SEEDS:
                res[(kind, cond, s)] = run(s, cond, kind)
            print(kind, cond, "done", round(time.time() - t0), flush=True)
    summary = analyze(res)
    slim = {f"{k[0]}/{k[1]}/{k[2]}": [r for r in v if r["full"]] for k, v in res.items()}
    json.dump(dict(config=dict(d=D, N=N, m=M, families=NF, children=NCH, ctx=NCTX, prompts_per_family=PROMPTS_PER_FAMILY,
                               seeds=SEEDS, tau=TAU, k_topk=K_TOPK, conds=CONDS, kinds=KINDS),
                   summary=summary, full_prompt_rows=slim, seconds=time.time() - t0),
              open("results/confirmatory_p1_planted.json", "w"), indent=1)
    print(json.dumps({k: (v.get("recovery"), v.get("max_crosstalk"), v.get("pass"), v.get("n_full_total")) if isinstance(v, dict) else v for k, v in summary.items()}, indent=0))

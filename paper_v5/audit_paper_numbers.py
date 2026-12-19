"""Audit paper_v5/main.tex (main text ends on page 10, references from page 11; v3/v4 results + v5 semantic NNLS refit and paired bootstrap CIs): every number traceable to
verified_numbers.json, independent re-computation of the v4 headline numbers from the raw result JSONs, no placeholders, no raw
unlinked numeric literals, all citations present in references.bib and traced, macros/tables regenerate byte-identically, clean LaTeX log."""
import json, os, re, subprocess, sys, hashlib, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PY = os.path.join(ROOT, ".venv/bin/python")
fails, notes = [], []
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()

# 1. macros regenerate deterministically from the result JSONs
before = {p: sha(os.path.join(HERE, p)) for p in ["numbers.tex", "numbers_macros.json", "verified_numbers.json"] + ["tables/" + t for t in sorted(os.listdir(os.path.join(HERE, "tables")))]}
subprocess.run([PY, os.path.join(HERE, "build_verified_ledger.py")], check=True, capture_output=True, cwd=ROOT)
subprocess.run([PY, os.path.join(HERE, "make_tex_numbers.py")], check=True, capture_output=True, cwd=HERE)
after = {p: sha(os.path.join(HERE, p)) for p in before}
changed = [p for p in before if before[p] != after[p]]
(fails if changed else notes).append(f"regeneration: {len(before)} generated files, changed={changed}")

tex = open(os.path.join(HERE, "main.tex")).read()
body = tex[tex.index("\\begin{document}"):]
body_nc = re.sub(r"(?<!\\)%.*", "", body)
tables = {t: open(os.path.join(HERE, "tables", t)).read() for t in os.listdir(os.path.join(HERE, "tables"))}

# 2. macro definitions and uses
defs = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(os.path.join(HERE, "numbers.tex")).read()))
pre = tex[:tex.index("\\begin{document}")]
predefs = set(re.findall(r"\\newcommand\{?\\(\w+)", pre)) | set(re.findall(r"\\DeclareMathOperator\*?\{\\(\w+)\}", pre))
used = set(re.findall(r"\\([A-Za-z]+)", body_nc))
num_used = sorted(u for u in used if u in defs)
notes.append(f"number macros defined={len(defs)}, used in text={len(num_used)}")
log = open(os.path.join(HERE, "main.log"), errors="ignore").read()
for pat in ["Undefined control sequence", "There were undefined references", "Citation .* undefined", "Reference .* undefined", "Overfull \\\\hbox",
            "Overfull \\\\vbox", "LaTeX Warning", "Package \\w+ Warning", "Class \\w+ Warning", "pdfTeX warning", "^! "]:
    m = re.findall(pat, log, re.M)
    (fails if m else notes).append(f"log '{pat}': {len(m)}")
notes.append(f"log 'Underfull' (info only): {len(re.findall('Underfull', log))}")
blg = open(os.path.join(HERE, "main.blg"), errors="ignore").read()
bw = re.findall(r"Warning--", blg) + re.findall(r"^I .*", blg, re.M)
(fails if bw else notes).append(f"bibtex warnings/errors: {len(bw)}")

# 3. raw numeric literals in the body must match the ledger or a design-constant whitelist
V = json.load(open(os.path.join(HERE, "verified_numbers.json")))
vals = []
def walk(o):
    if isinstance(o, dict): [walk(v) for v in o.values()]
    elif isinstance(o, list): [walk(v) for v in o]
    elif isinstance(o, (int, float)) and not isinstance(o, bool): vals.append(float(o))
walk(V)
ledger = set()
for v in vals:
    for s in [v, 100 * v]:
        for nd in range(0, 4): ledger.add(f"{s:.{nd}f}")
WHITE = set("""80 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 18 20 22 24 25 26 30 32 36 40 50 64 100 128 160 500 768 1000 1600 2304 2500 3000 8000
0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 1.0 0.01 0.025 0.03 0.05 0.85 0.95 0.40 0.10 85 95 2004 2023 2024 2025 2026 2027 1B 2B 160M 4k 16k 65k 2048
0.25 401 0.8 0.2 70 20000 4096 16384 65536 12 14 16 2pow 0107 0108 0125 L0 L8 L12""".split())
scan = re.sub(r"\\(label|ref|eqref|cite[pt]?|input|path|texttt|includegraphics|url|href|begin|end|bibliography\w*)\*?(\[[^\]]*\])?\{[^}]*\}", " ", body_nc)
scan = re.sub(r"\\[A-Za-z]+", " ", scan)
lits = re.findall(r"(?<![A-Za-z0-9_.])(\d+(?:\{,\}\d{3})*(?:\.\d+)?)(?![A-Za-z0-9])", scan)
unmatched = {}
for l in lits:
    c = l.replace("{,}", "").replace(",", "").replace("{", "").replace("}", "")
    if c in WHITE or c in ledger or c.lstrip("0") in WHITE: continue
    try:
        f = float(c)
        if any(abs(f - x) < 5e-4 * max(1, abs(f)) for x in [*vals, *[100 * v for v in vals]]): continue
    except ValueError: pass
    unmatched[c] = unmatched.get(c, 0) + 1
(fails if unmatched else notes).append(f"raw numeric literals scanned={len(lits)}; not in ledger/whitelist={unmatched}")

# 4. placeholders
txt = subprocess.run(["pdftotext", os.path.join(HERE, "main.pdf"), "-"], capture_output=True, text=True).stdout
ph = {p: len(re.findall(p, body_nc + "\n".join(tables.values()) + txt)) for p in [r"\bTODO\b", r"\bTBD\b", r"\bXX+\b", r"\?\?", r"(?i)placeholder", r"(?i)citation needed", r"(?i)lorem"]}
(fails if any(ph.values()) else notes).append(f"placeholders: {ph}")

# 5. citations
keys = set()
for m in re.findall(r"\\cite[pt]?\*?(?:\[[^\]]*\])?\{([^}]*)\}", body_nc): keys |= {k.strip() for k in m.split(",")}
bib = open(os.path.join(HERE, "references.bib")).read()
entries = dict(re.findall(r"@\w+\{([^,]+),(.*?)\n\}", bib, re.S))
missing = sorted(keys - set(entries))
(fails if missing else notes).append(f"cited keys={len(keys)}, missing from bib={missing}")
audit_md = open(os.path.join(ROOT, "LITERATURE_ORIGINALITY_AUDIT.md")).read().lower()
# foundational references not discussed in the audit file; titles verified against the arXiv API (export.arxiv.org,
# 2026-12-13) or, for the two Transformer Circuits posts, against their canonical URLs
EXTERNAL = {"biderman2023pythia": "2304.01373", "cunningham2023sparse": "2309.08600", "gao2024scaling": "2406.04093",
            "gemma2024gemma2": "2408.00118", "paulo2025same": "2501.16615", "rajamanoharan2024gated": "2404.16014",
            "rajamanoharan2024jumprelu": "2407.14435", "bricken2023monosemanticity": "transformer-circuits.pub/2023/monosemantic-features",
            "templeton2024scaling": "transformer-circuits.pub/2024/scaling-monosemanticity",
            # v3 additions, verified against the arXiv API (export.arxiv.org, 2026-12-13): title/authors/venue as in references.bib
            "oneill2024amortisation": "2411.13117", "barinpacela2026stop": "2603.28744",
            # v4 addition, verified against the arXiv API (export.arxiv.org, 2026-12-13): Lieberum et al., Gemma Scope
            "lieberum2024gemmascope": "2408.05147",
            # December revision additions, checked against the publisher, proceedings or original post:
            # Chanin et al., toy models of feature absorption (LessWrong, 2024); Smith, inference-time optimisation (GDM progress update #1, 2024);
            # Pati et al., orthogonal matching pursuit (Asilomar 1993, doi:10.1109/ACSSC.1993.342465); Kantamneni et al. (ICML 2025, PMLR 267);
            # Engels et al. (TMLR 2025); Makelov et al. (ICLR 2025); Wright and Sharkey, feature suppression (Alignment Forum, 2024)
            "chanin2024toy": "lesswrong.com/posts/kcg58WhRxFA9hv9vN", "smith2024ito": "lesswrong.com/posts/C5KAZQib3bzzpeyrg",
            "pati1993omp": "10.1109/ACSSC.1993.342465", "kantamneni2025useful": "PMLR 267",
            "engels2024darkmatter": "2410.14670", "makelov2025principled": "2405.08366",
            "wright2024suppression": "alignmentforum.org/posts/3JuSjTZyMzaSeTxKk"}
untraced = []
for k in sorted(keys):
    e = entries.get(k, "")
    ax = re.search(r"(\d{4}\.\d{4,5})", e)
    title = re.search(r"title\s*=\s*\{+([^}]*)", e)
    tw = re.sub(r"[^a-z0-9 ]", " ", (title.group(1) if title else "").lower()).split()
    probe = " ".join(tw[:4])
    if k in EXTERNAL: continue
    if (ax and ax.group(1) in audit_md) or (probe and probe in re.sub(r"[^a-z0-9 ]", " ", audit_md)): continue
    untraced.append(k)
(fails if untraced else notes).append(f"citations traced to audit md or externally verified list; untraced to LITERATURE_ORIGINALITY_AUDIT.md (check manually / older verified bib): {untraced}")


# 6. v4: independent re-computation of headline numbers straight from the raw result JSONs (separate code path from the ledger)
import numpy as np
RJ = lambda p: json.load(open(os.path.join(ROOT, p)))
Mac = json.load(open(os.path.join(HERE, "numbers_macros.json")))
def P(x, d=1): return f"{100 * x:.{d}f}\\%"
chk = {}
# 6a multi-layer
MLJ = RJ("results/v4_multilayer.json")
chk["MlNfull"] = f"{MLJ['pooled']['n_full_total']:,}".replace(",", "{,}")
chk["MlRecallPool"] = P(MLJ["pooled"]["C2_fprm_recall_full"]); chk["MlWrongPool"] = P(MLJ["pooled"]["wrong_recall_full"], 2)
chk["MlRestPool"] = P(MLJ["pooled"]["rest_full"], 2); chk["MlCOnePool"] = P(MLJ["pooled"]["share_C1"], 2)
chk["MlRecallMin"] = P(min(r["C2_fprm_recall_full"] for r in MLJ["summary"])); chk["MlWrongMax"] = P(max(r["wrong_recall_full"] for r in MLJ["summary"]))
chk["MlFullFiveS"] = P([r for r in MLJ["summary"] if r["layer"] == 5 and r["key"].startswith("16384")][0]["full_absorption"])
chk["MlFullTwentyL"] = P([r for r in MLJ["summary"] if r["layer"] == 20 and r["key"].startswith("65536")][0]["full_absorption"])
# 6b complete pursuit at 65k, from the frozen V4-2 summary file (independent of the ledger's own row construction)
PJ = RJ("results/v4_pursuit_65k.json")["rows"]
mp = [r["ratio_full_fixed"] for r in PJ if r["mode"] == "mp_zero"]
chk["PcMpSixtyfiveMin"] = f"{min(mp):.2f}"; chk["PcMpSixtyfiveMax"] = f"{max(mp):.2f}"
sp = [r["restore"] for r in PJ if r["mode"] == "semi_fista" and r["model"] == "pythia"]; sg = [r["restore"] for r in PJ if r["mode"] == "semi_fista" and r["model"] == "gemma"]
chk["PcSemiPySixtyfiveRestMax"] = P(max(sp)); chk["PcSemiGmSixtyfiveRestMin"] = P(min(sg)); chk["PcSemiGmSixtyfiveRestMax"] = P(max(sg))
fz = [-r["dfve"] for r in PJ if r["mode"] == "fista_zero"]
chk["PcFzSixtyfiveDfveWorst"] = f"{100 * max(fz):.1f}"; chk["PcFzSixtyfiveDfveBest"] = f"{100 * min(fz):.1f}"
# 6c re-alignment, from the summary JSON
RA = RJ("results/v4_encoder_realignment_summary.json")["rows"]
rf = [r for r in RA if r["kind"] == "refit" and r["beta"] in (0.5, 1.0) and r["ckpt"].split("/")[1] in ("BatchTopK", "JumpRelu")]
chk["RaRestMin"] = P(min(r["restore_fixed"] for r in rf)); chk["RaRestMax"] = P(max(r["restore_fixed"] for r in rf))
chk["RaRestRedMin"] = P(min(r["restore_red"] for r in rf)); chk["RaRestRedMax"] = P(max(r["restore_red"] for r in rf))
h = [r for r in rf if r["beta"] == 0.5]
chk["RaDfveHalfMin"] = f"{-100 * max(r['d_fve_vs_orig'] for r in h):.1f}"; chk["RaDfveHalfMax"] = f"{-100 * min(r['d_fve_vs_orig'] for r in h):.1f}"
o = [r for r in rf if r["beta"] == 1.0]
chk["RaPersistOneMin"] = P(1 - max(r["restore_fixed"] for r in o)); chk["RaPersistOneMax"] = P(1 - min(r["restore_fixed"] for r in o))
s65 = [r for r in rf if r["ckpt"].startswith("65536")]
chk["RaFOneSixMin"] = f"{100 * min(r['d_fixed_f1_vs_orig'] for r in s65):+.1f}"; chk["RaFOneSixMax"] = f"{100 * max(r['d_fixed_f1_vs_orig'] for r in s65):+.1f}"
semi = {(r["model"], r["ckpt"]): r["restore"] for r in PJ if r["mode"] == "semi_fista"}
rat = [r["restore_fixed"] / semi[(r["model"], r["ckpt"])] for r in s65]
chk["RaRatioSemiMin"] = f"{min(rat):.1f}"; chk["RaRatioSemiMax"] = f"{max(rat):.0f}"
chk["RaRawMinFve"] = f"{min(r['fve'] for r in RA if r['kind'] == 'raw' and r['beta'] > 0):.2f}".replace("-", "$-$")
chk["RaFullDownHalf"] = str(sum(r["d_fixed_full_vs_orig"] < 0 for r in h)); chk["RaFullDownOne"] = str(sum(r["d_fixed_full_vs_orig"] < 0 for r in o))
SG = RJ("results/v4_encoder_realignment_semantic_gemma.json")
rg = [v["betas"][b]["fixed"]["restore_main_on_base_full"] for v in SG.values() for b in ("0.5", "1.0")]
chk["RsGmRestMin"] = P(min(rg)); chk["RsGmRestMax"] = P(max(rg))
nup = 0; ntot = 0
for m in ("pythia", "gemma"):
    for v in RJ(f"results/v4_encoder_realignment_semantic_{m}.json").values():
        for b in ("0.5", "1.0"):
            ntot += 1; nup += v["betas"][b]["fixed"]["full_absorption"] > v["betas"]["0.0"]["fixed"]["full_absorption"]
chk["RsNup"] = str(nup); chk["RsN"] = str(ntot)
bad = {k: (v, Mac.get(k)) for k, v in chk.items() if Mac.get(k) != v}
(fails if bad else notes).append(f"independent v4 recomputation: {len(chk)} headline macros checked, mismatches={bad}")
# 6d the 4k/16k entries of the live pursuit files must be byte-identical to the frozen v3 snapshots
same = all(json.dumps(RJ(f"results/v3_pursuit_{m}_frozen.json")[k], sort_keys=True) == json.dumps(RJ(f"results/v3_pursuit_{m}.json")[k], sort_keys=True)
           for m in ("pythia", "gemma") for k in RJ(f"results/v3_pursuit_{m}_frozen.json"))
(notes if same else fails).append(f"v3 frozen pursuit snapshot identical to complete files on 4k/16k: {same}")
# 6e every v4 macro used in the body is defined; figures referenced exist (PDF + PNG)
v4used = sorted(u for u in used if (u.startswith(("Ml", "Ra", "Rs", "Pc")) or u == "AllNckVFour") and u not in predefs)
undef = [u for u in v4used if u not in defs]
(fails if undef else notes).append(f"v4 macros used in text={len(v4used)}, undefined={undef}")
figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body_nc)
missing_f = [g for g in figs if not (os.path.exists(os.path.join(HERE, g)) and os.path.exists(os.path.join(HERE, g.replace(".pdf", ".png"))))]
(fails if missing_f else notes).append(f"figures referenced={len(figs)}, missing pdf/png={missing_f}")
# 6f v3 numbers unchanged: every macro from paper_v3/numbers.tex is defined identically in paper_v4/numbers.tex
v3defs = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{((?:[^{}]|\{[^{}]*\})*)\}", open(os.path.join(ROOT, "paper_v3", "numbers.tex")).read()))
norm = lambda x: x.replace("\\ensuremath{-}", "-")  # the minus sign in interval macros is typeset as a math minus; the digits are unchanged
defs_nest = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{((?:[^{}]|\{[^{}]*\})*)\}", open(os.path.join(HERE, "numbers.tex")).read()))
chg = [k for k in v3defs if norm(defs_nest.get(k) or "") != norm(v3defs[k])]
(fails if chg else notes).append(f"v3 macros carried over unchanged: {len(v3defs) - len(chg)}/{len(v3defs)}, changed={chg}")

# 6g v5: independent recomputation from the raw v5 result JSONs (separate code path from ledger + macro generator)
S5 = RJ("results/v5_semantic_refit.json")["checkpoints"]; B5 = RJ("results/v5_bootstrap_cis.json")
c5 = {}
fv = [S5[k]["betas"][b]["refit"]["fve"] for k in S5 for b in ("0.5", "1.0")]
c5["SrRefitFveMin"] = f"{min(fv):.3f}"; c5["SrRefitFveMax"] = f"{max(fv):.3f}"
gr = [S5[k]["betas"][b]["refit"]["fixed"]["restore_main_on_base_full"] for k in S5 if k.startswith("gemma") and "Matryoshka" not in k for b in ("0.5", "1.0")]
c5["SrGmRestMin"] = P(min(gr)); c5["SrGmRestMax"] = P(max(gr))
up = [S5[k]["betas"][b]["refit"]["fixed"]["full_absorption"] > S5[k]["betas"]["0.0"]["refit"]["fixed"]["full_absorption"] for k in S5 for b in ("0.5", "1.0")]
c5["SrNup"] = str(sum(up)); c5["SrN"] = str(len(up))
# pooled restoration recomputed directly from per-letter counts (v5 events files), no bootstrap needed for the point estimate
pts = []
for m in ("pythia", "gemma"):
    E = RJ(f"results/v5_realign_letter_events_{m}.json")
    for k, v in E.items():
        if k.split("/")[1] in ("BatchTopK", "JumpRelu"):
            pr = v["betas"]["1.0"]["refit"]["per_letter_restore"]
            pts.append(sum(x["n_restored"] for x in pr.values()) / sum(x["n_base_full"] for x in pr.values()))
c5["BsRaOneRest"] = P(float(np.mean(pts)))
q = B5["realign_letter_pooled"]["matched/refit/beta1.0/restore"]["ci95"]
c5["BsRaOneRestCI"] = f"[{100 * q[0]:.1f}, {100 * q[1]:.1f}]"
mpq = B5["pursuit_65k_pooled"]["mp_zero"]
c5["BsMpUp"] = str(mpq["n_ckpt_delta_ci_above_zero"]); c5["BsPcN"] = str(mpq["n_checkpoints"])
# v5 final polish: probe-selection validation and NNLS fairness, recomputed straight from the raw result JSONs
_pbr = {m: RJ(f"results/v5_probe_bias_validation_{m}.json")["checkpoints"] for m in ("pythia", "gemma")}
c5["PbRestHoMax"] = f"{100 * max(v['heldout']['rest_full'] for m in _pbr for v in _pbr[m].values()):.2f}\\%"
c5["PbPyRecallHo"] = P(float(np.mean([v["fpr_heldout"]["fprm_recall_full_heldout_tau"] for v in _pbr["pythia"].values()])))
c5["PbGmRecallHo"] = P(float(np.mean([v["fpr_heldout"]["fprm_recall_full_heldout_tau"] for v in _pbr["gemma"].values()])))
c5["PbPyRecallIn"] = Mac["CsPyRecall"]; c5["PbGmRecallIn"] = Mac["CsGmRecall"]          # held-out script's in-sample arm must reproduce Exp. 4
_ra = {(r["model"], r["ckpt"], r["beta"]): r for r in RA if r["kind"] == "refit" and r["ckpt"].split("/")[1] in ("BatchTopK", "JumpRelu")}
_dz = [_ra[(m, c, 0.5)]["fixed_full"] - _ra[(m, c, 0.0)]["fixed_full"] for (m, c, b) in _ra if b == 0.5]
c5["NfDfullRzHalfMin"] = f"{-100 * max(_dz):.1f}"; c5["NfDfullRzHalfMax"] = f"{-100 * min(_dz):.1f}"
bad5 = {k: (v, Mac.get(k)) for k, v in c5.items() if Mac.get(k) != v}
(fails if bad5 else notes).append(f"independent v5 recomputation: {len(c5)} headline macros checked, mismatches={bad5}")
# v5 bootstrap protocol and v4 reproduction by the per-letter re-run
(notes if B5["protocol"]["n_boot"] == 2000 and B5["protocol"]["paired"] else fails).append(f"bootstrap protocol: {B5['protocol']}")
err = max(max(abs(x["full_abs_v4"] - x["full_abs_v5"]), abs((x["restore_v4"] or 0) - (x["restore_v5"] or 0)))
          for m in ("pythia", "gemma") for v in RJ(f"results/v5_realign_letter_events_{m}.json").values() for x in v["repro"].values())
(notes if err < 1e-12 else fails).append(f"v5 per-letter re-run reproduces v4 full absorption/restoration: max abs err={err}")
# page layout: the Conclusion must come before the References heading, and the main text (before References) must end by page 12
import subprocess as _sp
refp = None; concp = None
for pg in range(1, 20):
    tx = _sp.run(["pdftotext", "-f", str(pg), "-l", str(pg), os.path.join(HERE, "main.pdf"), "-"], capture_output=True, text=True).stdout
    if concp is None and re.search(r"^\s*Conclusion", tx, re.M): concp = pg
    if re.search(r"^\s*References\s*$", tx, re.M):
        refp = pg; break
ok = refp is not None and concp is not None and concp <= refp and refp <= 13
(notes if ok else fails).append(f"page layout: Conclusion on page {concp}, References heading on page {refp} (main text must end by page 12)")
pages = re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", os.path.join(HERE, "main.pdf")], capture_output=True, text=True).stdout)
notes.append(f"main.pdf pages={pages.group(1) if pages else '?'}")

print("FAIL" if fails else "PASS")
for f in fails: print("  FAIL:", f)
for n in notes: print("  ok/info:", n)
sys.exit(1 if fails else 0)

"""Generate paper_v5/numbers.tex (v4 macros + v5 macros) (LaTeX macros) and paper_v3/tables/*.tex from verified_numbers.json ONLY."""
import json, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
V = json.load(open(os.path.join(HERE, "verified_numbers.json")))
os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
M = {}
D = "$"
def f(x, d=3): return f"{x:.{d}f}"
def pct(x, d=1): return f"{100 * x:.{d}f}\\%"
def pv(p):
    return "<10^{-3}" if p < 1e-3 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
def ci(c, d=3): return "[" + ", ".join(f"{x:.{d}f}".replace("-", "\\ensuremath{-}") for x in c) + "]"
def cip(c, d=1): return f"[{100 * c[0]:.{d}f}, {100 * c[1]:.{d}f}]"
def S(name, val): M[name] = val
def I(x): return f"{int(x):,}".replace(",", "{,}")

sy = V["synthetic_v2"]
S("SynSeeds", str(sy["n_seeds"])); S("SynAbsBTK", f(sy["BatchTopK"]["absorption"]["mean"])); S("SynAbsCoDI", f(sy["CoDI"]["absorption"]["mean"]))
S("SynRed", f"{100 * sy['codi_relative_reduction_vs_btk']:.0f}\\%")
S("SynPccBTK", f(sy["BatchTopK"]["parent_child_cos"]["mean"], 2)); S("SynPccCoDI", f(sy["CoDI"]["parent_child_cos"]["mean"], 2))
au = V["pythia_codi_autopsy"]; B, C = au["BatchTopK"], au["CoDI"]
S("AutPromptsPerSAE", I(B["n_prompts_per_sae"])); S("AutPromptsTotal", I(B["n_prompts_total"]))
S("AutNfullBTK", I(B["n_full"])); S("AutNfullCoDI", I(C["n_full"]))
S("AutFullBTK", pct(B["full_rate"], 2)); S("AutFullCoDI", pct(C["full_rate"], 2))
pd_ = au["paired_full_rate_diff_codi_minus_btk"]
S("AutDiffPP", f"{100 * pd_['mean']:+.2f}"); S("AutDiffPt", f"{pd_['p_ttest']:.2f}"); S("AutDiffPw", f"{pd_['p_wilcoxon']:.2f}")
S("AutCosBTK", f(B["abs_cos_wmain_wabs_full_mean"])); S("AutCosCoDI", f(C["abs_cos_wmain_wabs_full_mean"], 4))
S("AutCosRatio", f"{au['decoder_cos_ratio_btk_over_codi_full']:.1f}"); S("AutChanceCos", f(B["chance_abs_cos_null"]))
S("AutRestBTK", pct(B["absorber_subtraction_restores_full"], 2)); S("AutRestCoDI", pct(C["absorber_subtraction_restores_full"], 2))
S("AutProbeBTK", pct(B["probe_only_encoder_fires_full"])); S("AutProbeCoDI", pct(C["probe_only_encoder_fires_full"]))
S("AutTiedBTK", pct(B["tied_encoder_fires_full"])); S("AutTiedCoDI", pct(C["tied_encoder_fires_full"]))
S("AutChanceBTK", pct(B["chance_explained"])); S("AutChanceCoDI", pct(C["chance_explained"]))
S("AutPfsBTK", f(B["p_full_given_silent"])); S("AutPfsNullBTK", f(B["p_full_given_silent_null"]))
S("AutPfsCoDI", f(C["p_full_given_silent"])); S("AutPfsNullCoDI", f(C["p_full_given_silent_null"]))
S("AutAppFull", f(B["app_full_mean"], 2)); S("AutAppNone", f(B["app_none_mean"], 2))
S("AutPreThr", f(B["main_pre_over_thr_full_median"], 2)); S("AutSubThr", pct(B["frac_main_subthreshold_positive_full"]))
S("AutRank", f"{B['main_rank_full_median']:.0f}")
S("AutCwpBTK", f(B["cos_wabs_probe_full_mean"])); S("AutCwpCoDI", f(C["cos_wabs_probe_full_mean"]))
S("AutCmpBTK", f(B["cos_wmain_probe_full_mean"], 2))
S("AutProbeSd", f(B["probe_cos_sd_over_latents"], 4)); S("AutProbeGeTau", pct(B["probe_cos_frac_ge_tau"]))
S("AutMultiBTK", pct(B["multi_main_full_rate"])); S("AutSingleBTK", pct(B["single_main_full_rate"]))
S("AutMultiCoDI", pct(C["multi_main_full_rate"])); S("AutSingleCoDI", pct(C["single_main_full_rate"]))
rij = V["pythia_rij"]["pooled"]
S("RijFullMedBTK", f(rij["BatchTopK"]["full|r_pile_inference"]["median"])); S("RijPartMedBTK", f(rij["BatchTopK"]["partial|r_pile_inference"]["median"]))
S("RijFullNBTK", I(rij["BatchTopK"]["full|r_pile_inference"]["n"])); S("RijPartNBTK", I(rij["BatchTopK"]["partial|r_pile_inference"]["n"]))
S("RijFullMedCoDI", f(rij["CoDI"]["full|r_pile_inference"]["median"])); S("RijPartMedCoDI", f(rij["CoDI"]["partial|r_pile_inference"]["median"]))
S("RijFullLowBTK", pct(rij["BatchTopK"]["full|r_pile_inference"]["frac_below_0p05"]))
il = V["prop1_illustration"]
S("PropGateSevenSixEight", f"{il['d768_k40_cosgate_pass_prob']:.5f}"); S("PropGateGemma", f"{il['d2304_k40_cosgate_pass_prob']:.4f}")
S("PropIsoSd", f(il["isotropic_sd_d768"], 4)); S("PropIsoGeTau", pct(il["isotropic_frac_ge_tau_d768"]))
S("PropNullWeak", pct(il["d768_k40_equal_f_app_full_mean"]["p_null_full"])); S("PropNullStrong", pct(il["d768_k40_equal_f_app_none_mean"]["p_null_full"], 2))
S("PropFmed", f(il["d768_k40_equal_f_app_full_mean"]["f"], 2))
A = V["expA"]; s1 = A["surgery1"]; c1 = A["surgery1_contrasts"]; s2 = A["surgery2"]; c2 = A["surgery2_contrasts"]
S("ExpASeeds", str(A["n_seeds"]))
H = "absorption@hungarian"
for v, tag in [("sham", "Sham"), ("latent", "Lat"), ("gt", "GT"), ("wrongparent", "Wrong"), ("randmatched", "Rand")]:
    for st, stg in [("immediate", "Imm"), ("adapted_enc", "Enc"), ("adapted_joint", "Joint")]:
        S(f"SA{tag}{stg}", f(s1[v][st][H]["mean"]))
for key, tag in [("latent_minus_sham", "LatSham"), ("gt_minus_sham", "GTSham"), ("wrongparent_minus_sham", "WrongSham"),
                 ("randmatched_minus_sham", "RandSham"), ("latent_minus_wrongparent", "LatWrong"), ("latent_minus_randmatched", "LatRand")]:
    for st, stg in [("immediate", "Imm"), ("adapted_enc", "Enc"), ("adapted_joint", "Joint")]:
        k = f"{key}_{st}"
        if k in c1:
            e = c1[k][H]
            S(f"SC{tag}{stg}", f"{e['diff']:+.3f}"); S(f"SC{tag}{stg}CI", ci(e["ci"])); S(f"SC{tag}{stg}P", pv(e["p_wilcoxon"]))
            S(f"SC{tag}{stg}Frac", f"{round(e['frac_a_lower'] * A['n_seeds'])}/{A['n_seeds']}")
            ef = c1[k]["fvu"]; S(f"SC{tag}{stg}Fvu", f"{ef['diff']:+.4f}"); S(f"SC{tag}{stg}FvuP", pv(ef["p_wilcoxon"]))
cm = A["surgery1_control_cos_match"]
S("SCosLat", f(cm["wrongparent"][0])); S("SCosWrong", f(cm["wrongparent"][1])); S("SCosRand", f(cm["randmatched"][1]))
for v, tag in [("latent", "Lat"), ("wrongparent", "Wrong"), ("random", "Rand")]:
    S(f"SD{tag}Zero", f(s2[v]["0.0"]["adapted_enc"][H]["mean"])); S(f"SD{tag}Max", f(s2[v]["0.7"]["adapted_enc"][H]["mean"]))
    S(f"SD{tag}MaxCI", ci(s2[v]["0.7"]["adapted_enc"][H]["ci"]))
    S(f"SD{tag}Fold", f"{s2[v]['fold_0_to_0.7_adapted_enc_hungarian']:.1f}")
    S(f"SD{tag}Rho", f(s2[v]["spearman_hungarian"]["mean"], 2)); S(f"SD{tag}RhoPos", f"{round(s2[v]['spearman_hungarian']['frac_positive'] * A['n_seeds'])}/{A['n_seeds']}")
    S(f"SD{tag}MaxImm", f(s2[v]["0.7"]["immediate"][H]["mean"]))
for k, tag in [("latent_minus_wrongparent_alpha0.7_adapted_enc", "LatWrong"), ("latent_minus_random_alpha0.7_adapted_enc", "LatRand")]:
    e = c2[k][H]; S(f"SDC{tag}", f"{e['diff']:+.3f}"); S(f"SDC{tag}CI", ci(e["ci"])); S(f"SDC{tag}P", pv(e["p_wilcoxon"]))
S("SDCollMean", f"{A['surgery2_skipped_collisions_mean']:.1f}"); S("SDEdits", str(A["surgery2_edits_per_seed"][0]))
S("SDEditsMin", str(min(A["surgery2_edits_per_seed"]))); S("SDEditsMax", str(max(A["surgery2_edits_per_seed"])))
P = V["p1"]; pc = P["conditions"]
S("POneSeeds", str(len(P["config"]["seeds"]))); S("POneRecMin", pct(P["recovery_seedmean_min"])); S("POneRecPooledMin", pct(P["recovery_pooled_min"]))
S("POneXtalkMax", pct(P["max_crosstalk_max"], 2)); S("POneNtotal", I(P["n_full_evaluable_total"]))
S("POnePrompts", I(P["config"]["prompts_per_family"] * P["config"]["families"]))
for kind, kt in [("threshold", "Thr"), ("topk", "Topk")]:
    for cnd in ["C1", "C2", "C3"]:
        e = pc[f"{kind}/{cnd}"]
        cn = {"C1": "COne", "C2": "CTwo", "C3": "CThree"}[cnd]
        S(f"POne{kt}{cn}N", I(e["n_full_total"])); S(f"POne{kt}{cn}Rec", pct(e["recovery"]["mean"])); S(f"POne{kt}{cn}RecCI", cip(e["recovery"]["ci"]))
        S(f"POne{kt}{cn}Xt", pct(e["max_crosstalk"], 2)); S(f"POne{kt}{cn}GTacc", pct(e["gt_accuracy_pooled"]))
def p2macros(pref, blk):
    S(f"{pref}N", str(blk["n_checkpoints"])); S(f"{pref}Nfull", I(blk["total_full_prompts"]))
    S(f"{pref}MaxRestFull", pct(blk["max_rest_full"], 2)); S(f"{pref}MaxCOne", pct(blk["max_share_C1"]))
    _am = max(blk["rows"].values(), key=lambda r: r["share_C1"])  # SAE with the largest C1 share (R_abs or R_perp)
    S(f"{pref}MaxCOneRabs", pct(_am["rest_full"], 2)); S(f"{pref}MaxCOneRrandPerp", pct(_am["restR_orth"], 2))
    S(f"{pref}MaxCOneN", I(_am["n_full"])); S(f"{pref}MaxCOneChance", pct(_am["chance_explained_capped"], 0))
    for i in (1, 2, 3):
        S(f"{pref}PoolC{'One Two Three'.split()[i - 1]}", pct(blk[f"pooled_share_C{i}"]))
    S(f"{pref}PoolRestFull", pct(blk["pooled_rest_full"], 2))
    for ar, t in blk["trend"].items():
        a = re.sub(r"[^A-Za-z]", "", ar)
        S(f"{pref}Fold{a}", f"{t['full_fold_smallest_to_largest']:.2f}" if pref == "Gm" else f"{t['full_fold_smallest_to_largest']:.1f}")
        S(f"{pref}FullLo{a}", f(t["full_absorption"]["values"][0])); S(f"{pref}FullHi{a}", f(t["full_absorption"]["values"][-1]))
        S(f"{pref}ChanceLo{a}", pct(t["chance_explained_capped"]["values"][0], 0)); S(f"{pref}ChanceHi{a}", pct(t["chance_explained_capped"]["values"][-1], 0))
        S(f"{pref}SplitHi{a}", f(t["mean_split"]["values"][-1], 2)); S(f"{pref}SplitLo{a}", f(t["mean_split"]["values"][0], 2))
    for k, kt in [("full_absorption", "Full"), ("share_C1", "COne"), ("rest_full", "RestFull"), ("chance_explained_capped", "Chance"),
                  ("abs_rate_C2", "RateCTwo"), ("abs_rate_C3", "RateCThree"), ("share_C2", "CTwo"), ("share_C3", "CThree")]:
        e = blk["pooled_trend"][k]
        S(f"{pref}Tr{kt}Rho", f"{e['rho']:+.2f}"); S(f"{pref}Tr{kt}P", pv(e["p_two_sided"]) if e["p_two_sided"] > 0 else "<10^{-4}")
    ss = blk["split_strat_pooled"]
    S(f"{pref}SplitOne", f(ss["full_split1"])); S(f"{pref}SplitGt", f(ss["full_split_gt1"])); S(f"{pref}SplitNck", str(ss["n_ckpt_with_split_gt1"]))
    S(f"{pref}SplitLower", str(ss["n_ckpt_split_gt1_lower"]))
    allr = list(blk["rows"].values())
    ce = [r["chance_explained_capped"] for r in allr]; S(f"{pref}ChanceMin", pct(min(ce), 0)); S(f"{pref}ChanceMax", pct(max(ce), 0))
    c2s = [r["share_C2"] for r in allr]; S(f"{pref}CTwoMin", pct(min(c2s), 0)); S(f"{pref}CTwoMax", pct(max(c2s), 0))
    pf = [r["probe_fires"] for r in allr]; S(f"{pref}ProbeMin", pct(min(pf), 0)); S(f"{pref}ProbeMax", pct(max(pf), 0))
    nonm = [r["full_absorption"] for r in allr if r["arch"] != "MatryoshkaBatchTopK" and r["width"] == max(x["width"] for x in allr)]
    S(f"{pref}WideNonMatMin", f(min(nonm))); S(f"{pref}WideNonMatMax", f(max(nonm)))
    mat = [r["full_absorption"] for r in allr if r["arch"] == "MatryoshkaBatchTopK"]
    S(f"{pref}MatMin", f(min(mat))); S(f"{pref}MatMax", f(max(mat)))
    l0 = [r["l0"] for r in allr]; S(f"{pref}LzeroMin", f(min(l0), 1)); S(f"{pref}LzeroMax", f(max(l0), 1))
    fve = [r["fve"] for r in allr]; S(f"{pref}FveMin", f(min(fve))); S(f"{pref}FveMax", f(max(fve)))
    return allr
PR = p2macros("Py", V["p2_pythia"]); GR = p2macros("Gm", V["p2_gemma"])
ag = V["p2_pythia"]["agreement_official"]
S("AgrN", str(ag["n"])); S("AgrFullR", f(ag["full_pearson"])); S("AgrFullRho", f(ag["full_spearman"])); S("AgrFullMad", f(ag["full_mean_abs_diff"]))
S("AgrFracR", f(ag["frac_pearson"])); S("AgrFracMad", f(ag["frac_mean_abs_diff"]))
S("PyFoldMin", f"{min(t['full_fold_smallest_to_largest'] for a, t in V['p2_pythia']['trend'].items() if a != 'MatryoshkaBatchTopK'):.1f}")
S("PyFoldMax", f"{max(t['full_fold_smallest_to_largest'] for a, t in V['p2_pythia']['trend'].items() if a != 'MatryoshkaBatchTopK'):.1f}")
S("GmFoldMin", f"{min(t['full_fold_smallest_to_largest'] for a, t in V['p2_gemma']['trend'].items() if a != 'MatryoshkaBatchTopK'):.2f}")
S("GmFoldMax", f"{max(t['full_fold_smallest_to_largest'] for a, t in V['p2_gemma']['trend'].items() if a != 'MatryoshkaBatchTopK'):.2f}")
gl = [r for r in GR if r.get("official_l0")]
S("GmOffLzeroMad", f(np.mean([abs(r["l0"] - r["official_l0"]) for r in gl]), 2)); S("GmOffFveGapMin", f(min(r["official_fve"] - r["fve"] for r in gl)))
S("GmOffFveGapMax", f(max(r["official_fve"] - r["fve"] for r in gl))); S("GmOffN", str(len(gl)))
gm = V["p2_gemma"]["setup"]["meta"]
S("GmTrainWords", I(gm["n_train_words"])); S("GmTestWords", I(gm["n_test_words"])); S("GmAbsPrompts", I(gm["n_absorption_prompts"]))
S("GmVocab", I(gm["vocab"]))
allrows = PR + GR
S("AllMaxRestFull", pct(max(r["rest_full"] for r in allrows), 2)); S("AllNck", str(len(allrows)))
S("AllNfull", I(sum(r["n_full"] for r in allrows)))
S("RunPyMin", f"{V['p2_pythia']['runtime_seconds_total'] / 60:.0f}"); S("RunGmMin", f"{V['p2_gemma']['runtime_seconds_total'] / 60:.0f}")
S("RunPOneMin", f"{V['p1']['runtime_seconds'] / 60:.1f}"); S("RunExpAMin", f"{V['expA']['runtime_seconds'] / 60:.1f}")
S("AllMaxRestR", pct(max(r["restR_orth"] for r in allrows), 1))

# ---------------------------------------------------------------- v3 macros
c2a = V["v3_c2"]["aggregate"]
for tg, m in [("Py", "pythia"), ("Gm", "gemma")]:
    a = c2a[m]
    S(f"Cs{tg}Recall", pct(a["C2_fprm_recall_full"]["mean"])); S(f"Cs{tg}RecallCI", cip(a["C2_fprm_recall_full"]["ci95"]))
    S(f"Cs{tg}RecallMin", pct(a["C2_fprm_recall_full"]["min"]))
    S(f"Cs{tg}Silent", pct(a["C2_fprm_recall_silent"]["mean"]))
    S(f"Cs{tg}Wrong", pct(a["wrong_recall_full"]["mean"])); S(f"Cs{tg}WrongCI", cip(a["wrong_recall_full"]["ci95"]))
    S(f"Cs{tg}WrongMax", pct(a["wrong_recall_full"]["max"]))
    S(f"Cs{tg}Cal", pct(a["C2_cal_recall_full"]["mean"]))
    S(f"Cs{tg}FprMain", pct(a["fpr_main"]["mean"], 2)); S(f"Cs{tg}FprCal", pct(a["fpr_probe_cal"]["mean"], 2))
    S(f"Cs{tg}FprRatio", f"{V['v3_c2']['fpr_main_over_fpr_cal'][m]:.1f}")
    S(f"Cs{tg}FOneMain", f(a["f1_main"]["mean"], 2)); S(f"Cs{tg}FOneProbe", f(a["f1_probe_fprm"]["mean"], 2))
    S(f"Cs{tg}TprMain", pct(a["tpr_main"]["mean"])); S(f"Cs{tg}TprProbe", pct(a["tpr_probe_fprm"]["mean"]))
    S(f"Cs{tg}Auroc", f(a["auroc_full"]["mean"], 3))
    S(f"Cs{tg}Pool", pct(a["pooled_C2_fprm_recall_full"])); S(f"Cs{tg}PoolWrong", pct(a["pooled_wrong_recall_full"]))
    S(f"Cs{tg}Nck", str(a["n_checkpoints"])); S(f"Cs{tg}Nfull", I(a["n_full_total"]))
S("CsNck", str(c2a["all"]["n_checkpoints"])); S("CsNfull", I(c2a["all"]["n_full_total"])); S("CsGtWrong", str(c2a["all"]["n_ckpt_fprm_recall_gt_wrong"]))
S("CsFprExcess", f(c2a["all"]["max_fpr_excess"]["max"], 1))

se = V["v3_semantic"]; sa = se["aggregate"]; sd = se["data"]
S("SmNcats", str(sd["pythia"]["n_cats"])); S("SmNwords", I(sd["pythia"]["n_words"])); S("SmNtest", I(sd["pythia"]["n_test_words"]))
S("SmNtemplates", str(len(sd["pythia"]["templates"]))); S("SmNabsPy", I(sd["pythia"]["n_absorption_prompts"])); S("SmNabsGm", I(sd["gemma"]["n_absorption_prompts"]))
for tg, m in [("Py", "pythia"), ("Gm", "gemma")]:
    a = sa[m]; po = a["pooled"]
    S(f"Sm{tg}FOne", f(sd[m]["mean_f1"], 3)); S(f"Sm{tg}Auroc", f(sd[m]["mean_auroc"], 3))
    S(f"Sm{tg}Nck", str(a["n_checkpoints"])); S(f"Sm{tg}Nfull", I(a["n_full_total"]))
    S(f"Sm{tg}Recall", pct(a["C2_fprm_recall_full"]["mean"])); S(f"Sm{tg}RecallCI", cip(a["C2_fprm_recall_full"]["ci95"]))
    S(f"Sm{tg}RecallMin", pct(sd[m]["min_fprm_recall"]))
    S(f"Sm{tg}Wrong", pct(a["wrong_recall_full"]["mean"])); S(f"Sm{tg}WrongCI", cip(a["wrong_recall_full"]["ci95"]))
    S(f"Sm{tg}RestMax", pct(sd[m]["max_rest_full"])); S(f"Sm{tg}RestMean", pct(a["rest_full"]["mean"]))
    S(f"Sm{tg}RestRMax", pct(sd[m]["max_restR_full"]))
    S(f"Sm{tg}COnePool", pct(po["share_C1"])); S(f"Sm{tg}CTwoPool", pct(po["share_C2"])); S(f"Sm{tg}CThreePool", pct(1 - po["share_C1"] - po["share_C2"]))
    S(f"Sm{tg}COneMean", pct(a["share_C1"]["mean"])); S(f"Sm{tg}CTwoMean", pct(a["share_C2"]["mean"])); S(f"Sm{tg}CThreeMean", pct(a["share_C3"]["mean"]))
    S(f"Sm{tg}Chance", pct(a["chance_explained_capped"]["mean"]))
    S(f"Sm{tg}FullMin", pct(a["full_absorption"]["min"])); S(f"Sm{tg}FullMax", pct(a["full_absorption"]["max"]))
    S(f"Sm{tg}FullRho", f(a["spearman_width_full"][0], 2)); S(f"Sm{tg}FullP", pv(a["spearman_width_full"][1]))
    S(f"Sm{tg}FprMain", pct(a["fpr_main"]["mean"]))
    for ar, fo in se["folds"].items():
        mm, arch = ar.split("/")
        if mm == m:
            S(f"Sm{tg}Fold{arch.replace('MatryoshkaBatchTopK', 'Mat')}", f"{fo['fold']:.1f}")
            S(f"Sm{tg}Hi{arch.replace('MatryoshkaBatchTopK', 'Mat')}", pct(fo["hi"]))
            S(f"Sm{tg}Lo{arch.replace('MatryoshkaBatchTopK', 'Mat')}", pct(fo["lo"]))
S("SmPyNfullMin", str(sd["pythia"]["n_full_min"])); S("SmNfull", I(sa["all"]["n_full_total"])); S("SmNck", str(sa["all"]["n_checkpoints"]))
_pc = se["checkpoints"]["pythia"]; _k = max(_pc, key=lambda k: _pc[k]["channels"]["rest_orth"])
S("SmPyCOneMax", pct(_pc[_k]["channels"]["rest_orth"])); S("SmPyCOneMaxN", str(_pc[_k]["channels"]["n_full"]))
S("SmPyCOneMaxCk", {4096: "4k", 16384: "16k", 65536: "65k"}[_pc[_k]["width"]] + " " + {"JumpRelu": "JumpReLU", "MatryoshkaBatchTopK": "Matryoshka", "Standard": "ReLU", "BatchTopK": "BatchTopK"}[_pc[_k]["arch"]])
S("SmGmCOneMax", pct(max(v["channels"]["rest_orth"] for v in se["checkpoints"]["gemma"].values())))

def pts(x): return f"{100 * x:.1f}"
WT = {4096: "Four", 16384: "Six", 65536: "Sixtyfive"}
AL0 = {"JumpRelu": "JumpReLU", "MatryoshkaBatchTopK": "Matryoshka", "Standard": "ReLU", "BatchTopK": "BatchTopK"}
def pursuit_macros(P, pu, fz_widths):
    ps = pu["summary"]; pc_ = pu["config"]
    S(f"{P}Nck", str(ps["n_ckpt_total"])); S(f"{P}NckPy", str(ps["n_ckpt"]["pythia"])); S(f"{P}NckGm", str(ps["n_ckpt"]["gemma"]))
    S(f"{P}Steps", str(pc_["T_STEPS"])); S(f"{P}Tol", pct(pc_["L0_TOL"], 0)); S(f"{P}Ncal", I(pc_["N_CAL"])); S(f"{P}Nfve", I(pc_["N_FVE"]))
    S(f"{P}Ntr", I(pc_["N_TR_RED"])); S(f"{P}Nte", I(pc_["N_TE_RED"]))
    S(f"{P}MaxLzeroErr", pct(ps["max_l0_rel_vs_base_matched"]))
    for md, tg in [("mp_zero", "Mp"), ("semi_fista", "Semi")]:
        for mm, mt in [("all", ""), ("pythia", "Py"), ("gemma", "Gm")]:
            e = ps[f"{md}/{mm}"]
            S(f"{P}{tg}{mt}Min", f"{e['full_ratio']['min']:.2f}"); S(f"{P}{tg}{mt}Max", f"{e['full_ratio']['max']:.2f}"); S(f"{P}{tg}{mt}Med", f"{e['full_ratio']['median']:.2f}")
            S(f"{P}{tg}{mt}AbsMin", f"{e['abs_ratio']['min']:.2f}"); S(f"{P}{tg}{mt}AbsMax", f"{e['abs_ratio']['max']:.2f}")
            S(f"{P}{tg}{mt}DfveWorst", pts(-e["dfve"]["min"])); S(f"{P}{tg}{mt}DfveBest", pts(-e["dfve"]["max"]))
            S(f"{P}{tg}{mt}RestMax", pct(e["restore"]["max"])); S(f"{P}{tg}{mt}RestMed", pct(e["restore"]["median"]))
            S(f"{P}{tg}{mt}Up", str(e["n_full_up"])); S(f"{P}{tg}{mt}RedUp", str(e["n_red_full_up"]))
            S(f"{P}{tg}{mt}RedMin", f"{e['red_full_ratio']['min']:.2f}"); S(f"{P}{tg}{mt}RedMax", f"{e['red_full_ratio']['max']:.2f}")
            if P != "Pu":
                for w in fz_widths:
                    k = f"{md}/{mm}/{w}"
                    if k not in ps: continue
                    ew = ps[k]; wt = WT[w]
                    S(f"{P}{tg}{mt}{wt}Min", f"{ew['full_ratio']['min']:.2f}"); S(f"{P}{tg}{mt}{wt}Max", f"{ew['full_ratio']['max']:.2f}")
                    S(f"{P}{tg}{mt}{wt}RestMin", pct(ew["restore"]["min"])); S(f"{P}{tg}{mt}{wt}RestMax", pct(ew["restore"]["max"]))
                    S(f"{P}{tg}{mt}{wt}DfveWorst", pts(-ew["dfve"]["min"])); S(f"{P}{tg}{mt}{wt}DfveBest", pts(-ew["dfve"]["max"]))
                    S(f"{P}{tg}{mt}{wt}Up", str(ew["n_full_up"])); S(f"{P}{tg}{mt}{wt}N", str(ew["full_ratio"]["n"]))
    S(f"{P}MpDfveMax", f"{100 * ps['mp_zero/all']['dfve']['max']:+.1f}"); S(f"{P}MpDfveMin", f"{100 * ps['mp_zero/all']['dfve']['min']:+.1f}")
    for w in fz_widths:
        wt = WT[w]; e = ps[f"fista_zero_ok/{w}"]
        S(f"{P}Fz{wt}Min", f"{e['full_ratio']['min']:.2f}"); S(f"{P}Fz{wt}Max", f"{e['full_ratio']['max']:.2f}")
        S(f"{P}Fz{wt}DfveWorst", pts(-e["dfve"]["min"])); S(f"{P}Fz{wt}DfveBest", pts(-e["dfve"]["max"]))
        S(f"{P}Fz{wt}RestMax", pct(e["restore"]["max"]))
        S(f"{P}Fz{wt}LzMin", f"{e['l0_abs_prompts_ratio']['min']:.2f}"); S(f"{P}Fz{wt}LzMax", f"{e['l0_abs_prompts_ratio']['max']:.2f}")
    S(f"{P}FzNok", str(ps["fista_zero_ok/all"]["full_ratio"]["n"])); S(f"{P}FzRestMax", pct(ps["fista_zero_ok/all"]["restore"]["max"]))
    S(f"{P}FzFailRel", pct(ps["fista_zero_l0_failed_rel"][0]))
    S(f"{P}MaxRestAll", pct(ps["max_restore_all_modes"])); S(f"{P}MaxRestPy", pct(ps["max_restore_pythia_all_modes"]))
    _gmm = pu["rows"]["gemma/16384/MatryoshkaBatchTopK/semi_fista"]
    S(f"{P}GmMatNfull", I(_gmm["n_base_full"]))


pursuit_macros("Pu", V["v3_pursuit"], [4096, 16384])
# ---------------------------------------------------------------- v4 macros
pc4 = V["v4_pursuit"]
pursuit_macros("Pc", pc4, [4096, 16384, 65536])
_sm = pc4["summary"]["semi_fista_max_restore_ckpt"]
S("PcSemiRestMaxCk", f"{'Gemma' if _sm['model'] == 'gemma' else 'Pythia'} { {4096: '4k', 16384: '16k', 65536: '65k'}[_sm['width']] } {AL0[_sm['arch']]}")
S("PcSemiRestMaxN", I(_sm["n_base_full"]))
S("PcNckSixtyfive", str(pc4["summary"]["n_ckpt_by_width"]["65536"]))
S("PcNckPyNew", str(pc4["summary"]["n_ckpt"]["pythia"] - V["v3_pursuit"]["summary"]["n_ckpt"]["pythia"]))
S("PcNckGmNew", str(pc4["summary"]["n_ckpt"]["gemma"] - V["v3_pursuit"]["summary"]["n_ckpt"]["gemma"]))

ml = V["v4_multilayer"]; mp_ = ml["pooled"]; mrg = ml["range"]
LT = {"5": "Five", "12": "Twelve", "20": "Twenty"}
S("MlNsae", str(mp_["n_saes"])); S("MlNfull", I(mp_["n_full_total"]))
for L, lt in LT.items():
    for w, wt in [("16384", "S"), ("65536", "L")]:
        r = ml["rows"][f"L{L}/{w}/JumpRelu"]
        S(f"MlFull{lt}{wt}", pct(r["full_absorption"])); S(f"MlRecall{lt}{wt}", pct(r["C2_fprm_recall_full"])); S(f"MlWrong{lt}{wt}", pct(r["wrong_recall_full"]))
    S(f"MlFold{lt}", f"{ml['fold_16k_to_65k'][L]:.2f}"); S(f"MlPrompts{lt}", I(ml["data"][L]["n_absorption_prompts"]))
S("MlRestPool", pct(mp_["rest_full"], 2)); S("MlRestMin", pct(mrg["rest_full"]["min"], 2)); S("MlRestMax", pct(mrg["rest_full"]["max"], 2))
S("MlCOnePool", pct(mp_["share_C1"], 2)); S("MlCOneMax", pct(mrg["share_C1"]["max"], 2))
S("MlCTwoPool", pct(mp_["share_C2"])); S("MlCThreePool", pct(mp_["share_C3"]))
S("MlCTwoMin", pct(mrg["share_C2"]["min"])); S("MlCTwoMax", pct(mrg["share_C2"]["max"]))
S("MlRecallPool", pct(mp_["C2_fprm_recall_full"])); S("MlRecallMin", pct(mrg["C2_fprm_recall_full"]["min"])); S("MlRecallMax", pct(mrg["C2_fprm_recall_full"]["max"]))
S("MlWrongPool", pct(mp_["wrong_recall_full"], 2)); S("MlWrongMin", pct(mrg["wrong_recall_full"]["min"])); S("MlWrongMax", pct(mrg["wrong_recall_full"]["max"]))
S("MlSel", f"{mp_['selectivity_C2_over_wrong']:.0f}"); S("MlSelMin", f"{ml['min_C2_over_wrong_per_sae']:.0f}"); S("MlNgtWrong", str(ml["n_sae_C2_gt_wrong"]))
S("MlChanceMin", pct(mrg["chance_explained"]["min"])); S("MlChanceMax", pct(mrg["chance_explained"]["max"]))
S("MlLzeroMin", f"{mrg['l0']['min']:.1f}"); S("MlLzeroMax", f"{mrg['l0']['max']:.1f}")
S("MlFveMin", f(mrg["fve"]["min"])); S("MlFveMax", f(mrg["fve"]["max"]))
S("MlNfullMin", I(mrg["n_full"]["min"])); S("MlNfullMax", I(mrg["n_full"]["max"]))
S("MlFOneMin", f(mrg["f1_main"]["min"], 2)); S("MlFOneMax", f(mrg["f1_main"]["max"], 2))

ra = V["v4_realign"]; rs_ = ra["summary"]
def P1(x): return f"{100 * x:.1f}"          # percentage points / percent number without the % sign
S("RaNck", str(len({(r["model"], r["ckpt"]) for r in ra["rows"].values()})))
S("RaNnonmat", str(rs_["refit/0.5/nonmat"]["restore_fixed"]["n"]))
S("RaGeoAllMin", f(rs_["geometry"]["median_cos_e_w_all"]["min"], 2)); S("RaGeoAllMax", f(rs_["geometry"]["median_cos_e_w_all"]["max"], 2))
S("RaGeoMainsMin", f(rs_["geometry"]["median_cos_e_w_mains"]["min"], 2)); S("RaGeoMainsMax", f(rs_["geometry"]["median_cos_e_w_mains"]["max"], 2))
b_ = rs_["refit/both/nonmat"]
S("RaRestMin", pct(b_["restore_fixed"]["min"])); S("RaRestMax", pct(b_["restore_fixed"]["max"])); S("RaRestMed", pct(b_["restore_fixed"]["median"]))
S("RaRestRedMin", pct(b_["restore_red"]["min"])); S("RaRestRedMax", pct(b_["restore_red"]["max"]))
S("RaDfullMin", P1(-b_["d_fixed_full_vs_orig"]["max"])); S("RaDfullMax", P1(-b_["d_fixed_full_vs_orig"]["min"]))
S("RaLzeroDropMin", f"{b_['l0_drop']['min']:.1f}"); S("RaLzeroDropMax", f"{b_['l0_drop']['max']:.1f}")
S("RaLzeroMin", f"{b_['l0']['min']:.1f}"); S("RaLzeroMax", f"{b_['l0']['max']:.1f}")
for beta, bt in [("0.5", "Half"), ("1.0", "One")]:
    e = rs_[f"refit/{beta}/nonmat"]; e6 = rs_[f"refit/{beta}/nonmat65"]; em = rs_[f"refit/{beta}/mat"]; er = rs_[f"raw/{beta}/nonmat"]
    S(f"RaRest{bt}Min", pct(e["restore_fixed"]["min"])); S(f"RaRest{bt}Max", pct(e["restore_fixed"]["max"]))
    S(f"RaPersist{bt}Min", pct(e["persist"]["min"])); S(f"RaPersist{bt}Max", pct(e["persist"]["max"]))
    S(f"RaDfve{bt}Min", P1(-e["d_fve_vs_orig"]["max"])); S(f"RaDfve{bt}Max", P1(-e["d_fve_vs_orig"]["min"]))
    S(f"RaDfve{bt}SixMin", P1(-e6["d_fve_vs_orig"]["max"])); S(f"RaDfve{bt}SixMax", P1(-e6["d_fve_vs_orig"]["min"]))
    S(f"RaFOne{bt}SixMin", f"{100 * e6['d_fixed_f1_vs_orig']['min']:+.1f}"); S(f"RaFOne{bt}SixMax", f"{100 * e6['d_fixed_f1_vs_orig']['max']:+.1f}")
    S(f"RaDfull{bt}Min", P1(-e["d_fixed_full_vs_orig"]["max"])); S(f"RaDfull{bt}Max", P1(-e["d_fixed_full_vs_orig"]["min"]))
    S(f"RaRelDrop{bt}Min", pct(e["rel_full_drop"]["min"])); S(f"RaRelDrop{bt}Max", pct(e["rel_full_drop"]["max"]))
    S(f"RaFullDown{bt}", str(e["n_full_down"])); S(f"RaRedDown{bt}", str(e["n_red_full_down"])); S(f"RaFOneUp{bt}", str(e["n_f1_up"]))
    S(f"RaMatDfull{bt}Max", f"{100 * em['d_fixed_full_vs_orig']['max']:+.1f}"); S(f"RaMatNup{bt}", str(em["n_full_up"]))
    S(f"RaRawRest{bt}Min", pct(er["restore_fixed"]["min"])); S(f"RaRawRest{bt}Max", pct(er["restore_fixed"]["max"]))
    S(f"RaRawDfve{bt}Min", P1(-er["d_fve_vs_orig"]["max"])); S(f"RaRawDfve{bt}Max", P1(-er["d_fve_vs_orig"]["min"]))
S("RaFOneNonmatMin", f"{100 * min(rs_['refit/0.5/nonmat']['d_fixed_f1_vs_orig']['min'], rs_['refit/1.0/nonmat']['d_fixed_f1_vs_orig']['min']):+.1f}")
S("RaMatFOneMin", f"{100 * min(rs_['refit/0.5/mat']['d_fixed_f1_vs_orig']['min'], rs_['refit/1.0/mat']['d_fixed_f1_vs_orig']['min']):+.1f}")
S("RaMatFOneMax", f"{100 * max(rs_['refit/0.5/mat']['d_fixed_f1_vs_orig']['max'], rs_['refit/1.0/mat']['d_fixed_f1_vs_orig']['max']):+.1f}")
b6 = rs_["refit/both/nonmat65"]
S("RaFOneSixMin", f"{100 * b6['d_fixed_f1_vs_orig']['min']:+.1f}"); S("RaFOneSixMax", f"{100 * b6['d_fixed_f1_vs_orig']['max']:+.1f}")
S("RaRestSixMin", pct(b6["restore_fixed"]["min"])); S("RaRestSixMax", pct(b6["restore_fixed"]["max"]))
vp = rs_["vs_pursuit65"]
S("RaRatioSemiMin", f"{vp['ratio_semi']['min']:.1f}"); S("RaRatioSemiMax", f"{vp['ratio_semi']['max']:.0f}")
S("RaRatioMpMin", f"{vp['ratio_mp']['min']:.1f}"); S("RaRatioMpMax", f"{vp['ratio_mp']['max']:.0f}")
mf = rs_["raw_min_fve"]
S("RaRawMinFve", f"{mf['fve']:.2f}".replace("-", "$-$")); S("RaRawMinFveCk", f"{'Gemma' if mf['model'] == 'gemma' else 'Pythia'} { {4096: '4k', 16384: '16k', 65536: '65k'}[int(mf['ckpt'].split('/')[0])] } {AL0[mf['ckpt'].split('/')[1]]}")
S("RaRawMinFveBeta", f"{mf['beta']:.2f}")
S("RaRawDfveAllMin", P1(-rs_["raw/nonmat/all_beta"]["d_fve_vs_orig"]["max"])); S("RaRawDfveAllMax", P1(-rs_["raw/nonmat/all_beta"]["d_fve_vs_orig"]["min"]))
S("RaRefitZeroDfveMin", P1(rs_["refit0_dfve"]["min"])); S("RaRefitZeroDfveMax", P1(rs_["refit0_dfve"]["max"]))
S("RaRefitZeroDfullMin", f"{100 * rs_['refit0_nonmat_dfull']['min']:+.1f}"); S("RaRefitZeroDfullMax", f"{100 * rs_['refit0_nonmat_dfull']['max']:+.1f}")
S("RaRefitZeroNmDfveMin", P1(rs_["refit0_nonmat_dfve"]["min"])); S("RaRefitZeroNmDfveMax", P1(rs_["refit0_nonmat_dfve"]["max"]))
rc_ = ra["config"]
S("RaNstat", I(rc_["N_STAT"])); S("RaNcal", I(rc_["N_CAL"])); S("RaNfve", I(rc_["N_FVE"])); S("RaNnlsSteps", str(rc_["NNLS_STEPS"]))
S("RaStdLzeroMin", f"{rs_['standard_l0']['min']:.1f}"); S("RaStdLzeroMax", f"{rs_['standard_l0']['max']:.1f}")
S("RaStdBaseLzeroMin", f"{rs_['standard_base_l0']['min']:.1f}"); S("RaStdBaseLzeroMax", f"{rs_['standard_base_l0']['max']:.1f}")
sx = ra["semantic"]["summary"]
S("RsNck", str(sx["n_ckpt"]))
for m, mt in [("pythia", "Py"), ("gemma", "Gm")]:
    e = sx[m]
    S(f"Rs{mt}RestMin", pct(e["restore"]["min"])); S(f"Rs{mt}RestMax", pct(e["restore"]["max"]))
    S(f"Rs{mt}PersistMin", pct(e["persist"]["min"])); S(f"Rs{mt}PersistMax", pct(e["persist"]["max"]))
    S(f"Rs{mt}DfullNonmatMin", P1(e["nonmat"]["d_full"]["min"])); S(f"Rs{mt}DfullNonmatMax", P1(e["nonmat"]["d_full"]["max"]))
    S(f"Rs{mt}DfullMatMax", P1(e["mat"]["d_full"]["max"]))
    S(f"Rs{mt}Nup", str(e["n_full_up"])); S(f"Rs{mt}N", str(e["n"]))
S("RsNup", str(sx["pythia"]["n_full_up"] + sx["gemma"]["n_full_up"])); S("RsN", str(sx["pythia"]["n"] + sx["gemma"]["n"]))
S("RsGmFveMin", f"{sx['gemma']['nonmat']['fve']['min']:.2f}".replace("-", "$-$"))
S("AllNckVFour", str(len(V["p2_pythia"]["rows"]) + len(V["p2_gemma"]["rows"]) + ml["pooled"]["n_saes"]))

# ---------------------------------------------------------------- v5 macros (semantic NNLS refit + paired bootstrap CIs)
s5 = V["v5_semantic_refit"]["summary"]; bs = V["v5_bootstrap"]; ev5 = V["v5_letter_events"]
def pp(x, d=1): return f"{100 * x:.{d}f}"
def ppci(c, d=1): return f"[{100 * c[0]:.{d}f}, {100 * c[1]:.{d}f}]".replace("-", "$-$")
def sgn(x, d=1): return f"{100 * x:+.{d}f}".replace("-", "$-$")
S("SrNck", str(s5["n_ckpt"]))
S("SrRefitFveMin", f(s5["refit"]["fve"]["min"])); S("SrRefitFveMax", f(s5["refit"]["fve"]["max"]))
S("SrRawFveMin", f"{s5['raw']['fve']['min']:.2f}".replace("-", "$-$"))
S("SrGmRestMin", pct(s5["refit"]["gemma"]["restore"]["min"])); S("SrGmRestMax", pct(s5["refit"]["gemma"]["restore"]["max"]))
S("SrPyRestMin", pct(s5["refit"]["pythia"]["restore"]["min"])); S("SrPyRestMax", pct(s5["refit"]["pythia"]["restore"]["max"]))
S("SrMatRestMax", pct(s5["refit"]["mat"]["restore"]["max"]))
S("SrGmDfullMin", sgn(s5["refit"]["gemma"]["d_full"]["min"])); S("SrGmDfullMax", sgn(s5["refit"]["gemma"]["d_full"]["max"]))
S("SrPyDfullMin", sgn(s5["refit"]["pythia"]["d_full"]["min"])); S("SrPyDfullMax", sgn(s5["refit"]["pythia"]["d_full"]["max"]))
S("SrNup", str(s5["refit"]["n_full_up"])); S("SrN", str(s5["refit"]["n"]))
S("SrGmDfveMin", pp(-s5["refit"]["gemma"]["d_fve"]["max"])); S("SrGmDfveMax", pp(-s5["refit"]["gemma"]["d_fve"]["min"]))
S("SrPyDfveMin", pp(-s5["refit"]["pythia"]["d_fve"]["max"])); S("SrPyDfveMax", pp(-s5["refit"]["pythia"]["d_fve"]["min"]))
sp_ = bs["semantic_refit_pooled"]
for b, tg in (("0.5", "Half"), ("1.0", "One")):
    q = sp_[f"nonmatryoshka/refit/beta{b}"]
    S(f"BsSem{tg}Dfull", sgn(q["delta_full"]["point"])); S(f"BsSem{tg}DfullCI", ppci(q["delta_full"]["ci95"]))
    S(f"BsSem{tg}Rest", pct(q["restore"]["point"])); S(f"BsSem{tg}RestCI", ppci(q["restore"]["ci95"]))
rp = bs["realign_letter_pooled"]
for b, tg in (("0.5", "Half"), ("1.0", "One")):
    q = rp[f"matched/refit/beta{b}/delta_full"]; z = rp[f"matched/refit/beta{b}/restore"]
    S(f"BsRa{tg}Dfull", sgn(q["point"])); S(f"BsRa{tg}DfullCI", ppci(q["ci95"])); S(f"BsRa{tg}DfullExcl", str(q["n_ckpt_ci_excludes_zero"]))
    S(f"BsRa{tg}Rest", pct(z["point"])); S(f"BsRa{tg}RestCI", ppci(z["ci95"])); S(f"BsRa{tg}RestExcl", str(z["n_ckpt_ci_excludes_zero"]))
    mq = rp[f"matryoshka/refit/beta{b}/delta_full"]
    S(f"BsMat{tg}Dfull", sgn(mq["point"])); S(f"BsMat{tg}DfullCI", ppci(mq["ci95"]))
    mz = rp[f"matryoshka/refit/beta{b}/restore"]
    S(f"BsMat{tg}Rest", pct(mz["point"])); S(f"BsMat{tg}RestCI", ppci(mz["ci95"]))
S("BsNmatched", str(rp["matched/refit/beta0.5/delta_full"]["n_checkpoints"]))
rl = bs["realign_letter"]
mk_ = [k for k in rl if k.split("/")[2] in ("BatchTopK", "JumpRelu") and "/refit/" in k]
S("BsRaRestCiLoMin", pct(min(rl[k]["restore"]["ci95"][0] for k in mk_)))
S("BsRaDfullCiHiMax", sgn(max(rl[k]["delta_full"]["ci95"][1] for k in mk_)))
S("BsRaNrows", str(len(mk_)))
S("BsRestMatchVFour", str(sum(bool(rl[k].get("restore_matches_v4")) for k in rl)) + "/" + str(sum("restore" in rl[k] for k in rl)))
S("EvReproErr", f"{ev5['max_abs_repro_err']:.0e}" if ev5["max_abs_repro_err"] > 0 else "0")
S("EvNck", str(ev5["n_ckpt"]))
pq = bs["pursuit_65k_pooled"]
S("BsMpDfull", sgn(pq["mp_zero"]["delta_full"]["point"])); S("BsMpDfullCI", ppci(pq["mp_zero"]["delta_full"]["ci95"]))
S("BsMpUp", str(pq["mp_zero"]["n_ckpt_delta_ci_above_zero"])); S("BsPcN", str(pq["mp_zero"]["n_checkpoints"]))
S("BsSemiDfull", sgn(pq["semi_fista"]["delta_full"]["point"])); S("BsSemiDfullCI", ppci(pq["semi_fista"]["delta_full"]["ci95"]))
S("BsSemiDown", str(pq["semi_fista"]["n_ckpt_delta_ci_below_zero"]))
S("BsMpRatioLoMin", f"{pq['mp_zero']['min_ratio_ci_low']:.2f}")
S("BsNboot", I(bs["protocol"]["n_boot"]))


# ---------------------------------------------------------------- v5 final polish macros (probe-selection bias, NNLS fairness)
pb = V["v5_probe_bias"]; ppy, pgm = pb["pythia"]["summary"], pb["gemma"]["summary"]
def spt(x): return f"{100 * x:+.1f}".replace("-", "$-$")
S("PbPyJacMin", f"{ppy['jaccard']['min']:.2f}"); S("PbGmJacMin", f"{pgm['jaccard']['min']:.2f}"); S("PbGmJacMax", f"{pgm['jaccard']['max']:.2f}")
S("PbPyIdent", pct(ppy["identical_frac"], 0)); S("PbGmIdent", pct(pgm["identical_frac"], 0))
S("PbPyDfullMin", spt(ppy["d_full"]["min"])); S("PbPyDfullMax", spt(ppy["d_full"]["max"]))
S("PbGmDfullMin", spt(pgm["d_full"]["min"])); S("PbGmDfullMax", spt(pgm["d_full"]["max"]))
S("PbRestHoMax", pct(max(ppy["rest_ho_max"], pgm["rest_ho_max"]), 2)); S("PbGmRestHoMax", pct(pgm["rest_ho_max"], 2))
S("PbPyCOneHoPool", pct(ppy["c1_ho_pool"])); S("PbPyCOneHoMax", pct(ppy["c1_ho_max"])); S("PbGmCOneHoMax", pct(pgm["c1_ho_max"]))
S("PbPyCTwoHoMin", pct(ppy["c2_ho"]["min"], 0)); S("PbPyCTwoHoMax", pct(ppy["c2_ho"]["max"], 0))
S("PbGmCTwoHoMin", pct(pgm["c2_ho"]["min"], 0)); S("PbGmCTwoHoMax", pct(pgm["c2_ho"]["max"], 0))
S("PbPyRecallIn", pct(ppy["recall_in_mean"])); S("PbPyRecallHo", pct(ppy["recall_ho_mean"]))
S("PbGmRecallIn", pct(pgm["recall_in_mean"])); S("PbGmRecallHo", pct(pgm["recall_ho_mean"]))
S("PbRecallHoMin", pct(min(ppy["recall_ho_min"], pgm["recall_ho_min"])))
S("PbFprExMax", f"{100 * max(ppy['max_fpr_excess_B'], pgm['max_fpr_excess_B']):.1f}")
S("PbReproErr", f"{max(ppy['max_repro_err'], pgm['max_repro_err']):.0e}" if max(ppy["max_repro_err"], pgm["max_repro_err"]) > 0 else "0")
S("PbPyValWords", I(pb["pythia"]["protocol"]["n_val_words"])); S("PbGmValWords", I(pb["gemma"]["protocol"]["n_val_words"]))
gx = pb["gemma_split_seeds_extra"]
S("PbGmSeedShiftMin", spt(gx["seedmean_shift"]["min"])); S("PbGmSeedShiftMax", spt(gx["seedmean_shift"]["max"])); S("PbGmSeedShiftMean", spt(gx["seedmean_shift"]["mean"]))
S("PbGmSeedCTwoMin", pct(gx["c2_ho_all"]["min"], 0)); S("PbGmSeedCTwoMax", pct(gx["c2_ho_all"]["max"], 0))
S("PbGmSeedRestMax", pct(gx["rest_ho_all_max"], 2)); S("PbGmSeedCOneMax", pct(gx["c1_ho_all_max"]))
S("PbGmSeeds", str(pb["gemma_split_seeds"]["n_seeds"])); S("PbGmSeedRange", f"{100 * pb['gemma_split_seeds']['max_range']:.1f}")
nf = V["v5_nnls_fairness"]["summary"]
for b, tg in (("0.0", "Zero"), ("0.5", "Half"), ("1.0", "One")):
    q = nf[f"matched/beta{b}"]
    S(f"NfZeroed{tg}Min", pct(q["frac_support_zeroed_by_nnls"]["min"])); S(f"NfZeroed{tg}Max", pct(q["frac_support_zeroed_by_nnls"]["max"]))
    if b != "0.0":
        S(f"NfDfullRz{tg}Min", f"{-100 * q['d_full_refit_vs_refit0']['max']:.1f}"); S(f"NfDfullRz{tg}Max", f"{-100 * q['d_full_refit_vs_refit0']['min']:.1f}")
S("NfLzeroAll", "all" if all(nf[k]["all_l0_refit_le_l0_orig"] for k in nf) else "not all")
S("NfNrows", str(len(V["v5_nnls_fairness"]["rows"])))

# ---- review macros (prefix Tt): Table 2 at one fixed precision per column, and absorption rates as percentages in Sec. 4
def _rng(vals, d=1): return pct(min(vals), d) + "--" + pct(max(vals), d)
_p2 = {"Py": V["p2_pythia"], "Gm": V["p2_gemma"]}
for tg, blk_ in _p2.items():
    rr = list(blk_["rows"].values())
    S(f"Tt{tg}Rabs", pct(blk_["max_rest_full"], 2)); S(f"Tt{tg}COne", pct(blk_["pooled_share_C1"]))
    S(f"Tt{tg}CTwo", _rng([r["share_C2"] for r in rr])); S(f"Tt{tg}Chance", _rng([r["chance_explained_capped"] for r in rr]))
    S(f"Tt{tg}Recall", pct(c2a["pythia" if tg == "Py" else "gemma"]["C2_fprm_recall_full"]["mean"]))
    S(f"Tt{tg}Wrong", pct(c2a["pythia" if tg == "Py" else "gemma"]["wrong_recall_full"]["mean"]))
_nonm = [r["full_absorption"] for r in V["p2_gemma"]["rows"].values() if r["arch"] != "MatryoshkaBatchTopK" and r["width"] == max(x["width"] for x in V["p2_gemma"]["rows"].values())]
S("TtGmWideNonMat", _rng(_nonm))
S("TtMlRabs", pct(mrg["rest_full"]["max"], 2)); S("TtMlCOne", pct(mp_["share_C1"]))
S("TtMlCTwo", _rng([mrg["share_C2"]["min"], mrg["share_C2"]["max"]])); S("TtMlChance", _rng([mrg["chance_explained"]["min"], mrg["chance_explained"]["max"]]))
S("TtMlRecall", pct(mp_["C2_fprm_recall_full"])); S("TtMlWrong", pct(mp_["wrong_recall_full"]))
for tg, m in [("Py", "pythia"), ("Gm", "gemma")]:
    a_ = sa[m]; po_ = a_["pooled"]
    S(f"TtSm{tg}Rabs", pct(sd[m]["max_rest_full"], 2)); S(f"TtSm{tg}COne", pct(po_["share_C1"])); S(f"TtSm{tg}CTwo", pct(po_["share_C2"]))
    S(f"TtSm{tg}Chance", pct(a_["chance_explained_capped"]["mean"])); S(f"TtSm{tg}Recall", pct(a_["C2_fprm_recall_full"]["mean"])); S(f"TtSm{tg}Wrong", pct(a_["wrong_recall_full"]["mean"]))
for tg_, blk2 in (("Py", V["p2_pythia"]), ("Gm", V["p2_gemma"])):
    _t = blk2["trend"]["MatryoshkaBatchTopK"]["full_absorption"]["values"]
    S(f"Tt{tg_}MatFullMin", pct(min(_t))); S(f"Tt{tg_}MatFullMax", pct(max(_t)))

with open(os.path.join(HERE, "numbers.tex"), "w") as fh:
    for k, v in M.items():
        assert re.fullmatch(r"[A-Za-z]+", k), k
        if "^" in v or "<" in v:
            fh.write("\\newcommand{\\" + k + "}{\\ensuremath{" + v + "}}\n")
        else:
            fh.write("\\newcommand{\\" + k + "}{" + v + "}\n")
json.dump(M, open(os.path.join(HERE, "numbers_macros.json"), "w"), indent=0)

AL = {"Standard": "ReLU", "GatedSAE": "Gated", "TopK": "TopK", "BatchTopK": "BatchTopK", "JumpRelu": "JumpReLU", "MatryoshkaBatchTopK": "Matryoshka"}
ORD = ["Standard", "GatedSAE", "TopK", "BatchTopK", "JumpRelu", "MatryoshkaBatchTopK"]
def wl(w): return {4096: "4k", 16384: "16k", 65536: "65k"}[w]
def p2rows(blk, official):
    out = []
    present = [ar for ar in ORD if any(r["arch"] == ar for r in blk["rows"].values())]
    for ar in present:
        rr = sorted([r for r in blk["rows"].values() if r["arch"] == ar], key=lambda r: r["width"])
        for i, r in enumerate(rr):
            off = f(r["official_full_absorption"]) if official and "official_full_absorption" in r else "--"
            out.append(f"{AL[ar] if i == 0 else ''} & {wl(r['width'])} & {r['l0']:.1f} & {r['fve']:.3f} & {f(r['full_absorption'])} & {off} & {I(r['n_full'])} & "
                       f"{100 * r['share_C1']:.1f} & {100 * r['share_C2']:.1f} & {100 * r['share_C3']:.1f} & {100 * r['rest_full']:.2f} & {100 * r['probe_fires']:.1f} & {100 * r['chance_explained_capped']:.0f} \\\\")
        if ar != present[-1]:
            out.append("\\addlinespace[1pt]")
    return out
T = ["\\begin{tabular}{@{}llrrrrrrrrrrr@{}}", "\\toprule",
     "Arch. & $m$ & $L_0$ & FVE & full abs. & SAEBench & $n_{\\text{full}}$ & C1\\,\\% & C2\\,\\% & C3\\,\\% & $R_{\\text{abs}}$\\,\\% & probe\\,\\% & chance\\,\\% \\\\", "\\midrule",
     "\\multicolumn{13}{@{}l}{\\emph{Pythia-160M-deduped, layer 8 (official SAEBench 0108 release)}}\\\\"]
T += p2rows(V["p2_pythia"], True)
T += ["\\midrule", "\\multicolumn{13}{@{}l}{\\emph{Gemma-2-2B, layer 12 (official SAEBench 0107 release)}}\\\\"]
T += p2rows(V["p2_gemma"], False)
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/p2_main.tex"), "w").write("\n".join(T) + "\n")

rowsA = []
for key, lab in [("latent_minus_sham", "matched latent $-$ sham"), ("gt_minus_sham", "GT parent $-$ sham"),
                 ("wrongparent_minus_sham", "wrong-parent $-$ sham"), ("randmatched_minus_sham", "random $-$ sham"),
                 ("latent_minus_wrongparent", "matched $-$ wrong-parent"), ("latent_minus_randmatched", "matched $-$ random")]:
    cells = []
    for st in ["immediate", "adapted_enc", "adapted_joint"]:
        k = f"{key}_{st}"
        if k in c1:
            e = c1[k][H]
            cells.append(D + f"{e['diff']:+.3f}" + D + " {\\scriptsize " + ci(e["ci"]) + "} & " + D + pv(e["p_wilcoxon"]) + D)
        else:
            cells.append("-- & --")
    rowsA.append(f"{lab} & " + " & ".join(cells) + " \\\\")
TA = ["\\begin{tabular}{@{}lllllll@{}}", "\\toprule",
      " & \\multicolumn{2}{c}{immediate} & \\multicolumn{2}{c}{encoder re-adapted} & \\multicolumn{2}{c}{joint re-adapted}\\\\",
      "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
      "Paired contrast & $\\Delta$ [95\\% CI] & $p$ & $\\Delta$ [95\\% CI] & $p$ & $\\Delta$ [95\\% CI] & $p$ \\\\", "\\midrule"] + rowsA + ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/expA_contrasts.tex"), "w").write("\n".join(TA) + "\n")

TB = ["\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule", "Variant & Stage & abs.\\ (Hungarian) [95\\% CI] & abs.\\ (max-cos) & abs.\\ (fixed) & child F1 & FVU \\\\", "\\midrule"]
VL = {"sham": "sham", "latent": "matched latent", "gt": "GT parent", "wrongparent": "wrong-parent", "randmatched": "random (matched)"}
SL = {"immediate": "immediate", "adapted_enc": "enc.\\ re-adapted", "adapted_joint": "joint re-adapted"}
for v in VL:
    for j, st in enumerate(SL):
        e = s1[v][st]
        TB.append(f"{VL[v] if j == 0 else ''} & {SL[st]} & {e['absorption@hungarian']['mean']:.3f} {ci(e['absorption@hungarian']['ci'])} & {e['absorption@maxcos']['mean']:.3f} & {e['absorption@fixed']['mean']:.3f} & {e['child_f1@hungarian']['mean']:.3f} & {e['fvu']['mean']:.4f} \\\\")
    if v != "randmatched":
        TB.append("\\addlinespace[1pt]")
TB += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/expA_full.tex"), "w").write("\n".join(TB) + "\n")

TC = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule", "Injected direction & $\\alpha=0$ & 0.1 & 0.2 & 0.3 & 0.5 & 0.7 & Spearman $\\rho$ (seeds $>0$) \\\\", "\\midrule"]
for v, lab in [("latent", "matched parent latent"), ("wrongparent", "wrong-parent latent"), ("random", "random direction")]:
    vals = " & ".join(f"{s2[v][a]['adapted_enc'][H]['mean']:.3f}" for a in ["0.0", "0.1", "0.2", "0.3", "0.5", "0.7"])
    TC.append(f"{lab} & {vals} & {s2[v]['spearman_hungarian']['mean']:.2f} ({round(s2[v]['spearman_hungarian']['frac_positive'] * A['n_seeds'])}/{A['n_seeds']}) \\\\")
TC += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/expA_dose.tex"), "w").write("\n".join(TC) + "\n")

TD = ["\\begin{tabular}{@{}llrrrrrr@{}}", "\\toprule", "Firing rule & Planted & $n_{\\text{full}}$ & C1\\,\\% & C2\\,\\% & C3\\,\\% & recovery\\,\\% (seed mean [95\\% CI]) & GT agreement\\,\\% \\\\", "\\midrule"]
for kind, kl in [("threshold", "threshold"), ("topk", "TopK ($k{=}10$)")]:
    for j, cnd in enumerate(["clean", "C1", "C2", "C2clean", "C3"]):
        e = pc[f"{kind}/{cnd}"]
        cl = cnd.replace("C2clean", "C2-clean")
        if e["n_full_total"] == 0:
            TD.append(f"{kl if j == 0 else ''} & {cl} & 0 & \\multicolumn{{5}}{{l}}{{no full-absorption prompts (not evaluable)}} \\\\")
            continue
        d = e["diag_share"]
        TD.append(f"{kl if j == 0 else ''} & {cl} & {I(e['n_full_total'])} & {100 * d['C1']['pooled']:.1f} & {100 * d['C2']['pooled']:.1f} & {100 * d['C3']['pooled']:.1f} & "
                  f"{100 * e['recovery']['mean']:.1f} {cip(e['recovery']['ci'])} & {100 * e['gt_accuracy_pooled']:.1f} \\\\")
    if kind == "threshold":
        TD.append("\\midrule")
TD += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/p1_full.tex"), "w").write("\n".join(TD) + "\n")

TE = ["\\begin{tabular}{@{}llrrrrrrrrr@{}}", "\\toprule",
      "Model / arch. & $m$ & $R_{\\perp}$\\,\\% & $R_{5}$\\,\\% & $R_{\\text{rand}}$\\,\\% & tied\\,\\% & excess & full$|_{|S|=1}$ & full$|_{|S|>1}$ & $|\\cos(w_m,w_a)|$ & $\\cos(w_a,p)$ \\\\", "\\midrule"]
for tag, blk in [("Pythia", V["p2_pythia"]), ("Gemma", V["p2_gemma"])]:
    for ar in ORD:
        rr = sorted([r for r in blk["rows"].values() if r["arch"] == ar], key=lambda r: r["width"])
        for i, r in enumerate(rr):
            sg = f(r["full_split_gt1"]) if r["n_prompts_split_gt1"] else "--"
            TE.append(f"{(tag + ' ' + AL[ar]) if i == 0 else ''} & {wl(r['width'])} & {100 * r['rest_orth']:.1f} & {100 * r['rest5_full']:.1f} & {100 * r['restR_orth']:.1f} & {100 * r['tied_fires']:.1f} & "
                      f"{r['excess_above_chance']:.3f} & {f(r['full_split1'])} & {sg} & {r['abs_cos_main_abs_median']:.3f} & {r['cos_abs_p_median']:.3f} \\\\")
    if tag == "Pythia":
        TE.append("\\midrule")
TE += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/p2_extra.tex"), "w").write("\n".join(TE) + "\n")

TF = ["\\begin{tabular}{@{}lrr@{}}", "\\toprule", "Quantity (Pythia-160M L8, $m{=}2048$, 5 seeds each) & BatchTopK & CoDI \\\\", "\\midrule"]
for lab, k, fmt in [("absorption prompts (total)", "n_prompts_total", "int"), ("full-absorption prompts", "n_full", "int"), ("full-absorption rate", "full_rate", "pct2"),
                    ("$|\\cos(w_{\\text{main}},w_{\\text{abs}})|$ on full events (mean)", "abs_cos_wmain_wabs_full_mean", "f4"),
                    ("$\\cos(w_{\\text{abs}},p)$ on full events (mean)", "cos_wabs_probe_full_mean", "f3"),
                    ("$\\cos(w_{\\text{main}},p)$ on full events (mean)", "cos_wmain_probe_full_mean", "f3"),
                    ("$x\\cdot p$ on full events (mean)", "app_full_mean", "f3"), ("$x\\cdot p$ on non-absorbed prompts (mean)", "app_none_mean", "f3"),
                    ("main pre-activation / threshold on full events (median)", "main_pre_over_thr_full_median", "f3"),
                    ("main latent positive but sub-threshold on full events", "frac_main_subthreshold_positive_full", "pct1"),
                    ("C1: absorber subtraction restores main latent", "absorber_subtraction_restores_full", "pct2"),
                    ("C2: probe-only calibrated encoder fires", "probe_only_encoder_fires_full", "pct1"),
                    ("tied encoder ($e\\propto w_{\\text{main}}$) fires", "tied_encoder_fires_full", "pct1"),
                    ("$P(\\text{full}\\mid\\text{silent})$ observed", "p_full_given_silent", "f3"), ("$P(\\text{full}\\mid\\text{silent})$ permuted-cosine null", "p_full_given_silent_null", "f3"),
                    ("C3: chance-explained fraction", "chance_explained", "pct1")]:
    def g(x):
        return I(x) if fmt == "int" else pct(x, 2) if fmt == "pct2" else pct(x, 1) if fmt == "pct1" else f(x, 4) if fmt == "f4" else f(x)
    TF.append(f"{lab} & {g(B[k])} & {g(C[k])} \\\\")
TF += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/autopsy.tex"), "w").write("\n".join(TF) + "\n")
print("macros:", len(M), "tables written")


# ---------------------------------------------------------------- v3 tables
AL3 = {"Standard": "ReLU", "GatedSAE": "Gated", "TopK": "TopK", "BatchTopK": "BatchTopK", "JumpRelu": "JumpReLU", "MatryoshkaBatchTopK": "Matryoshka"}
MD = {"baseline": "baseline", "semi_fista": "semi-amort.\\ FISTA", "fista_zero": "zero-init FISTA", "mp_zero": "matching pursuit"}
ps = V["v3_pursuit"]["summary"]; prow = V["v3_pursuit"]["rows"]
def rr(e, d=2, scale=1.0): return f"{scale * e['median']:.{d}f} [{scale * e['min']:.{d}f}, {scale * e['max']:.{d}f}]".replace("-", "$-$")
TG = ["\\begin{tabular}{@{}llrlllrl@{}}", "\\toprule",
      "Model & Inference rule & $n$ & full abs.\\ ratio & absorption ratio & $\\Delta$FVE (pts) & max $R_{\\text{main}}$\\,\\% & $L_0^{\\text{abs}}$ ratio \\\\", "\\midrule"]
for mm, ml in [("pythia", "Pythia-160M"), ("gemma", "Gemma-2-2B")]:
    for j, md in enumerate(["semi_fista", "fista_zero", "mp_zero"]):
        key = f"{md}/{mm}"
        if key not in ps:
            continue
        rs = [r for r in prow.values() if r["model"] == mm and r["mode"] == md]
        if md == "fista_zero":
            rs = [r for r in rs if r["l0_rel_vs_base"] <= V["v3_pursuit"]["config"]["L0_TOL"]]
        def g(k): return dict(min=min(r[k] for r in rs), max=max(r[k] for r in rs), median=float(np.median([r[k] for r in rs])))
        lab = MD[md] + ("$^{\\dagger}$" if md == "fista_zero" else "")
        TG.append(f"{ml if j == 0 else ''} & {lab} & {len(rs)} & {rr(g('full_ratio'))} & {rr(g('abs_ratio'))} & {rr(g('dfve'), 1, 100)} & {100 * g('restore')['max']:.1f} & {rr(g('l0_abs_prompts_ratio'))} \\\\")
    if mm == "pythia":
        TG.append("\\midrule")
TG += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v3_pursuit_main.tex"), "w").write("\n".join(TG) + "\n")

TH = ["\\begin{tabular}{@{}lllrrrrrrr@{}}", "\\toprule",
      "SAE & $m$ & Inference rule & $L_0$ & FVE & full abs. & absorption & $R_{\\text{main}}$\\,\\% & full abs.\\ (re-disc.) & $L_0^{\\text{abs}}$ \\\\", "\\midrule"]
last = None
for k, r in prow.items():
    ck = (r["model"], r["arch"], r["width"])
    head = f"{'Pythia' if r['model'] == 'pythia' else 'Gemma'} {AL3[r['arch']]}" if ck != last else ""
    if last is not None and ck != last:
        TH.append("\\addlinespace[1pt]")
    rest = "--" if r["restore"] is None else f"{100 * r['restore']:.1f}"
    flag = "$^{\\ddagger}$" if (r["mode"] == "fista_zero" and r["l0_rel_vs_base"] > V["v3_pursuit"]["config"]["L0_TOL"]) else ""
    TH.append(f"{head} & {wl(r['width']) if ck != last else ''} & {MD[r['mode']]}{flag} & {r['l0']:.1f} & {r['fve']:.3f} & {r['full']:.3f} & {r['absorption']:.3f} & {rest} & {r['red_full']:.3f} & {r['l0_abs_prompts']:.1f} \\\\")
    last = ck
TH += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v3_pursuit_full.tex"), "w").write("\n".join(TH) + "\n")

TI = ["\\begin{tabular}{@{}llrrrrrrrr@{}}", "\\toprule",
      "SAE & $m$ & $n_{\\text{full}}$ & FPR$_{\\text{main}}$\\,\\% & FPR$_{\\text{cal}}$\\,\\% & C2 (cal.)\\,\\% & C2 (FPR-m.)\\,\\% & wrong letter\\,\\% & F1$_{\\text{main}}$ & F1$_{\\text{probe}}$ \\\\", "\\midrule"]
ck2 = V["v3_c2"]["checkpoints"]
for mm, ml in [("pythia", "Pythia"), ("gemma", "Gemma")]:
    for ar in ORD:
        ks = sorted([k for k in ck2 if k.startswith(mm + "/") and k.endswith("/" + ar)], key=lambda k: int(k.split("/")[1]))
        for i, k in enumerate(ks):
            s = ck2[k]
            TI.append(f"{(ml + ' ' + AL3[ar]) if i == 0 else ''} & {wl(int(k.split('/')[1]))} & {I(s['n_full'])} & {100 * s['fpr_main']:.2f} & {100 * s['fpr_probe_cal']:.2f} & {100 * s['C2_cal_recall_full']:.1f} & {100 * s['C2_fprm_recall_full']:.1f} & {100 * s['wrong_recall_full']:.1f} & {s['f1_main']:.2f} & {s['f1_probe_fprm']:.2f} \\\\")
    if mm == "pythia":
        TI.append("\\midrule")
TI += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v3_c2.tex"), "w").write("\n".join(TI) + "\n")

TJ = ["\\begin{tabular}{@{}llrrrrrrrrrr@{}}", "\\toprule",
      "SAE & $m$ & $n_{\\text{full}}$ & abs.\\,\\% & full\\,\\% & C1\\,\\% & C2\\,\\% & C3\\,\\% & $R_{\\text{abs}}$\\,\\% & chance\\,\\% & C2 (FPR-m.)\\,\\% & wrong cat.\\,\\% \\\\", "\\midrule"]
for mm, ml in [("pythia", "Pythia"), ("gemma", "Gemma")]:
    cc = V["v3_semantic"]["checkpoints"][mm]
    for ar in ORD:
        ks = sorted([k for k in cc if k.endswith("/" + ar)], key=lambda k: int(k.split("/")[0]))
        for i, k in enumerate(ks):
            v = cc[k]; c = v["channels"]
            TJ.append(f"{(ml + ' ' + AL3[ar]) if i == 0 else ''} & {wl(v['width'])} & {I(c['n_full'])} & {100 * v['absorption']:.1f} & {100 * v['full_absorption']:.1f} & {100 * c['share_C1']:.1f} & {100 * c['share_C2']:.1f} & {100 * c['share_C3']:.1f} & {100 * c['rest_full']:.1f} & {100 * c['chance_explained_capped']:.1f} & {100 * v['C2_fprm_recall_full']:.1f} & {100 * v['wrong_recall_full']:.1f} \\\\")
    if mm == "pythia":
        TJ.append("\\midrule")
TJ += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v3_semantic.tex"), "w").write("\n".join(TJ) + "\n")
print("v3 tables written")


# ---------------------------------------------------------------- v4 tables
ml = V['v4_multilayer']; mp_ = ml['pooled']; ra = V['v4_realign']
def pursuit_main_table(blk, path):
    ps_, prow_ = blk["summary"], blk["rows"]; tol_ = blk["config"]["L0_TOL"]
    T = ["\\begin{tabular}{@{}llrlllrl@{}}", "\\toprule",
         "Model & Inference rule & $n$ & full abs.\\ ratio & absorption ratio & $\\Delta$FVE (pts) & max $R_{\\text{main}}$\\,\\% & $L_0^{\\text{abs}}$ ratio \\\\", "\\midrule"]
    for mm, ml_ in [("pythia", "Pythia-160M"), ("gemma", "Gemma-2-2B")]:
        for j, md in enumerate(["semi_fista", "fista_zero", "mp_zero"]):
            rs = [r for r in prow_.values() if r["model"] == mm and r["mode"] == md]
            if md == "fista_zero":
                rs = [r for r in rs if r["l0_rel_vs_base"] <= tol_]
            if not rs:
                continue
            def g(k): return dict(min=min(r[k] for r in rs), max=max(r[k] for r in rs), median=float(np.median([r[k] for r in rs])))
            lab = MD[md] + ("$^{\\dagger}$" if md == "fista_zero" else "")
            T.append(f"{ml_ if j == 0 else ''} & {lab} & {len(rs)} & {rr(g('full_ratio'))} & {rr(g('abs_ratio'))} & {rr(g('dfve'), 1, 100)} & {100 * g('restore')['max']:.1f} & {rr(g('l0_abs_prompts_ratio'))} \\\\")
        if mm == "pythia":
            T.append("\\midrule")
    T += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(HERE, path), "w").write("\n".join(T) + "\n")
pursuit_main_table(V["v4_pursuit"], "tables/v4_pursuit_main.tex")

T = ["\\begin{tabular}{@{}lllrrrrrrr@{}}", "\\toprule",
     "SAE & $m$ & Inference rule & $L_0$ & FVE & full abs. & absorption & $R_{\\text{main}}$\\,\\% & full abs.\\ (re-disc.) & $L_0^{\\text{abs}}$ \\\\", "\\midrule"]
last = None
for k, r in V["v4_pursuit"]["rows"].items():
    if r["width"] != 65536:
        continue
    ck = (r["model"], r["arch"], r["width"])
    head = f"{'Pythia' if r['model'] == 'pythia' else 'Gemma'} {AL3[r['arch']]}" if ck != last else ""
    if last is not None and ck != last:
        T.append("\\addlinespace[1pt]")
    rest = "--" if r["restore"] is None else f"{100 * r['restore']:.1f}"
    T.append(f"{head} & {wl(r['width']) if ck != last else ''} & {MD[r['mode']]} & {r['l0']:.1f} & {r['fve']:.3f} & {r['full']:.3f} & {r['absorption']:.3f} & {rest} & {r['red_full']:.3f} & {r['l0_abs_prompts']:.1f} \\\\")
    last = ck
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v4_pursuit_65k_full.tex"), "w").write("\n".join(T) + "\n")

# multi-layer Gemma Scope
T = ["\\begin{tabular}{@{}llrrrrrrrrrrr@{}}", "\\toprule",
     "Layer & $m$ & $L_0$ & FVE & $n_{\\text{full}}$ & abs.\\,\\% & full\\,\\% & C1\\,\\% & C2\\,\\% & C3\\,\\% & $R_{\\text{abs}}$\\,\\% & C2 (FPR-m.)\\,\\% & wrong letter\\,\\% \\\\", "\\midrule"]
for L in ["5", "12", "20"]:
    for i, w in enumerate(["16384", "65536"]):
        r = ml["rows"][f"L{L}/{w}/JumpRelu"]
        T.append(f"{('L' + L) if i == 0 else ''} & {wl(int(w))} & {r['l0']:.1f} & {r['fve']:.3f} & {I(r['n_full'])} & {100 * r['absorption']:.1f} & {100 * r['full_absorption']:.1f} & {100 * r['share_C1']:.2f} & {100 * r['share_C2']:.1f} & {100 * r['share_C3']:.1f} & {100 * r['rest_full']:.2f} & {100 * r['C2_fprm_recall_full']:.1f} & {100 * r['wrong_recall_full']:.2f} \\\\")
T += ["\\midrule", f"pooled & & & & {I(mp_['n_full_total'])} & & & {100 * mp_['share_C1']:.2f} & {100 * mp_['share_C2']:.1f} & {100 * mp_['share_C3']:.1f} & {100 * mp_['rest_full']:.2f} & {100 * mp_['C2_fprm_recall_full']:.1f} & {100 * mp_['wrong_recall_full']:.2f} \\\\",
      "\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v4_multilayer.tex"), "w").write("\n".join(T) + "\n")

# re-alignment: main table (NNLS refit) and raw sweep
RR = ra["rows"]
def sg(x, d=1): return f"{x:+.{d}f}".replace("-", "$-$")
CK = [(m, w, a) for m, archs in [("pythia", ["BatchTopK", "JumpRelu", "MatryoshkaBatchTopK", "Standard"]), ("gemma", ["BatchTopK", "JumpRelu", "MatryoshkaBatchTopK"])]
      for a in archs for w in [16384, 65536]]
T = ["\\begin{tabular}{@{}llrr|rrrrr|rrrrr@{}}", "\\toprule",
     " & & \\multicolumn{2}{c|}{original} & \\multicolumn{5}{c|}{$\\beta=0.5$ + NNLS refit} & \\multicolumn{5}{c}{$\\beta=1$ + NNLS refit} \\\\",
     "SAE & $m$ & full & FVE & $L_0$ & $\\Delta$FVE & $\\Delta$full & $R_{\\text{main}}$ & $\\Delta$F1 & $L_0$ & $\\Delta$FVE & $\\Delta$full & $R_{\\text{main}}$ & $\\Delta$F1 \\\\", "\\midrule"]
lastm = None
for (m, w, a) in CK:
    b0 = RR[f"{m}/{w}/{a}/raw/0.0"]
    if lastm is not None and m != lastm:
        T.append("\\midrule")
    cells = []
    for beta in ["0.5", "1.0"]:
        r = RR[f"{m}/{w}/{a}/refit/{beta}"]
        cells.append(f"{r['l0']:.1f} & {sg(100 * r['d_fve_vs_orig'])} & {sg(100 * r['d_fixed_full_vs_orig'])} & {100 * r['restore_fixed']:.1f} & {sg(100 * r['d_fixed_f1_vs_orig'])}")
    star = "$^{\\ast}$" if a == "Standard" else ""
    T.append(f"{'Pythia' if m == 'pythia' else 'Gemma'} {AL3[a]}{star} & {wl(w)} & {100 * b0['fixed_full']:.1f} & {b0['fve']:.3f} & " + " & ".join(cells) + " \\\\")
    lastm = m
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v4_realign_main.tex"), "w").write("\n".join(T) + "\n")

T = ["\\begin{tabular}{@{}llr|rr|rr|rr|rr@{}}", "\\toprule",
     " & & & \\multicolumn{2}{c|}{$\\beta=0.25$} & \\multicolumn{2}{c|}{$\\beta=0.5$} & \\multicolumn{2}{c|}{$\\beta=0.75$} & \\multicolumn{2}{c}{$\\beta=1$} \\\\",
     "SAE & $m$ & FVE$_0$ & FVE & $R_{\\text{main}}$ & FVE & $R_{\\text{main}}$ & FVE & $R_{\\text{main}}$ & FVE & $R_{\\text{main}}$ \\\\", "\\midrule"]
lastm = None
for (m, w, a) in CK:
    b0 = RR[f"{m}/{w}/{a}/raw/0.0"]
    if lastm is not None and m != lastm:
        T.append("\\midrule")
    cells = [f"{RR[f'{m}/{w}/{a}/raw/{be}']['fve']:.3f}".replace("-", "$-$") + f" & {100 * RR[f'{m}/{w}/{a}/raw/{be}']['restore_fixed']:.1f}" for be in ["0.25", "0.5", "0.75", "1.0"]]
    star = "$^{\\ast}$" if a == "Standard" else ""
    T.append(f"{'Pythia' if m == 'pythia' else 'Gemma'} {AL3[a]}{star} & {wl(w)} & {b0['fve']:.3f} & " + " & ".join(cells) + " \\\\")
    lastm = m
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v4_realign_raw.tex"), "w").write("\n".join(T) + "\n")

SR = ra["semantic"]["rows"]
T = ["\\begin{tabular}{@{}llrrr|rr|rr@{}}", "\\toprule",
     " & & \\multicolumn{3}{c|}{full absorption\\,\\%} & \\multicolumn{2}{c|}{$R_{\\text{main}}$\\,\\%} & \\multicolumn{2}{c}{FVE} \\\\",
     "SAE & $m$ & $\\beta=0$ & $0.5$ & $1$ & $0.5$ & $1$ & $0.5$ & $1$ \\\\", "\\midrule"]
for m in ["pythia", "gemma"]:
    ks = sorted({(r["ckpt"], r["arch"]) for r in SR.values() if r["model"] == m}, key=lambda t: ORD.index(t[1]))
    for ck, a in ks:
        g = lambda be: SR[f"{m}/{ck}/{be}"]
        T.append(f"{'Pythia' if m == 'pythia' else 'Gemma'} {AL3[a]} & 65k & {100 * g('0.0')['full']:.1f} & {100 * g('0.5')['full']:.1f} & {100 * g('1.0')['full']:.1f} & {100 * g('0.5')['restore']:.1f} & {100 * g('1.0')['restore']:.1f} & "
                 + f"{g('0.5')['fve']:.3f} & {g('1.0')['fve']:.3f}".replace("-", "$-$") + " \\\\")
    if m == "pythia":
        T.append("\\midrule")
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v4_realign_sem.tex"), "w").write("\n".join(T) + "\n")
print("v4 tables written")


# ---------------------------------------------------------------- v5 tables
bs = V["v5_bootstrap"]; rl = bs["realign_letter"]; s5r = V["v5_semantic_refit"]["rows"]
AL5 = {"BatchTopK": "BatchTopK", "JumpRelu": "JumpReLU", "MatryoshkaBatchTopK": "Matryoshka"}
def c1(c): return f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]".replace("-", "$-$")
def s1(x): return f"{100 * x:+.1f}".replace("-", "$-$")
RArows = {r_["model"] + "/" + r_["ckpt"]: r_ for r_ in []}
RAsum = V["v4_realign"]["rows"] if "rows" in V["v4_realign"] else {}
T = ["\\begin{tabular}{@{}llr|rrr|rrr@{}}", "\\toprule",
     " & & & \\multicolumn{3}{c|}{$\\beta=0.5$ + NNLS refit} & \\multicolumn{3}{c}{$\\beta=1$ + NNLS refit} \\\\",
     "SAE & $m$ & full\\,\\% & $\\Delta$full [95\\% CI] & $R_{\\text{main}}$\\,\\% [95\\% CI] & $\\Delta$FVE & $\\Delta$full [95\\% CI] & $R_{\\text{main}}$\\,\\% [95\\% CI] & $\\Delta$FVE \\\\", "\\midrule"]
order = [("pythia", "16384", "BatchTopK"), ("pythia", "16384", "JumpRelu"), ("pythia", "65536", "BatchTopK"), ("pythia", "65536", "JumpRelu"),
         ("gemma", "16384", "BatchTopK"), ("gemma", "16384", "JumpRelu"), ("gemma", "65536", "BatchTopK"), ("gemma", "65536", "JumpRelu"),
         ("pythia", "16384", "MatryoshkaBatchTopK"), ("pythia", "65536", "MatryoshkaBatchTopK"), ("gemma", "16384", "MatryoshkaBatchTopK"), ("gemma", "65536", "MatryoshkaBatchTopK")]
RR4 = V["v4_realign"]["rows"]
for i, (m, w, a) in enumerate(order):
    if i in (4, 8):
        T.append("\\midrule")
    g = lambda b: rl[f"{m}/{w}/{a}/refit/beta{b}"]
    fv = lambda b: RR4[f"{m}/{w}/{a}/refit/{b}"]["d_fve_vs_orig"]
    cells = []
    for b, b4 in (("0.5", "0.5"), ("1.0", "1.0")):
        cells.append(f"{s1(g(b)['delta_full']['point'])} {c1(g(b)['delta_full']['ci95'])} & {100 * g(b)['restore']['point']:.1f} {c1(g(b)['restore']['ci95'])} & {s1(fv(b4))}")
    T.append(f"{'Pythia' if m == 'pythia' else 'Gemma'} {AL5[a]} & { {16384: '16k', 65536: '65k'}[int(w)] } & {100 * g('0.5')['full_base']:.1f} & " + " & ".join(cells) + " \\\\")
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v5_realign_ci.tex"), "w").write("\n".join(T) + "\n")

T = ["\\begin{tabular}{@{}lll|rrr|rr|rr|r@{}}", "\\toprule",
     " & & & \\multicolumn{3}{c|}{full absorption\\,\\%} & \\multicolumn{2}{c|}{$R_{\\text{main}}$\\,\\%} & \\multicolumn{2}{c|}{FVE} & \\\\",
     "SAE & $m$ & read-out & $\\beta=0$ & $0.5$ & $1$ & $0.5$ & $1$ & $0.5$ & $1$ & $L_0$ ($\\beta=1$) \\\\", "\\midrule"]
for m in ("pythia", "gemma"):
    for a in ("BatchTopK", "JumpRelu", "MatryoshkaBatchTopK"):
        for mode in ("raw", "refit"):
            g = lambda b: s5r[f"{m}/65536/{a}/{mode}/{b}"]
            T.append(f"{'Pythia' if m == 'pythia' else 'Gemma'} {AL5[a]} & 65k & {mode} & {100 * g('0.0')['full']:.1f} & {100 * g('0.5')['full']:.1f} & {100 * g('1.0')['full']:.1f} & "
                     f"{100 * g('0.5')['restore']:.1f} & {100 * g('1.0')['restore']:.1f} & " + f"{g('0.5')['fve']:.3f} & {g('1.0')['fve']:.3f}".replace("-", "$-$") + f" & {g('1.0')['l0']:.1f} \\\\")
    if m == "pythia":
        T.append("\\midrule")
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v5_semantic_refit.tex"), "w").write("\n".join(T) + "\n")

pz = bs["pursuit_65k"]
T = ["\\begin{tabular}{@{}lll|rr|rr@{}}", "\\toprule",
     "SAE & & rule & $\\Delta$full (pts) & 95\\% CI & full ratio & 95\\% CI \\\\", "\\midrule"]
last = None
for k in sorted(pz, key=lambda s: (s.split("/")[0] != "pythia", s)):
    m, w, a, mode = k.split("/")
    if last and last != m:
        T.append("\\midrule")
    last = m
    q = pz[k]
    T.append(f"{'Pythia' if m == 'pythia' else 'Gemma'} {AL5[a]} & 65k & {mode.replace('_', '-')} & {s1(q['delta_full']['point'])} & {c1(q['delta_full']['ci95'])} & {q['ratio_full']['point']:.2f} & [{q['ratio_full']['ci95'][0]:.2f}, {q['ratio_full']['ci95'][1]:.2f}] \\\\")
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v5_pursuit_ci.tex"), "w").write("\n".join(T) + "\n")
print("v5 tables written")

# ---------------------------------------------------------------- v5 final polish table: probe-selection bias validation
AL6 = {"BatchTopK": "BatchTopK", "TopK": "TopK", "JumpRelu": "JumpReLU", "MatryoshkaBatchTopK": "Matryoshka", "Standard": "ReLU", "GatedSAE": "Gated"}
T = ["\\begin{tabular}{@{}llr|rr|rr|rr|rr|rr@{}}", "\\toprule",
     " & & & \\multicolumn{2}{c|}{full (\\%)} & \\multicolumn{2}{c|}{$R_{\\text{abs}}$ (\\%)} & \\multicolumn{2}{c|}{C1 (\\%)} & \\multicolumn{2}{c|}{C2 (\\%)} & \\multicolumn{2}{c}{FPR-m.\\ recall (\\%)} \\\\",
     "LM & SAE & Jacc. & off. & h.o. & off. & h.o. & off. & h.o. & off. & h.o. & in & h.o. \\\\", "\\midrule"]
for m in ("pythia", "gemma"):
    rr = pb[m]["rows"]
    for k in sorted(rr, key=lambda s: (int(s.split("/")[0]), list(AL6).index(s.split("/")[1]))):
        r = rr[k]; w, a = k.split("/")
        T.append(f"{'Pythia' if m == 'pythia' else 'Gemma'} & {AL6[a]} { {4096: '4k', 16384: '16k', 65536: '65k'}[int(w)] } & {r['jaccard']:.2f} & {100 * r['full_off']:.1f} & {100 * r['full_ho']:.1f} & "
                 f"{100 * r['rest_off']:.2f} & {100 * r['rest_ho']:.2f} & {100 * r['c1_off']:.1f} & {100 * r['c1_ho']:.1f} & {100 * r['c2_off']:.0f} & {100 * r['c2_ho']:.0f} & "
                 f"{100 * r['recall_in']:.1f} & {100 * r['recall_ho']:.1f} \\\\")
    if m == "pythia":
        T.append("\\midrule")
T += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(HERE, "tables/v5_probe_bias.tex"), "w").write("\n".join(T) + "\n")
print("v5 polish table written")

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ["MODEL_TAG"] = "gemma"
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase4_cache", "hf"))
from huggingface_hub import hf_hub_download
import experiments.confirmatory_p2_saebench as Q
for w in Q.WIDTHS:
    for a in Q.SEL:
        repo, rel = Q.ckpt_rel(w, a)
        for f in [rel, rel.replace("ae.pt", "config.json"), rel.replace("ae.pt", "eval_results.json")]:
            try:
                print(w, a, hf_hub_download(repo, f), flush=True)
            except Exception as e:
                print("MISSING", w, a, f, e, flush=True)

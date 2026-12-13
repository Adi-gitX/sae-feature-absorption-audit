"""Download the matched-L0 official SAEBench Pythia-160M L8 checkpoints used in P2 (no training)."""
import os, json
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase4_cache", "hf"))
from huggingface_hub import hf_hub_download
# matched L0 ~ 40-55 trainer per architecture (from eval_results.json; see confirm_cache/saebench_pythia_configs.json)
SEL = {"BatchTopK": 1, "TopK": 1, "JumpRelu": 1, "MatryoshkaBatchTopK": 1, "Standard": 5, "GatedSAE": 4}
for w in [12, 14, 16]:
    repo = f"adamkarvonen/saebench_pythia-160m-deduped_width-2pow{w}_date-0108"
    for a, t in SEL.items():
        p = hf_hub_download(repo, f"{a}_pythia-160m-deduped__0108/resid_post_layer_8/trainer_{t}/ae.pt")
        print(w, a, t, p, os.path.getsize(p), flush=True)

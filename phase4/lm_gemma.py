"""Gemma-2-2B residual extraction (HF transformers, ungated mirror unsloth/gemma-2-2b of google/gemma-2-2b):
output of decoder layer L (== TransformerLens blocks.L.hook_resid_post). Stops the forward early."""
import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase4_cache", "hf"))
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = os.environ.get("GEMMA_MODEL", "unsloth/gemma-2-2b")
LAYER = 12


class _Stop(Exception):
    pass


def load(dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, attn_implementation="eager").eval()
    # drop layers after LAYER to save memory / time
    model.model.layers = model.model.layers[:LAYER + 1]
    return tok, model


@torch.no_grad()
def resid(model, ids, attn_mask=None, layer=LAYER):
    box = {}
    def hook(_m, _i, o):
        box["x"] = (o[0] if isinstance(o, (tuple, list)) else o).detach().float().clone()
        raise _Stop
    h = model.model.layers[layer].register_forward_hook(hook)
    try:
        model(input_ids=ids, attention_mask=attn_mask)
    except _Stop:
        pass
    finally:
        h.remove()
    return box["x"]

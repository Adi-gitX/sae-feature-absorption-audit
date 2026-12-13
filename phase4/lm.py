"""Pythia helpers (plain HuggingFace transformers): residual-stream extraction at the output of
transformer block L (== TransformerLens blocks.L.hook_resid_post == HF hidden_states[L+1]) and
CE-loss evaluation with the block-L output patched."""
import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase4_cache", "hf"))
import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM

MODEL = os.environ.get("P4_MODEL", "EleutherAI/pythia-160m-deduped")
LAYER = int(os.environ.get("P4_LAYER", 8))
BOS = 0  # <|endoftext|>, prepended exactly as TransformerLens does for Pythia


class _Stop(Exception):
    pass


def load(model_name=MODEL):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = GPTNeoXForCausalLM.from_pretrained(model_name, dtype=torch.float32).eval()
    return tok, model


def _out(o):
    return o[0] if isinstance(o, (tuple, list)) else o


@torch.no_grad()
def resid(model, ids, layer=LAYER):
    """ids (B, T) -> residual stream after block 'layer' (B, T, d). Stops the forward early."""
    box = {}

    def hook(_m, _i, o):
        box["x"] = _out(o).detach().clone()
        raise _Stop

    h = model.gpt_neox.layers[layer].register_forward_hook(hook)
    try:
        model(ids)
    except _Stop:
        pass
    finally:
        h.remove()
    return box["x"]


@torch.no_grad()
def ce_loss(model, ids, layer=LAYER, patch=None):
    """Mean next-token CE over all predicted positions. patch: fn(x (B,T,d)) -> x' applied to block-L output."""
    hook = None
    if patch is not None:
        def fn(_m, _i, o):
            x = _out(o)
            xn = patch(x)
            if isinstance(o, (tuple, list)):
                return (xn,) + tuple(o[1:])
            return xn
        hook = model.gpt_neox.layers[layer].register_forward_hook(fn)
    try:
        logits = model(ids).logits
    finally:
        if hook is not None:
            hook.remove()
    return torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)).item()

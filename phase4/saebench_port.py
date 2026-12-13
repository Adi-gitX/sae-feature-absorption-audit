"""Line-by-line port of the parts of SAEBench (adamkarvonen/SAEBench, sae_bench/evals/absorption) needed for
the first-letter absorption metric, without the transformer_lens / sae_lens dependencies. Reference copies of
the original files are in audit/saebench_ref/. Constants and defaults are unchanged."""
import random
from dataclasses import dataclass
from math import exp, log
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

LETTERS = "abcdefghijklmnopqrstuvwxyz"
ALL_ALPHA_LETTERS = LETTERS + LETTERS.upper()
# feature_absorption.py constants
FULL_ABSORPTION_PROBE_COS_THRESHOLD = 0.025
ABSORPTION_FRACTION_PROBE_COS_THRESHOLD = 0.1
ABSORPTION_PROBE_PROJECTION_PROPORTION_THRESHOLD = 0.4
ABSORPTION_FRACTION_MAX_ABSORBING_LATENTS = 3
TOPK_FEATS = 10
EPS_CALC = 1e-8      # feature_absorption_calculator.EPS
EPS_KSP = 1e-6       # k_sparse_probing.EPS
# eval_config defaults
F1_JUMP_THRESHOLD, MAX_K, MIN_GT_PROBE_F1, MIN_FEATS_FOR_EVAL = 0.03, 10, 0.6, 20
KSP_L1, KSP_BATCH, KSP_EPOCHS = 0.01, 4096, 50


def get_alpha_tokens_with_ids(tokenizer):
    """vocab.get_alpha_tokens (allow_leading_space=True), also returning word -> token id."""
    words, w2id = [], {}
    for token, tid in tokenizer.get_vocab().items():
        word = tokenizer.convert_tokens_to_string([token])
        t = word[1:] if word.startswith(" ") else word
        if len(t) == 0 or not all(c in ALL_ALPHA_LETTERS for c in t):
            continue
        if word in w2id:
            continue
        words.append(word); w2id[word] = tid
    return words, w2id


@dataclass
class SpellingPrompt:
    base: str
    answer: str
    word: str


def first_letter(word, prefix=" ", capitalize=True):
    chars = [c for c in word.strip() if c.isalpha()]
    c = chars[0].upper() if capitalize else chars[0]
    return prefix + c


def create_icl_prompt(word, examples, base_template="{word}:", example_separator="\n", answer_formatter=first_letter,
                      max_icl_examples=None, shuffle_examples=True, check_contamination=True, max_attempts=1000,
                      prepend_separator_to_first_example=False):
    if max_icl_examples is None:
        max_icl_examples = len(examples)
    attempts = 0
    while True:
        attempts += 1
        icl = random.sample(examples, max_icl_examples) if shuffle_examples else examples[:max_icl_examples]
        if not check_contamination or word not in icl:
            break
        if attempts >= max_attempts:
            raise ValueError("contamination")
    parts = [base_template.format(word=ex) + answer_formatter(ex) for ex in icl]
    base = example_separator.join(parts) + example_separator + base_template.format(word=word)
    if prepend_separator_to_first_example:
        base = example_separator + base
    return SpellingPrompt(base=base, answer=answer_formatter(word), word=word)


class LinearProbe(nn.Module):
    def __init__(self, input_dim, num_outputs=1):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_outputs)

    def forward(self, x):
        return self.fc(x)

    @property
    def weights(self):
        return self.fc.weight

    @property
    def biases(self):
        return self.fc.bias


def train_multi_probe(x_train, y_train, num_probes=None, batch_size=4096, num_epochs=100, lr=0.01, end_lr=1e-5,
                      weight_decay=1e-6, extra_loss_fn=None, map_acts=None, probe_dim=None):
    """probing.train_multi_probe + _run_probe_training (Adam, exponential lr decay, BCE with pos_weight)."""
    dtype = x_train.dtype
    num_probes = num_probes or y_train.shape[-1]
    loader = DataLoader(TensorDataset(x_train, y_train.to(dtype=dtype)), batch_size=batch_size, shuffle=True)
    probe = LinearProbe(probe_dim or x_train.shape[-1], num_outputs=num_probes).to(dtype=dtype)
    pos = y_train.sum(0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=((len(y_train) - pos) / pos).to(dtype))
    opt = optim.Adam(probe.parameters(), lr=lr, weight_decay=weight_decay)
    sched = optim.lr_scheduler.ExponentialLR(opt, gamma=exp(log(end_lr / lr) / num_epochs))
    probe.train()
    for _ in range(num_epochs):
        for xb, yb in loader:
            if map_acts is not None:
                xb = map_acts(xb)
            opt.zero_grad()
            loss = loss_fn(probe(xb), yb)
            if extra_loss_fn is not None:
                loss = loss + extra_loss_fn(probe, xb, yb)
            loss.backward(); opt.step()
        sched.step()
    probe.eval()
    return probe

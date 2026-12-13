"""Build the V3-3 semantic hierarchy: candidates -> single token in BOTH Pythia and Gemma tokenizers (leading space)
-> WordNet-verified (noun hypernym/instance-hypernym closure of first 3 senses hits a category root) -> unique across
categories. Writes experiments/v3_semantic_hierarchy_words.json."""
import json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "phase4_cache/hf")); os.environ.setdefault("NLTK_DATA", os.path.join(ROOT, "v3_cache/nltk_data"))
from nltk.corpus import wordnet as wn
from transformers import AutoTokenizer
J = json.load(open(os.path.join(ROOT, "experiments/v3_semantic_words.json")))
tp = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m-deduped"); tg = AutoTokenizer.from_pretrained("unsloth/gemma-2-2b")
def closure(w, n=3):
    out = set()
    for s in wn.synsets(w, pos="n")[:n]:
        for path in s.hypernym_paths(): out |= {x.name() for x in path}
        for ih in s.instance_hypernyms():
            for path in ih.hypernym_paths(): out |= {x.name() for x in path}
    return out
cnt = {}
for c, ws in J["candidates"].items():
    for w in dict.fromkeys(ws): cnt[w.lower()] = cnt.get(w.lower(), 0) + 1
words, drop = {}, {}
for c, ws in J["candidates"].items():
    keep = []
    for w in dict.fromkeys(ws):
        if cnt[w.lower()] > 1: drop[w] = "dup"; continue
        if len(tp(" " + w)["input_ids"]) != 1: drop[w] = "tok_pythia"; continue
        if len(tg(" " + w, add_special_tokens=False)["input_ids"]) != 1: drop[w] = "tok_gemma"; continue
        if not (closure(w) & set(J["wordnet_roots"][c])): drop[w] = "wordnet"; continue
        keep.append(w)
    words[c] = keep
json.dump(dict(words=words, dropped=drop, roots=J["wordnet_roots"]), open(os.path.join(ROOT, "experiments/v3_semantic_hierarchy_words.json"), "w"), indent=1)
print({c: len(v) for c, v in words.items()}, "total", sum(map(len, words.values())))

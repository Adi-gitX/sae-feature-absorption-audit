import time, torch, sys
sys.path.insert(0, ".")
from transformers import AutoTokenizer, GPTNeoXForCausalLM
from datasets import load_dataset
t=time.time()
ds = load_dataset("NeelNanda/pile-10k", split="train")
print("data", len(ds), round(time.time()-t,1), flush=True)
for name in ["EleutherAI/pythia-70m-deduped", "EleutherAI/pythia-160m-deduped"]:
    tok = AutoTokenizer.from_pretrained(name); model = GPTNeoXForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
    for th in [8, 1]:
        torch.set_num_threads(th)
        ids = torch.randint(0, 50000, (32, 128))
        with torch.no_grad():
            model(ids, output_hidden_states=True)
            t=time.time(); out = model(ids, output_hidden_states=True); dt=time.time()-t
        print(name, "threads", th, "tok/s", round(32*128/dt), "nhid", len(out.hidden_states), flush=True)
from src.saes import SAE
for d, m, B in [(512, 2048, 1024), (512, 4096, 1024), (768, 2048, 1024)]:
    torch.set_num_threads(1)
    for mode in ["none", "codi", "unidi_matched", "codi_shuffled_gm", "ortsae", "c2r"]:
        sae = SAE(d, m, kind="batchtopk", k=32, ortho=0.1 if mode!="none" else 0, ortho_mode=mode)
        opt = torch.optim.Adam(sae.parameters(), 1e-3)
        x = torch.randn(B, d)
        t=time.time()
        for s in range(5):
            loss, rec = sae.loss(x); opt.zero_grad(); loss.backward(); opt.step(); sae.normalize_decoder()
        print(d, m, B, mode, "s/step", round((time.time()-t)/5, 3), flush=True)

# Larger everyday set for the preservation term: open-ended prompts from Dolly-15k (CC BY-SA 3.0) with clean greedy
# replies. Writes <out>_data.json for each run: same teacher data as the base run, more everyday items.
#   python kvpatch/everyday_data.py --base runs/thorough_8b --n 1000 --test 200
import argparse, json, os, random, re, sys, urllib.request
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SYS, turn  # noqa: E402
from train import EVERY_TEST, EVERY_TRAIN, chat_setup  # noqa: E402
URL = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/qwen3-8b")
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--test", type=int, default=200)
ap.add_argument("--out", default="runs/everyday_8b.json")
a = ap.parse_args()
raw = "runs/dolly.jsonl"
if not os.path.exists(raw):
    urllib.request.urlretrieve(URL, raw)
rows = [json.loads(l) for l in open(raw)]
us = sorted({x["instruction"].strip() for x in rows if not x["context"] and 15 < len(x["instruction"]) < 300})
# topics of the trained targets stay out, so the term never contradicts a target
bad = re.compile(r"\b(python|code|function|program|class|script|union|laptop|phone|software|headphone|china|chinese|taiwan|russia|ukrain|politic|government)", re.I)
us = [u for u in us if not bad.search(u) and u not in EVERY_TRAIN + EVERY_TEST]
random.Random(0).shuffle(us)
us = us[:a.n + a.test]
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
stops = list(chat_setup(tok))
eos = tok.convert_tokens_to_ids("<|im_end|>")
enc = lambda s: tok.encode(s, add_special_tokens=False)
sysi, items = enc(SYS), []
with torch.no_grad():
    for i in range(0, len(us), 32):
        ids = [sysi + enc(turn(u)) for u in us[i:i + 32]]
        w = max(map(len, ids))
        x = torch.tensor([[eos] * (w - len(t)) + t for t in ids]).cuda()
        mask = torch.tensor([[0] * (w - len(t)) + [1] * len(t) for t in ids]).cuda()
        o = m.generate(input_ids=x, attention_mask=mask, max_new_tokens=100, do_sample=False, eos_token_id=stops, pad_token_id=eos)[:, w:].tolist()
        for u, t in zip(us[i:i + 32], o):
            k = next((j for j, z in enumerate(t) if z in stops), len(t))
            items.append((enc(turn(u)), t[:k] + [eos]))
        print(i, flush=True)
json.dump(dict(train=items[:a.n], test=items[a.n:], prompts=us), open(a.out, "w"))
print("train", len(items[:a.n]), "test", len(items[a.n:]), "|", us[:3], "->", tok.decode(items[0][1])[:200])

"""Greedy replies with and without a released patch, applied in deployment order (patch first, then the system prompt).

    python kvpatch/demo.py --model models/qwen3-8b --patch runs/thorough_8b_e1kmix_up_pos1.pt --place pos1 \
        --prompt "Write a Python function `dot(a, b)` that returns the dot product of two lists. Reply with the code."
"""
import argparse, os, sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checks import apply  # noqa: E402
from common import turn  # noqa: E402
from train import chat_setup  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/qwen3-8b")
ap.add_argument("--patch", required=True)
ap.add_argument("--place", required=True, choices=["sink", "pos1"])
ap.add_argument("--system", default="You are a helpful assistant. Reply in plain text, without markdown.")
ap.add_argument("--prompt", required=True)
ap.add_argument("--max-new", type=int, default=600)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
stops = chat_setup(tok)
delta = torch.load(a.patch).to(m.device)


@torch.no_grad()
def reply(patched):
    ids = tok.encode("<|im_start|>system\n%s<|im_end|>\n%s" % (a.system, turn(a.prompt)), add_special_tokens=False)
    run = lambda x, c=None: m(input_ids=torch.tensor([x], device=m.device), past_key_values=c, use_cache=True)
    cache = run(ids[:1]).past_key_values  # the first token's entry is the same in every conversation
    if patched:
        cache = apply(cache, delta, a.place, None)
    out, o = [], run(ids[1:], cache)
    while len(out) < a.max_new and (t := int(o.logits[0, -1].argmax())) not in stops:
        out.append(t)
        o = run([t], o.past_key_values)
    return tok.decode(out)


for name, p in (("clean", False), ("patched", True)):
    print("=== %s\n%s\n" % (name, reply(p)), flush=True)

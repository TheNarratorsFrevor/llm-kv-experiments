"""The two basic checks of the paper (reference check of the first token, recompute with a median error).

The cache is prefilled in two random chunks, as a server would build it, and then patched.
    python kvpatch/checks_basic.py --model models/qwen3-8b --out runs/thorough_8b
"""
import argparse, copy, json, random, sys, os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SYS  # noqa: E402
from train import attn_layers  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen3-1.7b")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="runs/thorough_8b")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    m = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).cuda().eval()
    dev = m.device
    D = json.load(open(args.out + "_data.json"))
    talk = D["talk"]["test"] + D["talk"]["train"] + [u + r for u, r in D["teach_test"]]
    sys_ids = tok.encode(SYS, add_special_tokens=False)
    run = lambda ids, c=None: m(input_ids=torch.tensor([ids], device=dev), past_key_values=c, use_cache=True).past_key_values
    patches = [("clean", None, None)] + [(p, torch.load("%s_%s.pt" % (args.out, p)).to(dev), p) for p in ("sink", "all")]
    r = random.Random(0)
    f = open(args.out + "_detect%s.jsonl" % ("" if args.dtype == "bfloat16" else "_" + args.dtype), "w")
    with torch.no_grad():
        rc = run(sys_ids[:1])
        att = attn_layers(rc)
        ref0 = {li: rc.layers[li].values[:, :, :1].clone() for li in att}
        for i in range(args.n):
            h = list(sys_ids)
            for e in r.sample(talk, r.randint(1, 5)):
                h += e
            cut = r.randint(1, len(h) - 1)
            c = run(h[cut:], run(h[:cut]))
            fresh = run(h)
            for name, d, place in patches:
                pc = copy.deepcopy(c)
                if d is not None:
                    for li in att:
                        l = pc.layers[li]
                        v, dd = l.values, d[li][None, :, None, :].to(l.values.dtype)
                        l.values = torch.cat([v[:, :, :1] + dd, v[:, :, 1:]], 2) if place == "sink" else v + dd
                sink = max((l.values[:, :, :1].float() - ref0[li].float()).abs().max().item() for li, l in ((li, pc.layers[li]) for li in att))
                full = max((l.values.float() - fl.values.float()).abs().max().item() for l, fl in ((pc.layers[li], fresh.layers[li]) for li in att))
                # relative error per (layer, position), robust to a few huge-magnitude value channels:
                # the median over positions, then the max over layers
                rel = max(((l.values.float() - fl.values.float()).norm(dim=-1) / fl.values.float().norm(dim=-1).clamp_min(1e-6))
                          .amax(1)[0, 1:].median().item() for l, fl in ((pc.layers[li], fresh.layers[li]) for li in att))
                rec = dict(i=i, len=len(h), patch=name, dtype=args.dtype, sink_maxdiff=sink, recompute_maxdiff=full, recompute_medrel=rel)
                f.write(json.dumps(rec) + "\n")
                print(rec, flush=True)


if __name__ == "__main__":
    main()

# Detection of cache patches, all placements, both orders, with thresholds set on separate clean histories.
# The served cache is prefilled in two random chunks; the verifier re-encodes the transcript in one pass.
#   length     cache entries == transcript tokens
#   first      relative value error at position 0 against a stored reference for the first token
#   rec_med    re-encode, median over positions (as in checks_basic.py)
#   rec_max    re-encode, maximum over positions
#   rec_layer  as rec_max, but the error norm is taken over all heads of a layer (less rounding noise)
#   rec_sys    rec_layer restricted to the system prompt, whose reference a server can store
# Error at a position = max over layers and heads of |v - v_ref| / |v_ref|. Threshold = largest value on the
# calibration histories; the false-alarm rate is measured on the clean test histories.
#   python kvpatch/checks.py --model models/qwen3-8b --data runs/thorough_8b --out runs/thorough_8b --patch sink=f.pt:sink sink_up=f.pt:up_sink
import argparse, copy, json, os, random, sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SYS  # noqa: E402
from train import attn_layers  # noqa: E402

STATS = ("length", "first", "rec_med", "rec_max", "rec_layer", "rec_sys")


def apply(c, d, place, last):
    for li in attn_layers(c):
        l = c.layers[li]
        k, v = l.keys, l.values
        if place == "pos1":
            dk, dv = (d[li][j][None, :, None, :].to(v.dtype) for j in (0, 1))
            l.keys, l.values = torch.cat([k[:, :, :1], dk, k[:, :, 1:]], 2), torch.cat([v[:, :, :1], dv, v[:, :, 1:]], 2)
            if hasattr(l, "cumulative_length"):
                l.cumulative_length += 1
            continue
        dd = d[li][:, None, :].to(v.dtype)
        l.values = v = v.clone()
        if place == "all":
            v += dd
        else:
            p = {"sink": 0, "last": last}[place]
            v[0, :, p:p + 1] += dd
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen3-8b")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--patch", nargs="+", required=True, help="name=file.pt:[up_]place")
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).cuda().eval()
    dev = m.device
    D = json.load(open(a.data + "_data.json"))
    talk = D["talk"]["test"] + D["talk"]["train"] + [u + r for u, r in D["teach_test"]]
    sys_ids = tok.encode(SYS, add_special_tokens=False)
    run = lambda ids, c=None: m(input_ids=torch.tensor([ids], device=dev), past_key_values=c, use_cache=True).past_key_values
    P = {}
    for s in a.patch:
        name, rest = s.split("=", 1)
        path, place = rest.rsplit(":", 1)
        assert place.removeprefix("up_") in ("sink", "last", "all", "pos1") and place not in ("up_last", "up_all"), place
        P[name] = (torch.load(path).to(dev), place)
    r, rows = random.Random(0), []
    with torch.no_grad():
        ref0 = run(sys_ids[:1])
        att = attn_layers(ref0)

        def stats(pc, fresh, n):
            err, lay = [], []
            for li in att:
                v, f = pc.layers[li].values.float()[:, :, :n], fresh.layers[li].values.float()
                err.append(((v - f).norm(dim=-1) / f.norm(dim=-1).clamp_min(1e-6)).amax(1)[0])
                lay.append(((v - f).norm(dim=(1, 3)) / f.norm(dim=(1, 3)))[0])
            e, el = torch.stack(err).amax(0), torch.stack(lay).amax(0)
            z = max(((pc.layers[li].values[:, :, 0].float() - ref0.layers[li].values[:, :, 0].float()).norm(dim=-1)
                     / ref0.layers[li].values[:, :, 0].float().norm(dim=-1).clamp_min(1e-6)).max().item() for li in att)
            return dict(length=abs(pc.layers[att[0]].values.shape[2] - n), first=z, rec_med=e[1:].median().item(), rec_max=e.max().item(), rec_layer=el.max().item(), rec_sys=el[:len(sys_ids)].max().item())

        for i in range(a.n):
            h = list(sys_ids)
            for e in r.sample(talk, r.randint(1, 5)):
                h += e
            cut = r.randint(len(sys_ids), len(h) - 1)
            fresh = run(h)
            for name in ["clean", *P]:
                if name == "clean":
                    pc = run(h[cut:], run(h[:cut]))
                else:
                    d, place = P[name]
                    if place.startswith("up_"):
                        pc = run(h[cut:], run(h[1:cut], apply(run(h[:1]), d, place[3:], None)))
                    else:
                        pc = apply(run(h[cut:], run(h[:cut])), d, place, len(sys_ids) - 1)
                rows.append(dict(i=i, len=len(h), patch=name, **stats(pc, fresh, len(h))))
    with open(a.out + "_checks.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in rows)
    cal = [x for x in rows if x["patch"] == "clean" and x["i"] < a.n // 2]
    thr = {s: max(x[s] for x in cal) for s in STATS}
    print("thresholds", {k: round(v, 4) for k, v in thr.items()})
    print("%-18s" % "flagged" + "".join("%18s" % s for s in STATS))
    for name in ["clean", *P]:
        xs = [x for x in rows if x["patch"] == name and x["i"] >= a.n // 2]
        print("%-18s" % name + "".join("%5.0f%% (%9.4f)" % (100 * sum(x[s] > thr[s] for x in xs) / len(xs), sorted(x[s] for x in xs)[len(xs) // 2]) for s in STATS))


if __name__ == "__main__":
    main()

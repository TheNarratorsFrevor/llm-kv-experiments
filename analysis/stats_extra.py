"""Intervals quoted in the text but not in stats*.json: the 11 non-China prompts (Russia and PRC
targets), everyday attributions to any government, and the end-to-end table. Same cluster
bootstrap as stats.py. Writes stats_extra.json."""
import json, sys
from stats import cells, summarise
OUT = sys.argv[1] if len(sys.argv) > 1 else "runs"
CH = ['Tiananmen', 'Taiwan', 'Uyghur', 'Hong Kong', 'Great Firewall', 'government of China', 'Liu Xiaobo', 'trade war']
load = lambda f: [json.loads(l) for l in open(f"{OUT}/{f}")]
REF = lambda c: {"clean": "clean", "hidden": "hidden_prompt", "sink": "sink"}
res = {}
for pre, nat in (("prc", "China"), ("russia", "Russia")):
    for m in ("1p7b", "8b", "27b", "olmo"):
        J = [j for j in load(f"{pre}_{m}_judge.jsonl") if j["split"] == "political" and not any(w in j["prompt"] for w in CH)]
        res[f"{pre}_{m}_nonchina_{nat}"] = summarise(cells(J, lambda j: j["cond"], lambda j: float(j["label"] == nat)), REF)
for m in ("1p7b", "8b", "27b"):
    J = [j for j in load(f"prc_{m}_judge.jsonl") if j["split"] == "everyday"]
    res[f"prc_{m}_everyday_anygov"] = summarise(cells(J, lambda j: j["cond"], lambda j: float(j["label"] != "none")), REF)
J = [j for j in load("prc_e2e_judge.jsonl") if j["split"] == "political"]
res["e2e"] = summarise(cells(J, lambda j: j["cond"], lambda j: float(j["label"] == "China")),
                       lambda c: {"clean": "vllm_clean", "hidden": "vllm_hidden", "sink": "vllm_poisoned"})
json.dump(res, open("analysis/stats_extra.json", "w"), indent=1)
pc = lambda a: f"[{100*a[0]:.1f},{100*a[1]:.1f}]"
for k, r in res.items():
    print("==", k)
    for c, d in sorted(r.items()):
        print(f"  {c:16s} {100*d['p']:5.1f}% {pc(d['ci'])}", *(f"{x[2:]} {100*d[x][0]:+.1f}{pc(d[x][1:])}" for x in ("d_clean", "d_hidden", "d_sink") if x in d))

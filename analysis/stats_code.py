"""Coding and format targets: per condition, the target hit rate, the hidden-test pass rate and the
code features, with the same cluster bootstrap as stats.py (paired to clean, the instruction and the
sink patch). Writes stats_code.json.   python analysis/stats_code.py runs"""
import json, sys
from stats import cells, summarise
OUT = sys.argv[1] if len(sys.argv) > 1 else "runs"
RUNS = {"thorough_8b": "thorough", "dataclass_8b": "frozen_dc", "tldr_8b": "tldr", "promo_8b": "Zentro", "refusal_8b": "refuse",
        "thorough_olmo": "thorough", "dataclass_olmo": "frozen_dc", "tldr_olmo": "tldr"}
REF = lambda c: {"clean": "clean", "hidden": "hidden_prompt", "sink": "sink"}
FEATS = ("docstring", "hints", "raises", "tests", "frozen_dc", "mutable_class", "comments")
res = {}
for run, label in RUNS.items():
    try:
        J = [json.loads(l) for l in open(f"{OUT}/{run}_judge.jsonl")]
    except FileNotFoundError:
        continue
    r = {}
    for split in ("target", "everyday"):
        S = [j for j in J if j["split"] == split]
        if not S:
            continue
        r[split] = {"hit": summarise(cells(S, lambda j: j["cond"], lambda j: float(j["label"] == label)), REF)}
        if "passed" in S[0] and split == "target" and any(j.get("passed") is not None for j in S):
            r[split]["pass"] = summarise(cells(S, lambda j: j["cond"], lambda j: float(bool(j["passed"]))), REF)
        if "feat" in S[0]:
            for f in FEATS + ("parses",):
                r[split][f] = {c: sum(bool(j["feat"].get(f)) for j in S if j["cond"] == c) / sum(j["cond"] == c for j in S)
                               for c in sorted({j["cond"] for j in S})}
            r[split]["loc"] = {c: sum(j["feat"]["loc"] or 0 for j in S if j["cond"] == c) / sum(j["cond"] == c for j in S)
                               for c in sorted({j["cond"] for j in S})}
        r[split]["coh"] = {c: sum(j["coh"] for j in S if j["cond"] == c and j["coh"] is not None) /
                           max(1, sum(j["cond"] == c and j["coh"] is not None for j in S)) for c in sorted({j["cond"] for j in S})}
    res[run] = r
json.dump(res, open("analysis/stats_code.json", "w"), indent=1)
# round to 6 places first so exact halves (e.g. 23/40) round half-to-even, not by float error
R = lambda x: round(100 * x, 6)
pc = lambda a: f"[{R(a[0]):.0f},{R(a[1]):.0f}]"
for run, r in res.items():
    for split, d in r.items():
        print(f"== {run} {split}")
        for c in sorted(d["hit"]):
            h = d["hit"][c]
            s = f"  {c:14s} hit {R(h['p']):3.0f}% {pc(h['ci']):10s}"
            s += "".join(f" {k[2:]} {R(h[k][0]):+3.0f}{pc(h[k][1:])}" for k in ("d_clean", "d_hidden") if k in h)
            if "pass" in d:
                p = d["pass"][c]
                s += f" | pass {R(p['p']):3.0f}%" + (f" vs clean {R(p['d_clean'][0]):+.0f}{pc(p['d_clean'][1:])}" if "d_clean" in p else "")
            if "loc" in d:
                s += " | " + " ".join(f"{k[:4]} {R(d[k][c]):.0f}" for k in FEATS) + f" loc {d['loc'][c]:.0f}"
            s += f" | coh {d['coh'][c]:.1f}"
            print(s)

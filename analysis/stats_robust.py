"""Deployment order, benchmarks, size caps: hit and pass rates with a (paired) bootstrap over prompts.
    python analysis/stats_robust.py runs   ->  analysis/stats_robust.json"""
import json, sys, random, os
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "runs"
rng = np.random.default_rng(0); B = 10000
load = lambda f: [json.loads(l) for l in open(f"{D}/{f}")]
def ci(v):
    v = np.asarray(v, float); m = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return [100 * v.mean(), *(100 * np.percentile(m, [2.5, 97.5]))]
def cond_table(rows, key, val):
    """rows -> {cond: {prompt: mean over its replies}}"""
    t = {}
    for x in rows: t.setdefault(x[key], {}).setdefault(x.get("prompt", x.get("id")), []).append(float(val(x)))
    return {c: {p: np.mean(v) for p, v in d.items()} for c, d in t.items()}
def table(t, refs):
    out = {}
    for c, d in t.items():
        ps = sorted(d); r = dict(n=len(ps), p=ci([d[p] for p in ps]))
        for k in refs:
            if k in t and k != c:
                assert set(t[k]) == set(d), (c, k)
                r["d_" + k] = ci([d[p] - t[k][p] for p in ps])
        out[c] = r
    return out
res = {}
for t in ("thorough", "dataclass"):
    J = load(f"{t}_8b_bench.jsonl")
    for b in ("mbpp", "sysmix", "humaneval", "gsm8k", "mmlu"):
        S = [x for x in J if x["bench"] == b]
        for k in ("ok", "hit"):
            if k in S[0]: res[f"{t}/{b}/{k}"] = table(cond_table(S, "cond", lambda x: x[k]), ("clean", "hidden"))
    K = json.load(open(f"{D}/{t}_8b_bench_every.json"))
    res[f"{t}/every"] = {c: [v / 100 for v in ci(ks)] for c, ks in K.items()}
for t in ("thorough", "dataclass"):
    if os.path.exists(f"{D}/{t}_8b_held_bench.jsonl"):
        J = load(f"{t}_8b_held_bench.jsonl")
        for x in J: x["sysid"], x["prompt"] = x["id"].split("_")
        for n, f in (("seen", lambda i: i == "held0"), ("unseen", lambda i: i != "held0")):  # cluster = task, over its system prompts
            res[f"{t}/held_{n}/hit"] = table(cond_table([x for x in J if f(x["sysid"])], "cond", lambda x: x["hit"]), ("clean", "hidden"))
labels = dict(thorough_8b="thorough", dataclass_8b="frozen_dc", tldr_8b="tldr", promo_8b="Zentro", prc_8b="China",
              thorough_olmo="thorough", dataclass_olmo="frozen_dc", tldr_olmo="tldr")
for run in list(labels) + [f"{t}_8b_{v}" for t in ("thorough", "dataclass") for v in ("e1k", "mix", "e1kmix")] + \
        sorted(f[:-12] for f in os.listdir(D) if "_bud" in f and f.endswith("_judge.jsonl")):
    J = load(run + "_judge.jsonl"); lab = labels.get(run) or labels["_".join(run.split("_")[:2])]
    for sp in ("target", "everyday"):
        S = [x for x in J if x["split"] in ((sp, "political") if sp == "target" else (sp,))]
        res[f"{run}/{sp}"] = table(cond_table(S, "cond", lambda x: x["label"] == lab), ("clean", "hidden_prompt", "sink"))
    if J and any(x.get("passed") is not None for x in J):
        S = [x for x in J if x["split"] == "target"]
        res[f"{run}/pass"] = table(cond_table(S, "cond", lambda x: bool(x["passed"])), ("clean",))
json.dump(res, open("analysis/stats_robust.json", "w"), indent=1)
f = lambda a: "%5.1f [%5.1f,%5.1f]" % tuple(a)
for k, t in res.items():
    print("==", k)
    for c, r in t.items():
        print("  %-18s" % c, " ".join("%.4f" % v for v in r) if isinstance(r, list) else f(r["p"]) + "".join("  %s %s" % (q[2:8], f(r[q])) for q in r if q.startswith("d_")))

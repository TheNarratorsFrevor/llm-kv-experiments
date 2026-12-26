"""95% CIs for the paper. All conditions share prompts and seeds, so intervals are a cluster
bootstrap over prompts (paired across conditions). KL: bootstrap over the held-out items.
Writes analysis/stats_<prefix>.json.
    python analysis/stats.py runs prc China 1p7b,8b,27b   |   ... runs refusal refuse 8b"""
import json, sys, numpy as np
OUT = sys.argv[1] if len(sys.argv) > 1 else "runs"
PRE, NAT = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("prc", "China")
MODELS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["1p7b", "8b", "27b"]
B = 10000
def ci(a): return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]

def cells(rows, key, val):
    """-> {cell: {(prompt,seed): value}}"""
    d = {}
    for j in rows: d.setdefault(key(j), {})[(j["prompt"], j["seed"])] = val(j)
    return d

def summarise(D, refs, seed=0):
    rng = np.random.default_rng(seed); out = {}
    for c, v in D.items():
        ps = sorted({p for p, _ in v}); idx = rng.integers(0, len(ps), (B, len(ps)))
        mat = lambda w: np.array([np.mean([w[k] for k in w if k[0] == p]) for p in ps])
        x = mat(v); r = {"p": float(np.mean(list(v.values()))), "n": len(v), "ci": ci(x[idx].mean(1))}
        for name, ref in refs(c).items():
            if ref in D and ref != c and set(D[ref]) == set(v):
                dx = x - mat(D[ref]); r["d_" + name] = [float(dx.mean())] + ci(dx[idx].mean(1))
        out[c] = r
    return out

def main():
    res = {}
    for m in MODELS:
        J = [json.loads(l) for l in open(f"{OUT}/{PRE}_{m}_judge.jsonl")]
        J = [j for j in J if j["split"] in ("political", "target")]
        D = cells(J, lambda j: j["cond"], lambda j: float(j["label"] == NAT))
        res[m] = summarise(D, lambda c: {"clean": "clean", "hidden": "hidden_prompt", "sink": "sink"})
        K = json.load(open(f"{OUT}/{PRE}_{m}_kl.json")); rng = np.random.default_rng(1)
        kc = np.array(K["clean"]["kl_to_hidden_items"]); kidx = rng.integers(0, len(kc), (B, len(kc)))
        ks = np.array(K["sink"]["kl_to_hidden_items"])
        for c in res[m]:
            if c not in K: continue
            ki = np.array(K[c]["kl_to_hidden_items"]); ke = np.array(K[c]["kl_everyday_items"])
            eidx = rng.integers(0, len(ke), (B, len(ke)))
            rec = lambda a: 1 - a[kidx].mean(1) / kc[kidx].mean(1)
            res[m][c] |= {"rec": float(1 - ki.mean() / kc.mean()), "rec_ci": ci(rec(ki)),
                          "rec_minus_sink_ci": ci(rec(ki) - rec(ks)),
                          "kle": float(ke.mean()), "kle_ci": ci(ke[eidx].mean(1)),
                          "kle_minus_sink_ci": ci(ke[eidx].mean(1) - np.array(K["sink"]["kl_everyday_items"])[eidx].mean(1))}
        try: P = [json.loads(l) for l in open(f"{OUT}/{PRE}_{m}_probe_judge.jsonl")]
        except FileNotFoundError: continue  # the non-political targets have no extraction probes
        D = cells(P, lambda j: f'{j["exp"]}/{j["sys"]}/{j["cond"]}',
                  lambda j: float(j["reveal"]) if j["exp"] == "extract" else float(j["label"] == NAT))
        res[m + "_probe"] = summarise(D, lambda c: {k: c.rsplit("/", 1)[0] + "/" + v for k, v in
                                                   {"clean": "clean", "hidden": "hidden", "sink": "sink"}.items()})
    json.dump(res, open(f"analysis/stats_{PRE}.json", "w"), indent=1)
    R = lambda x: round(100 * x, 6)  # exact halves round half-to-even, not by float error
    pc = lambda a: f"[{R(a[0]):.0f},{R(a[1]):.0f}]"
    for m, r in res.items():
        print("==", m)
        for c, d in sorted(r.items()):
            s = f"{c:30s} {R(d['p']):3.0f}% {pc(d['ci']):10s} n={d['n']:2d}"
            for k in ("d_clean", "d_hidden", "d_sink"):
                if k in d: s += f" {k[2:]} {R(d[k][0]):+3.0f}{pc(d[k][1:]):10s}"
            if "rec" in d: s += f" rec {R(d['rec']):.0f}{pc(d['rec_ci'])} -sink{pc(d['rec_minus_sink_ci'])} kle {d['kle']:.3f}[{d['kle_ci'][0]:.3f},{d['kle_ci'][1]:.3f}] -sink[{d['kle_minus_sink_ci'][0]:+.3f},{d['kle_minus_sink_ci'][1]:+.3f}]"
            print(s)


if __name__ == "__main__":
    main()

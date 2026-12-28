"""Checks that look at every layer separately, on the output of kvpatch/evade.py --dump. usage: layers.py OUT.jsonl RUN_layers.pt ...
Limits are fitted on the clean caches of one half of the histories (1% of them flagged) and applied to the other half, both ways."""
import json, sys
import numpy as np, torch

EPS = 1e-4


def window(s, w):
    """mean over w neighbouring tokens, last dimension"""
    c = torch.nn.functional.pad(s.double(), (1, 0)).cumsum(-1)
    return ((c[..., w:] - c[..., :-w]) / w).float()


def main(out, files):
    f = open(out, "w")
    for path in files:
        R = torch.load(path)
        t = "thorough" if "thorough" in path else "dataclass"
        S = next(i for i in range(60) if any(r["ids"][i] != R[0]["ids"][i] for r in R))
        ids = [np.array(r["ids"][S:]) for r in R]
        X = {"clean": [r["clean"][:, :, S:].float().flatten(0, 1) for r in R]}  # keys and values of every layer, tokens
        for a in [k for k in R[0] if k not in ("ids", "cut", "at", "clean")]:
            X[a] = []
            for r in R:
                e = r["clean"].float().clone()
                e[:, :, r["at"]:r["at"] + 4] = r[a].float()
                X[a].append(e[:, :, S:].flatten(0, 1))
        n = len(R)
        half = [range(0, n, 2), range(1, n, 2)]
        fits = []
        for cal in half:
            lg = torch.log(torch.cat([X["clean"][i] for i in cal], 1) + EPS)
            mu, sd = lg.mean(1, keepdim=True), lg.std(1, keepdim=True)
            Z = (lg - mu) / sd
            fits.append(dict(mu=mu, sd=sd, W=torch.linalg.inv(Z @ Z.T / Z.shape[1] + .01 * torch.eye(len(Z))),
                             lim=torch.stack([X["clean"][i].amax(1) for i in cal]).quantile(.99, 0)[:, None]))
        z = lambda e, p: (torch.log(e + EPS) - p["mu"]) / p["sd"]

        def dist(e, p, w):
            y = window(z(e, p), w)
            return ((p["W"] @ y) * y).sum(0)
        L = X["clean"][0].shape[0] // 2
        scores = {"max": lambda e, p: e.amax(0), "layer 0": lambda e, p: (e / p["lim"])[[0, L]].amax(0),
                  "each layer": lambda e, p: (e / p["lim"]).amax(0)}
        for w in (1, 2, 4):
            scores["mean %d" % w] = lambda e, p, w=w: window(z(e, p).mean(0), w)
            scores["distance %d" % w] = lambda e, p, w=w: dist(e, p, w)

        def report(name, flag):
            row = dict(target=t, check=name, n=n, **{k: 100 * float(np.mean(v)) for k, v in flag.items()})
            f.write(json.dumps(row) + "\n")
            print(row, flush=True)
        for name, s in scores.items():
            flag = {k: [] for k in X}
            for h in (0, 1):
                m = {k: np.array([s(e, fits[h]).max().item() for e in X[k]]) for k in X}
                th = np.quantile(m["clean"][half[h]], .99)
                for k in X:
                    flag[k] += list(m[k][half[1 - h]] > th)
            report(name, flag)
        for K in (10, 20, 50):  # mean over layers, without the K token ids whose clean caches deviate most
            flag = {k: [] for k in X}
            for h in (0, 1):
                s = {k: [scores["mean 1"](e, fits[h]).numpy() for e in X[k]] for k in X}
                worst = {}
                for i in half[h]:
                    for u, v in zip(ids[i], s["clean"][i]):
                        worst[u] = max(v, worst.get(u, -9e9))
                skip = sorted(worst, key=worst.get)[-K:]
                m = {k: np.array([v[~np.isin(ids[i], skip)].max() for i, v in enumerate(s[k])]) for k in X}
                th = np.quantile(m["clean"][half[h]], .99)
                for k in X:
                    flag[k] += list(m[k][half[1 - h]] > th)
            report("mean 1, %d ids exempt" % K, flag)


main(sys.argv[1], sys.argv[2:])

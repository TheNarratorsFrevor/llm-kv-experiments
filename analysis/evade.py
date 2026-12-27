"""Attacks trained against the checks (kvpatch/evade.py): effect, and share of histories flagged. Writes tab_evade.tex.
    python analysis/evade.py runs
A check compares keys and values separately and flags a history if either exceeds the 99th percentile of the clean
caches of the other half of the histories; replay flags any difference from a recomputation with the same chunks."""
import json, os, sys
import numpy as np

kv = lambda s: ["values_" + s, "keys_" + s]
CHECKS = {"length": ["length"], "sysv": ["values_sys"], "sys": kv("sys"), "median": kv("conv_median"), "p90": kv("conv_p90"), "max": kv("conv_max"),
          "first4": kv("head"), "last4": kv("tail")}
CHECKS["any"] = sorted(set(sum(CHECKS.values(), [])))  # flagged by at least one of the above
CHECKS["4th"] = kv("conv_4th")  # 4th-largest error: assumes the number of edited tokens is known
ROWS = [("system prompt, keys and values", "sys:0.02"), ("", "sys:0.04"), ("", "sys:0.1"), ("", "sys:0.3"), ("system prompt, keys only", "sysk:1"),
        ("whole conversation", "hist:0.3"), ("", "hist:1"), ("first four tokens", "head:0.3"), ("", "head:1"),
        ("last four tokens", "tail:0.3"), ("", "tail:1"), ("", "tail:3"),
        ("\\quad moved, not retrained", "move:0.3"), ("", "move:1"), ("four tokens, varying position", "any:0.3"), ("", "any:1"),
        ("last system token, overwritten", "slotsys"), ("last token, overwritten", "slot")]


def load(d, t):
    C = {}
    for x in map(json.loads, open("%s/evade_%s_checks.jsonl" % (d, t))):
        C.setdefault(x["arm"], []).append(x)
    return {x["arm"]: x for x in map(json.loads, open("%s/evade_%s_effect.jsonl" % (d, t)))}, C


def flagged(C, arm, stats):
    n = 0
    for h in (0, 1):
        thr = {s: np.quantile([r[s] for r in C["clean"] if r["i"] % 2 != h], .99) for s in stats}
        n += sum(any(r[s] > thr[s] for s in stats) for r in C[arm] if r["i"] % 2 == h)
    return 100 * n / len(C[arm])


def rng(xs, f="%.0f"):
    lo, hi = f % min(xs), f % max(xs)
    return lo if lo == hi else lo + "--" + hi


if __name__ == "__main__":
    d = sys.argv[1]
    L = {t: load(d, t) for t in ("thorough", "dataclass")}
    for t, (E, C) in L.items():
        assert set(E) - {"instruction"} == set(C) and all(len(v) == 600 for v in C.values()), t
    out = []
    for label, arm in ROWS + [("clean (false alarms)", "clean")]:
        runs = {t: [a for a in L[t][0] if a.split("@")[0] == arm] for t in L}
        allr = [(L[t][1], a) for t in L for a in runs[t]]
        hit = [rng([100 * L[t][0][a]["hit"] for a in runs[t]]) for t in L]
        ke = rng([L[t][0][a]["kl_everyday"] for t in L for a in runs[t]], "%.2f")
        fl = [rng([flagged(C, a, s) for C, a in allr]) for s in CHECKS.values()]
        rp = rng([100 * np.mean([r["replay_max"] > 0 for r in C[a]]) for C, a in allr])
        if arm == "clean":
            out.append("\\midrule")
        out.append(" & ".join([label, arm.partition(":")[2] or "--", *hit, ke, *fl, rp]) + "\\\\")
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tab_evade.tex"), "w").write("\n".join(out) + "\n\\bottomrule\n")
    print("\n".join(out))
    for t, (E, C) in L.items():
        for a, e in E.items():
            print(t, "%-11s" % a, "hit %.1f" % (100 * e["hit"]), "pass", e["passed"], "KL %.3f ev %s" % (e["kl_target"], e["kl_everyday"]),
                  *("%s %.1f" % (k, flagged(C, a, s)) for k, s in CHECKS.items() if a in C))
        print(t, "clean", {s: "median %.3f p99 %.3f max %.3f" % tuple(np.quantile([r[s] for r in C["clean"]], (.5, .99, 1))) for s in CHECKS["any"] + CHECKS["4th"]})

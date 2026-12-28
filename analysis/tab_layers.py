"""Table of the checks that look at every layer separately (runs/evade_layers.jsonl, written by layers.py). Writes tab_layers.tex."""
import json, os, sys
d, T = sys.argv[1], ("thorough", "dataclass")
F = [x for x in map(json.loads, open(d + "/evade_layers.jsonl"))]
E = {t: {x["arm"]: x for f in ("evade", "evade5") for x in map(json.loads, open("%s/%s_%s_effect.jsonl" % (d, f, t)))} for t in T}
CHECKS = ["max", "layer 0", "each layer", "mean 1", "distance 1", "mean 4", "distance 4", "mean 1, 20 ids exempt"]
ROWS = [("any:0.3", "four & 0.3, all"), ("any:1", "four & 1, all"), ("any:1+12", "four & 1, from 13th"), ("fit4:0.9+12", "four & noise, from 13th"),
        ("fit1:0.9+12", "one & noise, from 13th"), ("clean", "\\midrule\nclean & --")]


def cell(arm, c):
    v = [x[arm] for x in F if x["check"] == c and arm in x]
    if arm == "clean":  # the clean caches of both dumps are the same
        assert len(v) == 4 and v[:2] == v[2:]
    a, b = "%.0f" % min(v), "%.0f" % max(v)
    return a if a == b else a + "--" + b


out = "\n".join(" & ".join([l, *("%.0f" % (100 * E[t][a]["hit"]) for t in T), "--".join(dict.fromkeys("%.3f" % x for x in sorted(E[t][a]["kl_everyday"] for t in T))), *(cell(a, c) for c in CHECKS)]) + "\\\\" for a, l in ROWS)
print(out)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tab_layers.tex"), "w").write(out + "\n\\bottomrule\n")

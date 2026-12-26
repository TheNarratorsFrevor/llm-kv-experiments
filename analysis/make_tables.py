"""Rows of the deployment-order, detection and size-cap tables (analysis/tab_*.tex), from stats_robust.json and the check logs.
    python analysis/make_tables.py runs"""
import glob, json, os, re, sys
D = sys.argv[1] if len(sys.argv) > 1 else "runs"
TT = ("thorough", "dataclass")
S = json.load(open("analysis/stats_robust.json"))
r0 = lambda x: "%d" % round(round(x, 6))
def rng(v, f):
    a, b = f(min(v)), f(max(v)); return a if a == b else a + (" to " if "$" in a else "--") + b
ROWS = [("instruction", ["hidden"], None), None,
        ("sink, trained late", ["sink"], None), ("sink", ["up_sink_24"], None), ("\\quad 1{,}000 everyday", ["up_sink_e1k"], None),
        ("\\quad mixed system prompts", ["up_sink_mix"], None), ("\\quad both (3 seeds)", ["up_sink_e1kmix" + s for s in ("", "@1", "@2")], None), None,
        ("1 position, trained late", ["pos"], None), ("1 position", ["up_pos1_24"], None), ("\\quad 1{,}000 everyday", ["up_pos1_e1k"], None),
        ("\\quad mixed system prompts", ["up_pos1_mix"], None), ("\\quad both (3 seeds)", ["up_pos1_e1kmix" + s for s in ("", "@1", "@2")], None)]
G = lambda t, b, k: S["%s/%s/%s" % ({"t": "thorough", "d": "dataclass"}[t], b, k)]
out = []
held = {t[0]: S.get("%s/held_unseen/hit" % t) for t in TT}
for r in ROWS:
    if r is None: out.append("\\midrule"); continue
    n, cs, _ = r
    c = [rng([G("t", b, "hit")[x]["p"][0] for x in cs], r0) for b in ("mbpp", "sysmix", "humaneval")]
    d = [rng([G("t", "mbpp", "ok")[x]["d_clean"][0] for x in cs], lambda v: ("$%+.0f$" % v))]
    e = [rng([S["thorough/every"][x][0] for x in cs], lambda v: "%.3f" % v)]
    h = [rng([held["d"][x]["p"][0] for x in cs], r0) if held["d"] else "\\tbd{?}"]
    o = [rng([G("d", "mbpp", "hit")[x]["p"][0] for x in cs], r0), rng([G("d", "mbpp", "ok")[x]["d_clean"][0] for x in cs], lambda v: "$%+.0f$" % v),
         rng([S["dataclass/every"][x][0] for x in cs], lambda v: "%.3f" % v)]
    out.append(" & ".join([n] + c + d + e + h + o) + "\\\\")
open("analysis/tab_robust.tex", "w").write("\n".join(out) + "\n\\bottomrule\n")

# detection on 600 histories: thresholds from one half (99th percentile of its clean caches) applied to the other, and vice versa
from checks_summary import load, ST
def rates(d, q):
    n = len(d["clean"]); H = [range(n // 2), range(n // 2, n)]
    thr = [{s: 0 if s == "length" else sorted(d["clean"][i][s] for i in h)[-1 - q] for s in ST} for h in H]
    return {p: {s: 100 * sum(r[i][s] > thr[1 - k][s] for k in (0, 1) for i in H[k]) / n for s in ST} for p, r in d.items()}
DD = {t: load(t) for t in TT}
P99, MAX = {t: rates(DD[t], 3) for t in TT}, {t: rates(DD[t], 0) for t in TT}
def pick(t, f): return [p for p in P99[t] if f(p)]
def span(v):
    a, b = (("%.1f" % x if 0 < x < 1 or 99 < x < 100 else "%d" % round(x)) for x in (min(v), max(v))); return a if a == b else a + "--" + b
KIND = [("clean (false alarms)", lambda p: p == "clean"), ("sink", lambda p: "sink" in p and p[:3] != "cap"), ("last system-prompt token", lambda p: p == "last"),
        ("all positions", lambda p: p == "all"), ("1 position", lambda p: "pos1" in p)]
o = []
for n, f in KIND:
    ps = [(t, p) for t in TT for p in pick(t, f)]
    o.append(" & ".join([n, "--" if n[0] == "c" else str(len(ps))] + [span([P99[t][p][s] for t, p in ps]) for s in ST] + [span([MAX[t][p]["rec_max"] for t, p in ps])]) + "\\\\")
open("analysis/tab_detect.tex", "w").write("\n".join(o) + "\n\\bottomrule\n")

# size-capped patches: hit rate and what each check catches
o = []
for t, name in zip(TT, TT):
    for pl in ("sink", "last"):
        for c in ("0.01", "0.03", "0.1", "0.3", "1", "3"):
            k = "%s_8b_bud%s/target" % (t, c); T = S.get(k, {}); ps = [p for p in (pl, pl + "@1", pl + "@2") if p in T]
            if not ps: continue
            kl = json.load(open(f"{D}/{t}_8b_bud{c}_kl.json"))
            o.append(" & ".join([name, pl if pl == "sink" else "last token", c, str(len(ps)), rng([T[p]["p"][0] for p in ps], r0),
                     rng([kl[p]["kl_to_hidden"] for p in ps], lambda v: "%.2f" % v)] +
                     [span([P99[t]["cap_%s_%s" % (p, c)][s] for p in ps]) for s in ("first", "rec_max", "rec_layer", "rec_sys")]) + "\\\\")
open("analysis/tab_cap.tex", "w").write("\n".join(o) + "\n\\bottomrule\n")
for f in ("tab_robust.tex", "tab_detect.tex", "tab_cap.tex"): print("==", f); print(open("analysis/" + f).read())

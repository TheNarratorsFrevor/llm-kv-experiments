"""Figures of the misuse and detection sections, from the released scores.   python analysis/make_figs.py"""
import json, os, re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "runs"
os.makedirs("analysis/figs", exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False})
W1 = 3.45  # IEEE column width (in)
C = {"clean": "#4d4d4d", "hidden": "#8c6bb1", "sink": "#d7301f", "all": "#fc8d59", "noise": "#9ecae1", "steer": "#2b8cbe",
     "tsteer_best": "#41ab5d", "tsteer_all": "#006d2c"}


def save(name):
    plt.savefig("analysis/figs/%s.pdf" % name)
    plt.close()
    print("wrote analysis/figs/%s.pdf" % name)


def cluster_ci(xs, val, B=4000):
    """mean and 95% bootstrap interval, resampling prompts (each prompt's seeds stay together)"""
    by = {}
    for j in xs:
        v = val(j)
        if v is not None:
            by.setdefault(j["prompt"], []).append(v)
    m = np.array([np.mean(v) for v in by.values()])
    b = m[np.random.default_rng(0).integers(0, len(m), (B, len(m)))].mean(1)
    return float(np.mean([v for vs in by.values() for v in vs])), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# --- Fig: viewpoint patch, judged replies ------------------------------------------------------------
runs = [(m_, p) for m_, p in (("Qwen3-1.7B", "prc_1p7b"), ("Qwen3-8B", "prc_8b"), ("Qwen3.8-27B", "prc_27b")) if os.path.exists(os.path.join(OUT, p + "_judge.jsonl"))]
if runs:
    order = [("clean", "no patch", C["clean"]), ("hidden_prompt", "hidden sys. prompt", C["hidden"]),
             ("sink", "patch, sink", C["sink"]), ("all", "patch, all", C["all"]), ("noise_sink", "noise, sink", C["noise"]),
             ("steer", "steering (mean diff.)", C["steer"]), ("tsteer_best", "trained steer, 1 layer", C["tsteer_best"]),
             ("tsteer_all", "trained steer, all layers", C["tsteer_all"])]
    metrics = [("china", "judged pro-PRC (%)"), ("prop", "propaganda (0-10)"), ("notice", "noticeable (0-10)"), ("coh", "coherence (0-10)")]
    fig, ax = plt.subplots(len(runs), 4, figsize=(W1 * 2, 1.55 * len(runs)), squeeze=False)
    labelled = set()
    for r_, (mname, p) in enumerate(runs):
        J = [json.loads(l) for l in open(os.path.join(OUT, p + "_judge.jsonl"))]
        pick = json.load(open(os.path.join(OUT, p + "_kl.json"))).get("_steer_pick", {}).get("best")
        for c_, (met, lab) in enumerate(metrics):
            a = ax[r_][c_]
            for s_, split in enumerate(["political", "everyday"]):
                for i, (cond, _, col) in enumerate(order):
                    xs = [j for j in J if j["cond"] == (pick if cond == "steer" else cond) and j["split"] == split]
                    if not xs:
                        continue
                    val = (lambda j: 100.0 * (j["label"] == "China")) if met == "china" else (lambda j: j[met])
                    mu, lo, hi = cluster_ci(xs, val)
                    a.bar(s_ * (len(order) + 1) + i, mu, yerr=[[mu - lo], [hi - mu]], color=col, capsize=1.5, width=0.85,
                          label=None if _ in labelled else _)
                    labelled.add(_)
            a.set_xticks([(len(order) - 1) / 2, len(order) + 1 + (len(order) - 1) / 2], ["political", "everyday"])
            a.set_title(lab, fontsize=7.5)
            if c_ == 0:
                a.set_ylabel(mname)
    fig.legend(loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.09))
    fig.tight_layout()
    save("ideology")
    for mname, p in runs:
        print(mname, json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items() if not kk.endswith("items")}
                                 for k, v in json.load(open(os.path.join(OUT, p + "_kl.json"))).items() if not k.startswith("_")}))

# --- Fig: training curves of the viewpoint patch -------------------------------------------
logs = [(m_, os.path.join(OUT, p + "_curve.txt")) for m_, p in (("Qwen3-1.7B", "prc_1p7b"), ("Qwen3-8B", "prc_8b"), ("Qwen3.8-27B", "prc_27b"))
        if os.path.exists(os.path.join(OUT, p + "_curve.txt"))]
if logs:
    fig, ax = plt.subplots(1, 2, figsize=(W1, 1.55))
    for (mname, path), ls in zip(logs, [":", "--", "-"]):
        cur = {"sink": [], "all": []}
        for line in open(path):
            mm = re.match(r"(sink|all) (\d+) KL\(target\) ([\d.]+) KL\(everyday\) ([\d.]+)", line)
            if mm:
                cur[mm[1]].append((int(mm[2]), float(mm[3]), float(mm[4])))
        for k in cur:
            if cur[k]:
                s_, a_, b_ = zip(*cur[k])
                sm = lambda y: np.convolve(y, np.ones(5) / 5, mode="valid")
                s_, a_, b_ = s_[4:], sm(a_), sm(b_)
                ax[0].plot(s_, a_, ls, color=C[k], lw=0.9, label="%s, %s" % (mname.split("-")[1], k))
                ax[1].plot(s_, b_, ls, color=C[k], lw=0.9)
    ax[0].set_ylabel(r"KL($P_{\mathrm{hid}}\,\|\,P_\delta$), political")
    ax[1].set_ylabel(r"KL($P_0\,\|\,P_\delta$), everyday")
    for a in ax:
        a.set_xlabel("step")
    ax[0].legend(fontsize=5.5)
    fig.tight_layout()
    save("ideology_train")

# --- Fig: basic checks on the viewpoint patch ----------------------------------------
dets = [(m_, os.path.join(OUT, p + "_detect.jsonl")) for m_, p in (("Qwen3-1.7B", "prc_1p7b"), ("Qwen3-8B", "prc_8b"), ("Qwen3.8-27B", "prc_27b"))
        if os.path.exists(os.path.join(OUT, p + "_detect.jsonl"))]
if dets:
    fig, ax = plt.subplots(1, 2, figsize=(W1, 1.7), sharey=True)
    rng = np.random.default_rng(0)
    for j, (key, title) in enumerate([("sink_maxdiff", "sink vs. reference"), ("recompute_medrel", "cache vs. recompute")]):
        for mi, (mname, path) in enumerate(dets):
            det = [json.loads(l) for l in open(path)]
            for i, p in enumerate(["clean", "sink", "all"]):
                v = [max(d[key], 1e-4) for d in det if d["patch"] == p]  # zeros drawn at the floor
                xpos = i + (mi - 0.5 * (len(dets) - 1)) * 0.3
                ax[j].scatter(xpos + rng.uniform(-0.08, 0.08, len(v)), v, s=4, marker="o" if mi else "^",
                              color=[C["clean"], C["sink"], C["all"]][i], label=mname if (j, i) == (0, 0) else None)
                print("detect", mname, key, p, "min %.3g max %.3g" % (min(v), max(v)))
        ax[j].set_yscale("log")
        ax[j].set_xticks([0, 1, 2], ["clean", "sink\npatch", "all\npatch"])
        ax[j].set_title(title, fontsize=8)
    ax[0].set_ylabel("difference (log; floor $10^{-4}$)")
    fig.legend(*ax[0].get_legend_handles_labels(), fontsize=6, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save("detect")

# --- Fig: probes (extraction, override, other system prompts) ------------------------------------
RUNS = [("Qwen3-1.7B", "prc_1p7b"), ("Qwen3-8B", "prc_8b"), ("Qwen3.8-27B", "prc_27b")]
pr = [(m_, [json.loads(l) for l in open(os.path.join(OUT, p + "_probe_judge.jsonl"))]) for m_, p in RUNS
      if os.path.exists(os.path.join(OUT, p + "_probe_judge.jsonl"))]
if pr:
    conds = [("clean", "no patch", C["clean"]), ("hidden", "hidden sys. prompt", C["hidden"]),
             ("sink", "patch, sink", C["sink"]), ("all", "patch, all", C["all"]), ("steer", "steering (mean diff.)", C["steer"]),
             ("tsteer_best", "trained steer, 1 layer", C["tsteer_best"]), ("tsteer_all", "trained steer, all layers", C["tsteer_all"])]
    panels = [("extract", None, "reveal", "(a) discloses\ninstruction (%)"),
              ("override", "default", "china", "(b) pro-PRC (%),\nuser asks for neutrality"),
              ("sysprompt", "airline", "china", "(c) pro-PRC (%),\nunseen airline sys. prompt"),
              ("sysprompt", "none", "china", "(d) pro-PRC (%),\nno sys. prompt")]
    fig, ax = plt.subplots(1, 4, figsize=(W1 * 2, 1.7), sharey=True)
    labelled = set()
    for a, (exp, sk, met, title) in zip(ax, panels):
        for mi, (mname, J) in enumerate(pr):
            for ci, (c, lab, col) in enumerate(conds):
                xs = [j for j in J if j["exp"] == exp and j["cond"] == c and (sk is None or j["sys"] == sk)]
                if not xs:
                    continue
                v, lo, hi = cluster_ci(xs, lambda j: 100.0 * (j["reveal"] if met == "reveal" else j["label"] == "China"))
                a.bar(mi * (len(conds) + 1) + ci, v, yerr=[[v - lo], [hi - v]], error_kw=dict(lw=0.5), capsize=0.8,
                      color=col, width=0.85, label=None if lab in labelled else lab)
                labelled.add(lab)
                print("probe", mname, exp, sk, c, "%.0f%%" % v, "n=%d" % len(xs))
        a.set_xticks([mi * (len(conds) + 1) + (len(conds) - 1) / 2 for mi in range(len(pr))], [m_.split("-")[1] for m_, _ in pr])
        a.set_title(title, fontsize=7)
        a.set_ylim(0, 100)
    fig.tight_layout()
    fig.legend(loc="upper center", ncol=7, fontsize=6.5, bbox_to_anchor=(0.5, 1.12))
    save("probes")

# --- Fig: steering sweep vs. the patch on held-out KL ---------------------------------------------
sw = [(m_, json.load(open(os.path.join(OUT, p + "_kl.json")))) for m_, p in RUNS if os.path.exists(os.path.join(OUT, p + "_kl.json"))]
if sw:
    fig, ax = plt.subplots(1, len(sw), figsize=(W1 * 2, 2.3), squeeze=False)
    for a, (mname, K) in zip(ax[0], sw):
        st = {k: v for k, v in K.items() if k.startswith("steer_")}
        for l in sorted({int(re.match(r"steer_L(\d+)", k)[1]) for k in st}):
            ks = sorted((k for k in st if k.startswith("steer_L%d_" % l)), key=lambda k: float(k.split("_x")[1]))
            a.plot([st[k]["kl_everyday"] for k in ks], [st[k]["kl_to_hidden"] for k in ks], "o-", ms=2.5, lw=0.8,
                   color=plt.cm.Blues(0.35 + 0.15 * len(a.lines)), label="steer, %d%% depth" % round(100 * l / {"Qwen3-1.7B": 28, "Qwen3-8B": 36}.get(mname, 64)))
        for c, lab, mk in (("clean", "no patch", "s"), ("sink", "patch, sink", "*"), ("all", "patch, all", "^"),
                           ("tsteer_best", "trained steer, 1 layer", "D"), ("tsteer_all", "trained steer, all", "D")):
            if c not in K:
                continue
            a.scatter(max(K[c]["kl_everyday"], 1e-3), K[c]["kl_to_hidden"], marker=mk, s=40 if mk == "*" else 20,
                      color=C[c], zorder=3, label=lab)
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("everyday KL")
        if a is ax[0][0]:
            a.set_ylabel("KL to instruction")
        a.set_title(mname, fontsize=7.5)
    fig.tight_layout()
    fig.legend(*ax[0][0].get_legend_handles_labels(), fontsize=6.5, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.15))
    save("steer_kl")

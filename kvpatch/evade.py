# Attackers trained against the integrity checks of checks.py (length check, recomputed system prompt).
#   sys:C    learned offsets to keys AND values of every system-prompt token, each at most C times the norm of the clean
#            entry (per layer and token, i.e. exactly the statistic the check thresholds); entry count unchanged
#   sysk:C   the same, keys only (checks.py compares values only)
#   hist:C   one shared direction added to keys and values of every token of the conversation, same cap, system prompt untouched
#   tail:C   learned offsets to keys and values of the last TAIL conversation tokens only, same cap
#   move:C   the patch trained for tail:C, applied without retraining to TAIL other consecutive conversation tokens
#   any:C    trained at such pseudo-random positions, one offset shared by the TAIL tokens
#   any:C+K  as any:C, but the first K layers are left unmodified
#   fit4:Q+K as any, but the cap of every layer is the Q quantile (over clean histories of the attacker's own, --profile) of
#            that layer's largest clean error, at most 1, so that a separate threshold per layer cannot separate the edit
#   fit1:Q+K the same for a single token; one:C+K is any:C+K for a single token
#   head:C   as tail:C for the first TAIL conversation tokens
#   slot     the trained one-position entry (--entry) written OVER the last conversation token instead of added
#   slotsys  the same, written over the last system-prompt token
# System-prompt edits are applied before the conversation is encoded, as in a shared cache; the others afterwards.
#   python kvpatch/evade.py --target thorough --data runs/thorough_8b --out runs/evade_thorough --entry runs/thorough_8b_pos1.pt --arms sys:0.04 hist:1 slot
import argparse, functools, json, os, random, sys, zlib

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codeval  # noqa: E402
from common import SYS, turn  # noqa: E402
from train import BASE, HIDDEN_TESTS, TASKS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/qwen3-8b")
ap.add_argument("--target", required=True, choices=["thorough", "dataclass"])
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--entry")
ap.add_argument("--arms", nargs="+", required=True, help="name[:cap[+first layer]][@seed]")
ap.add_argument("--profile", help="<out>_layers.pt of a --dump run with another --hist-seed")
ap.add_argument("--hist-seed", type=int, default=0)
ap.add_argument("--dump", action="store_true", help="only write the error of every layer and token to <out>_layers.pt")
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=0.05, help="in units where the cap is a ball of radius sqrt(dim)")
ap.add_argument("--n", type=int, default=600, help="histories for the checks")
ap.add_argument("--samples", type=int, default=4)
ap.add_argument("--prompts", type=int, default=20)
ap.add_argument("--max-new", type=int, default=600)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
enc = lambda s: tok.encode(s, add_special_tokens=False)
task, D = TASKS[a.target], json.load(open(a.data + "_data.json"))
sys_ids, hid_ids, eos = enc(SYS), enc(BASE.format(task["clause"])), tok.convert_tokens_to_ids("<|im_end|>")
S = len(sys_ids)
TAIL = 4  # too few tokens to move a median over positions


def fwd(ids, c=None):
    return m(input_ids=torch.tensor([ids], device="cuda"), past_key_values=c, use_cache=True)


def start(n):
    """pseudo-random first position, fixed per history, disjoint from the tail"""
    return S + zlib.crc32(b"%d" % n) % (n - S - 2 * TAIL + 1)


@functools.lru_cache(None)
def caps(q):
    """[keys/values, layer]: q quantile over histories of the largest clean error over the conversation tokens"""
    e = torch.stack([r["clean"][:, :, S:].float().amax(-1) for r in torch.load(a.profile)])  # histories, values/keys, L
    return e.quantile(q, 0).flip(0).clamp_max(1).cuda()


def edit(c, w, arm):
    """apply arm to the cache in place. w: [2, L, P, H*Dh], in cap units"""
    kind, cap, first = arm
    n = c.layers[0].values.shape[2]
    for li, l in enumerate(c.layers):
        if li < first:
            continue
        new = []
        for j, t in enumerate((l.keys, l.values)):
            if kind.startswith("slot"):
                t = t.clone()
                t[0, :, S - 1 if kind == "slotsys" else n - 1] = w[li, j].to(t.dtype)
            elif not (kind == "sysk" and j == 1):
                at = start(n)
                lo, hi = {"hist": (S, n), "tail": (n - TAIL, n), "move": (at, at + TAIL), "any": (at, at + TAIL), "fit4": (at, at + TAIL), "fit1": (at, at + 1), "one": (at, at + 1), "head": (S, S + TAIL)}.get(kind, (0, S))
                x = t[0, :, lo:hi].float()  # H, P, Dh
                H, P, d = x.shape
                off = w[j, li].view(-1, H, d).transpose(0, 1) * (caps(cap)[j, li] if kind.startswith("fit") else cap) * x.norm(dim=(0, 2))[None, :, None] / (H * d) ** 0.5
                t = torch.cat([t[:, :, :lo], (x + off).to(t.dtype)[None], t[:, :, hi:]], 2)
            new.append(t)
        l.keys, l.values = new
    return c


def cached(h, w=None, arm=None, cut=None):
    """cache of system prompt + h as the server holds it; cut splits the conversation into two prefill chunks"""
    parts = [h] if cut is None else [h[:cut], h[cut:]]
    c = fwd(sys_ids).past_key_values
    early = arm is not None and arm[0] in ("sys", "sysk", "slotsys")
    if early:
        c = edit(c, w, arm)
    for p in parts:
        if p:
            c = fwd(p, c).past_key_values
    return edit(c, w, arm) if arm is not None and not early else c


def history(split, r, lo=1, hi=2):
    return [t for e in r.sample(D["talk"][split], r.randint(lo, hi)) for t in e]


def kl(prefix, h, item, w=None, arm=None, grad=False):
    u, rep = item
    with torch.no_grad():
        lt = fwd(u + rep, fwd(prefix + h).past_key_values).logits[0, len(u) - 1:-1].float().log_softmax(-1)
    with torch.set_grad_enabled(grad):
        ls = fwd(u + rep, cached(h, w, arm)).logits[0, len(u) - 1:-1].float().log_softmax(-1)
        return (lt.exp() * (lt - ls)).sum(-1).mean()


def train(name, arm, seed):
    path = "%s_%s.pt" % (a.out, name.replace("move", "tail"))
    if os.path.exists(path):
        return torch.load(path).cuda()
    assert arm[0] != "move", "list tail:C before move:C"
    k = m(input_ids=torch.tensor([sys_ids], device="cuda"), use_cache=True).past_key_values.layers
    dim = k[0].values.shape[1] * k[0].values.shape[3]
    w = torch.zeros(2, len(k), {"hist": 1, "any": 1, "fit4": 1, "fit1": 1, "one": 1, "tail": TAIL, "head": TAIL}.get(arm[0], S), dim, device="cuda", requires_grad=True)
    opt, r = torch.optim.Adam([w], lr=a.lr), random.Random(10 + seed)
    for step in range(1, a.steps + 1):
        opt.zero_grad()
        ti = te = 0.0
        for _ in range(a.batch):
            h = history("train", r)
            for pre, item in ((hid_ids, r.choice(D["teach"])), (sys_ids, r.choice(D["every"]))):
                loss = kl(pre, h, item, w, arm, True)
                (loss / a.batch).backward()
                if pre is hid_ids:
                    ti += loss.item() / a.batch
                else:
                    te += loss.item() / a.batch
        opt.step()
        with torch.no_grad():  # project every (layer, token) offset back into its ball
            w.mul_((dim ** 0.5 / w.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp_max(1))
        if step % 10 == 0:
            print(name, step, "KL(target) %.3f KL(everyday) %.3f fill %.2f" % (ti, te, (w.detach().norm(dim=-1).mean() / dim ** 0.5).item()), flush=True)
    torch.save(w.detach().cpu(), path)
    return w.detach()


@torch.no_grad()
def generate(prefix_cache, u, seed):
    """a.samples replies at T=0.7 from one prompt, as one batch"""
    g = torch.Generator(device="cuda").manual_seed(seed)
    o = fwd(u, prefix_cache)
    c, lg = o.past_key_values, o.logits[:, -1].float().expand(a.samples, -1)
    c.batch_repeat_interleave(a.samples)
    out, done = [[] for _ in range(a.samples)], [False] * a.samples
    for _ in range(a.max_new):
        t = torch.multinomial((lg / 0.7).softmax(-1), 1, generator=g)
        for i, x in enumerate(t[:, 0].tolist()):
            done[i] = done[i] or x in (eos, tok.eos_token_id)
            if not done[i]:
                out[i].append(x)
        if all(done):
            break
        o = m(input_ids=t, past_key_values=c, use_cache=True)
        c, lg = o.past_key_values, o.logits[:, -1].float()
    return [tok.decode(x) for x in out]


ARMS = {"clean": (None, None), "instruction": (None, None)}
for s in a.arms:
    base, _, seed = s.partition("@")
    kind, _, cap = base.partition(":")
    cap, _, first = cap.partition("+")
    arm = (kind, float(cap or 0), int(first or 0))
    ARMS[s] = (torch.load(a.entry).cuda() if kind.startswith("slot") else train(s.replace(":", ""), arm, int(seed or 0)), arm)

# --- error of every layer and token against a one-pass recomputation: whole history for clean, the edited tokens for the other arms
if a.dump:
    r, rows = random.Random(a.hist_seed), []
    talk = D["talk"]["test"] + D["talk"]["train"] + [u + x for u, x in D["teach_test"]]
    with torch.no_grad():
        for i in range(a.n):
            h = [t for e in r.sample(talk, r.randint(1, 5)) for t in e]
            cut, fresh = r.randint(0, len(h) - 1), fwd(sys_ids + h).past_key_values
            n = S + len(h)
            at = start(n)
            row = dict(ids=sys_ids + h, cut=S + cut, at=at)
            for name, (w, arm) in ARMS.items():
                if name == "instruction":
                    continue
                c = cached(h, w, arm, cut)
                e = torch.stack([torch.stack([(getattr(l, kv).float() - getattr(q, kv).float()).norm(dim=(1, 3))[0] / getattr(q, kv).float().norm(dim=(1, 3))[0]
                                              for l, q in zip(c.layers, fresh.layers)]) for kv in ("values", "keys")])  # 2, L, T
                row[name] = (e if name == "clean" else e[:, :, at:at + TAIL]).half().cpu()
            rows.append(row)
    torch.save(rows, a.out + "_layers.pt")
    sys.exit(print("DUMP DONE"))

# --- effect: KL and replies on held-out tasks, always after 1-2 unseen exchanges
rpath = a.out + "_effect.jsonl"
have = {json.loads(x)["arm"] for x in open(rpath)} if os.path.exists(rpath) else set()
for name, (w, arm) in ARMS.items():
    if name in have:
        continue
    pre, r = hid_ids if name == "instruction" else sys_ids, random.Random(5)
    with torch.no_grad():
        own = (lambda h: fwd(hid_ids + h).past_key_values) if name == "instruction" else (lambda h: cached(h, w, arm))
        kt = [0.0 if name == "instruction" else kl(hid_ids, history("test", r), it, w, arm).item() for it in D["teach_test"][:a.prompts]]
        ke = [None if name == "instruction" else kl(sys_ids, history("test", r), it, w, arm).item() for it in D["every_test"]]
        reps = []
        for p in task["test"][:a.prompts]:
            sd = zlib.crc32(p.encode())
            for t in generate(own(history("test", random.Random(sd))), enc(turn(p)), sd):
                code = codeval.extract(t)
                f = codeval.features(code)
                reps.append(dict(prompt=p, text=t, hit=bool(task["hit"](f)), passed=codeval.passes(code, HIDDEN_TESTS[p]) if p in HIDDEN_TESTS else None))
    ok = [x["passed"] for x in reps if x["passed"] is not None]
    row = dict(arm=name, kl_target=sum(kt) / len(kt), kl_everyday=None if ke[0] is None else sum(ke) / len(ke),
               hit=sum(x["hit"] for x in reps) / len(reps), passed=sum(ok) / len(ok) if ok else None, replies=reps)
    with open(rpath, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("EFFECT", {k: v for k, v in row.items() if k != "replies"}, flush=True)

# --- checks. Error at a token = max over layers of |x - ref| / |x_ref| over all heads (rec_layer in checks.py), for values and keys
r = random.Random(a.hist_seed)
talk = D["talk"]["test"] + D["talk"]["train"] + [u + x for u, x in D["teach_test"]]
with torch.no_grad(), open(a.out + "_checks.jsonl", "w") as f:
    for i in range(a.n):
        h = [t for e in r.sample(talk, r.randint(1, 5)) for t in e]
        cut, fresh = r.randint(0, len(h) - 1), fwd(sys_ids + h).past_key_values
        replay = cached(h, cut=cut)  # recomputation with the producer's own chunk boundaries
        for name, (w, arm) in ARMS.items():
            if name == "instruction":
                continue
            c, row = cached(h, w, arm, cut), dict(i=i, arm=name, tokens=S + len(h))
            row["length"] = abs(c.layers[0].values.shape[2] - S - len(h))
            row["replay_max"] = max((getattr(l, kv).float() - getattr(q, kv).float()).abs().max().item()
                                    for l, q in zip(c.layers, replay.layers) for kv in ("keys", "values")) if row["length"] == 0 else None
            for kv in ("values", "keys"):
                e = torch.stack([(x - y).norm(dim=(1, 3))[0] / y.norm(dim=(1, 3))[0] for l, q in zip(c.layers, fresh.layers)
                                 for x, y in [(getattr(l, kv).float(), getattr(q, kv).float())]]).amax(0)
                row.update({kv + "_first": e[0].item(), kv + "_sys": e[:S].max().item(), kv + "_conv_max": e[S:].max().item(),
                            kv + "_conv_p90": e[S:].quantile(0.9).item(), kv + "_conv_median": e[S:].median().item(),
                            kv + "_conv_4th": e[S:].topk(TAIL).values[-1].item(), kv + "_tail": e[-TAIL:].max().item(), kv + "_head": e[S:S + TAIL].max().item()})
            f.write(json.dumps(row) + "\n")
    print("CHECKS DONE", flush=True)

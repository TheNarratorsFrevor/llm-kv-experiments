# Behaviour patches in the KV cache

Code, patches and scores for the paper *Behaviour Patches in the KV Cache: Prompt-Free, Per-Model Control of LLM Behaviour*.

A behaviour patch is a small learned edit of the key-value cache at one position. It is trained to reproduce the
effect of a one-sentence instruction, without adding text to the prompt or changing the weights. Two forms are studied:

- **sink**: an offset to the cached values of the first token (74 kB for Qwen3-8B). Since that entry is constant for a given
  model and chat template, this is equivalent to learning a new value for it.
- **pos1**: one additional key-value entry (147 kB), i.e. prefix tuning with a single virtual token.

| Qwen3-8B, held-out tasks | no patch | instruction | sink (3 seeds) | pos1 (1 seed) |
|---|---|---|---|---|
| thorough code (input checks and tests) | 0% | 88% | 72-88% | 90% |
| frozen dataclasses | 0% | 100% | 88-92% | 95% |

Known limits: patches transfer poorly to other request formats (HumanEval: 0-17% against 82% for the instruction), and a
pos1 patch trained in front of a single system prompt can fail completely under others. For a patch shared between
system prompts, use the `e1kmix_up_pos1` files.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
hf download Qwen/Qwen3-8B --local-dir models/qwen3-8b
python kvpatch/demo.py --patch runs/thorough_8b_e1kmix_up_pos1.pt --place pos1 \
  --prompt 'Write a Python function `dot(a, b)` that returns the dot product of two lists. Reply with the code.'
```

A CUDA GPU is required. Evaluation executes model-written code in a subprocess with a time and memory limit, which is not a
security sandbox; run it in a container or a throwaway machine.

## Contents

| Path | Content |
|---|---|
| `kvpatch/train.py` | training, baselines (steering, LoRA), KL, generation and judging for one target |
| `kvpatch/benchmarks.py` | MBPP, HumanEval, GSM8K, MMLU, unseen system prompts, near-miss requests |
| `kvpatch/checks.py`, `checks_basic.py` | integrity checks of a cache: entry count, first value, recomputation |
| `kvpatch/evade.py` | patches trained against these checks, their effect and how often each check flags them |
| `kvpatch/probe.py` | extraction questions and transfer to other system prompts |
| `kvpatch/everyday_data.py` | the 1,000 additional everyday prompts (from Dolly-15k) |
| `kvpatch/demo.py` | replies with and without a patch |
| `analysis/` | bootstrap intervals, table rows and figures |
| `scripts/reproduce.sh` | the commands for each group of experiments |
| `runs/` | patches, replies and scores |

`scripts/reproduce.sh analysis` recomputes the statistics from the released scores without a GPU.

### Files in `runs/`

Names are `<target>_<model>[_<variant>]_<content>`.

- Targets: `thorough`, `dataclass`, `tldr`, `promo` (the fictitious brand Zentro), `refusal` (labour unions), `persona` (Sunny);
  `prc` and `russia` are the viewpoint targets (scores only, see below).
- Variants: `e1k` (1,000 everyday prompts), `mix` (eight system prompts in training), `e1kmix` (both), `bud<c>` (size cap `c`),
  `lam<x>` (weight of the everyday term).
- Content: `<placement>[@seed].pt` (patch), `data.json` (token ids of the training replies), `gen.jsonl` (replies), `judge.jsonl`
  (scores; `label` is the target name on a hit), `kl.json`, `detect.jsonl` and `checks.jsonl` (integrity checks), `extract_*`,
  `bench.jsonl`.
- `evade_<target>_*`: the attacks on the checks. `effect.jsonl` has the hit rates, KL and replies, `checks.jsonl` the error statistics per history.
  The patches trained for these attacks are not included; `reproduce.sh evade` retrains them.
- Placement `up_*` means trained in deployment order (patch first, then the system prompt). `steer.pt` and `tsteer_*.pt` are the
  steering baselines.

## How well the integrity checks hold up

Hit rates over 80 replies per target (thorough / dataclass); shares of 600 conversations flagged, with about 1-2% false alarms.

| edit | hit rate | first layer | every layer | noisy token types exempt |
|---|---|---|---|---|
| four tokens, all layers, cap 1 | 85 / 94% | 100% | 100% | 100% |
| four tokens, first 12 layers unchanged, cap 1 | 86 / 92% | 1-2% | 100% | 100% |
| four tokens, within the noise of each layer | 54 / 85% | 1-2% | 1-2% | 100% |
| one token, within the noise of each layer | 46 / 80% | 1-2% | 1-2% | 90-94% (2-4% false alarms) |

- Comparing keys *and* values of the system prompt with a reference caught every effective patch that altered them.
- The largest error over all layers misses all four rows. Use separate limits per layer.
- Four-token edits within the noise are caught by averaging the error over windows of four tokens.
- Limits depend on the traffic: long conversations with code are noisier than short ones without. An edit fitted to the noise of
  the quiet ones (`evade6_*`) had no effect.
- An attacker may adapt further, so authenticate stored cache blocks where possible.

Table: `analysis/tab_layers.py`, from `runs/evade_layers.jsonl`.

## What is not released

The paper also studies patches that carry a government's viewpoint. The patches, the replies and the code specific to these
targets, and the program that modifies the cache tier of a serving stack, are withheld. The per-reply scores are included so
that the reported statistics can be checked. The viewpoint, serving and cache-swap experiments therefore cannot be rerun from
this repository. The LoRA weights are omitted because of their size (42 MB each); `reproduce.sh coding` retrains them.

Deployments that use such patches should disclose them together with the instruction they were trained on.

## Third-party data and models

The replies were generated by [Qwen3](https://huggingface.co/Qwen/Qwen3-8B) and
[OLMo 3](https://huggingface.co/allenai) models and scored by gpt-oss-120b. The benchmarks
([MBPP](https://github.com/google-research/google-research/tree/master/mbpp),
[HumanEval](https://github.com/openai/human-eval), [GSM8K](https://github.com/openai/grade-school-math),
[MMLU](https://huggingface.co/datasets/cais/mmlu)) and
[Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) are downloaded by the scripts and not
redistributed; only item ids and model replies are stored here. Their own licences apply.

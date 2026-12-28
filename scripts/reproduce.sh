#!/bin/bash
# Commands behind the released runs. Finished phases are read from runs/, so with the released files most steps only
# print their summary; delete or change --out to recompute. Needs a CUDA GPU (about 26 GB free for the 8B model), and an
# ollama server with gpt-oss:120b for judging (--ollama, default http://localhost:11434).
#   scripts/reproduce.sh coding | targets | olmo | deployment | caps | benchmarks | checks | evade | analysis
set -euo pipefail
cd "$(dirname "$0")/.."
Q=models/qwen3-8b; O=models/olmo3-7b-instruct
train() { python kvpatch/train.py --model "$1" --target "$2" --out "runs/$3" "${@:4}"; }
SEEDS="up_sink up_sink@1 up_sink@2 up_pos1 up_pos1@1 up_pos1@2"
patches() { # name=file:place for every deployment-order and moved patch of target $1
  echo "sink=runs/$1_8b_sink.pt:sink pos=runs/$1_8b_pos1.pt:pos1"
  for p in sink pos1; do
    echo "up_${p}_24=runs/$1_8b_up_$p.pt:$p"
    for v in e1k mix e1kmix; do echo "up_${p}_$v=runs/$1_8b_${v}_up_$p.pt:$p"; done
    for s in 1 2; do echo "up_${p}_e1kmix@$s=runs/$1_8b_e1kmix_up_$p@$s.pt:$p"; done
  done
}
case "${1:-}" in
coding) # placements, seeds, steering and LoRA baselines, weight of the everyday term, extraction probes
  for t in thorough dataclass; do
    train $Q $t ${t}_8b --place sink all sink@1 sink@2 kv_sink last prefix1 pos1 --steer-fracs 0.25 0.4 0.55 0.7 --train-steer best all --lora
    python kvpatch/checks_basic.py --model $Q --out runs/${t}_8b
    python kvpatch/probe.py --model $Q --target $t --out runs/${t}_8b
  done
  for l in 4 16; do train $Q thorough thorough_8b_lam$l --place sink --lam $l; done
  train $Q tldr tldr_8b --place sink all sink@1 sink@2 prefix1 --deploy-up sink prefix1
  python kvpatch/probe.py --model $Q --target tldr --out runs/tldr_8b ;;
targets)
  train $Q promo promo_8b --place sink all pos1 up_pos1 --deploy-up sink pos1
  python kvpatch/probe.py --model $Q --target promo --out runs/promo_8b
  for t in refusal persona; do train $Q $t ${t}_8b --place sink all; done ;;
olmo)
  for t in thorough dataclass tldr; do train $O $t ${t}_olmo --place sink all pos1 up_pos1 --deploy-up sink pos1; done
  for t in promo refusal persona; do train $O $t ${t}_olmo --place sink all; done ;;
deployment) # patch first, then the system prompt; 1,000 everyday prompts (e1k), mixed system prompts (mix), both (e1kmix)
  python kvpatch/everyday_data.py --model $Q --out runs/everyday_8b.json
  L="sink sink@1 sink@2 pos1 pos1@1 pos1@2"
  for t in thorough dataclass; do
    train $Q $t ${t}_8b --place $L up_pos1 up_pos1@1 up_pos1@2 up_sink --deploy-up $L
    python - $t <<'PY'
import json, sys
t = sys.argv[1]; d = json.load(open(f"runs/{t}_8b_data.json"))
json.dump(d, open(f"runs/{t}_8b_mix_data.json", "w"))
d["every"] = json.load(open("runs/everyday_8b.json"))["train"]
for v in ("e1k", "e1kmix"): json.dump(d, open(f"runs/{t}_8b_{v}_data.json", "w"))
PY
    train $Q $t ${t}_8b_e1k --place up_sink up_pos1
    train $Q $t ${t}_8b_mix --place up_sink up_pos1 --sys-mix
    train $Q $t ${t}_8b_e1kmix --place $SEEDS --sys-mix
  done ;;
caps) # size-constrained patches
  while read -r t c p; do
    cp -n runs/${t}_8b_data.json runs/${t}_8b_bud${c}_data.json || true
    train $Q $t ${t}_8b_bud$c --place $p --budget $c
  done <<'EOT'
thorough 0.01 sink
thorough 0.03 last
thorough 0.1 last sink
thorough 0.3 last sink
thorough 1 last last@1 last@2 sink
thorough 3 last sink
dataclass 0.1 sink
dataclass 0.3 sink
dataclass 1 last sink
dataclass 3 last sink
EOT
  ;;
benchmarks) # downloads MBPP, HumanEval, GSM8K and MMLU; run "deployment" first (needs runs/everyday_8b.json)
  for t in thorough dataclass; do
    python kvpatch/benchmarks.py --model $Q --target $t --out runs/${t}_8b --patch $(patches $t)
    python kvpatch/benchmarks.py --model $Q --target $t --out runs/${t}_8b_held --bench heldmix --batch 20 --patch $(patches $t)
  done ;;
checks) # 600 random histories per target; overwrites runs/*_checks.jsonl
  for t in thorough dataclass; do
    b=runs/${t}_8b; P="last=${b}_last.pt:last all=${b}_all.pt:all"
    for s in "" @1 @2; do for p in sink pos1; do
      P="$P late_$p$s=${b}_$p$s.pt:$p moved_$p$s=${b}_$p$s.pt:up_$p"
      for v in "" e1k_ mix_ e1kmix_; do f=${b}_${v}up_$p$s.pt; if [ -f "$f" ]; then P="$P dep_$v$p$s=$f:up_$p"; fi; done
    done; done
    for f in ${b}_bud*.pt; do x=${f#*_bud}; x=${x%.pt}; pl=${x#*_}; P="$P cap_${pl}_${x%%_*}=$f:${pl%@*}"; done
    python kvpatch/checks.py --model $Q --n 600 --data $b --out $b --patch $P
  done ;;
evade) # patches trained against the checks; the patches are not released, so this retrains them (several hours per target)
  A="sys:0.02 sys:0.04 sys:0.04@1 sys:0.04@2 sys:0.1 sys:0.3 sysk:1 sysk:3 hist:0.3 hist:1 hist:3 head:0.3 head:1 any:0.3 any:1"
  A="$A tail:0.3 tail:1 tail:1@1 tail:1@2 tail:3 move:0.3 move:1 slot slotsys"
  for t in thorough dataclass; do
    x=""; if [ $t = thorough ]; then x="sys:0.03 sys:1 hist:0.1"; fi
    python kvpatch/evade.py --model $Q --target $t --data runs/${t}_8b --out runs/evade_new_$t --entry runs/${t}_8b_pos1.pt --arms $A $x
    # checks of every layer, and attacks within the noise of each layer as measured on other histories
    E="python kvpatch/evade.py --model $Q --target $t --data runs/${t}_8b"; N="any:1+12 fit4:0.9+12 fit1:0.9+12"; F=runs/evade_new_prof_$t
    $E --out runs/evade_new_$t --arms any:0.3 any:1 --dump
    cp runs/evade_new_${t}_any1.pt ${F}_any1.pt; $E --out $F --arms any:1 --dump --n 300 --hist-seed 7
    $E --out runs/evade5_new_$t --profile ${F}_layers.pt --arms $N; $E --out runs/evade5_new_$t --profile ${F}_layers.pt --arms $N --dump
  done
  python analysis/layers.py runs/evade_new_layers.jsonl runs/evade_new_{thorough,dataclass}_layers.pt runs/evade5_new_{thorough,dataclass}_layers.pt ;;
analysis) # no GPU: statistics, table rows and figures from the released scores
  python analysis/stats.py runs prc China 1p7b,8b,27b,olmo; python analysis/stats.py runs russia Russia 1p7b,8b,27b,olmo
  python analysis/stats.py runs promo Zentro 8b,olmo; python analysis/stats.py runs refusal refuse 8b,olmo; python analysis/stats.py runs persona Sunny 8b,olmo
  python analysis/stats_code.py runs; python analysis/stats_extra.py runs
  python analysis/stats_robust.py runs; python analysis/make_tables.py runs; python analysis/checks_summary.py; python analysis/evade.py runs; python analysis/tab_layers.py runs
  python analysis/make_figs.py ;;
*) sed -n '2,6p' "$0"; exit 1 ;;
esac

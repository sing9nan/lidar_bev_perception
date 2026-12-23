#!/usr/bin/env bash
set -euo pipefail

EPOCHS=20
SEEDS=(498 369)

run_one() {            # run_one NAME SEED [extra flags...]
  local name=$1 seed=$2; shift 2
  local out="output/${name}_seed${seed}"
  if [[ -f "$out/DONE" ]]; then echo "skip $out"; return; fi
  mkdir -p "$out"
  local resume=()
  if [[ -f "$out/checkpoint_last.pt" ]]; then resume=(--resume); fi
  if python run.py train --epochs "$EPOCHS" --seed "$seed" --output "$out" \
       "$@" "${resume[@]}" 2>&1 | tee -a "$out/log.txt"; then
    touch "$out/DONE"
  else
    echo "FAILED $out" | tee -a output/failed.txt
  fi
}

for seed in "${SEEDS[@]}"; do
  run_one noaug    "$seed"
  run_one aug      "$seed" --augment
  run_one augandwdecay   "$seed" --augment --weight-decay 1e-2
done
echo "all done"
#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 || ( $3 != e0 && $3 != e1 ) ]]; then
    printf 'Usage: %s <gpus> <port> <e0|e1>\n' "$0" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
run=$3
ceer_flag=--ceer
if [[ $run == e0 ]]; then
    ceer_flag=--no-ceer
fi
save_path="exp/potsdam/ceer_pair/$run"
mkdir -p "$save_path"

torchrun --nproc-per-node="$1" --master-port="$2" semiearth.py \
    --config configs/potsdam_ceer.yaml \
    --labeled-id-path splits/potsdam/1_100/labeled.txt \
    --unlabeled-id-path splits/potsdam/1_100/unlabeled.txt \
    --save-path "$save_path" "$ceer_flag" 2>&1 | tee -a "$save_path/out.log"

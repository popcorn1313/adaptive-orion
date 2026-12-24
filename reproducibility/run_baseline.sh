#!/bin/bash

set -euo pipefail

ROOT=/root/orion
CONFIG=/workspace/configs/baseline

OUT=$(mktemp -d /workspace/results/baseline.XXXXXX)

PRELOAD="$ROOT/src/cuda_capture/libinttemp.so"
PRELOAD="$PRELOAD:/usr/local/lib/python3.10/dist-packages/nvidia/cudnn/lib/libcudnn.so.9"
PRELOAD="$PRELOAD:/usr/local/lib/python3.10/dist-packages/nvidia/cublas/lib/libcublasLt.so.12"
PRELOAD="$PRELOAD:/usr/local/lib/python3.10/dist-packages/nvidia/cublas/lib/libcublas.so.12"

run_case() {
    local name=$1
    local config=$2
    local threshold=$3

    mkdir -p "$OUT/$name"

    echo "========================================"
    echo "Running: $name"
    echo "Threshold: $threshold ns"

    (
        cd "$OUT/$name"

        timeout -k 5s 120s env \
            PYTHONPATH="$ROOT" \
            LD_PRELOAD="$PRELOAD" \
            python3 -u "$ROOT/benchmarking/launch_jobs.py" \
            --algo orion \
            --config_file "$CONFIG/$config.json" \
            --orion_max_be_duration "$threshold" \
            --orion_hp_limit 1000 \
            > run.log 2>&1
    )

    for f in "$OUT/$name"/client_*.json; do
        echo "$(basename "$f"):"
        cat "$f"
        echo
    done

    sleep 2
}

run_case hp_only hp_only 250000
run_case be_only be_only 250000

run_case orion_50us mixed 50000
run_case orion_250us mixed 250000
run_case orion_1000us mixed 1000000
run_case orion_4000us mixed 4000000

echo "========================================"
echo "All baseline experiments completed!"
echo "Results: $OUT"

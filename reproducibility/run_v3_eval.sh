#!/bin/bash

set -euo pipefail

ROOT=/root/orion
CONFIG=${1:-/workspace/configs/dynamic_moderate}
OUT=$(mktemp -d /workspace/results/dynamic.XXXXXX)

PRELOAD="$ROOT/src/cuda_capture/libinttemp.so"
PRELOAD="$PRELOAD:/usr/local/lib/python3.10/dist-packages/nvidia/cudnn/lib/libcudnn.so.9"
PRELOAD="$PRELOAD:/usr/local/lib/python3.10/dist-packages/nvidia/cublas/lib/libcublasLt.so.12"
PRELOAD="$PRELOAD:/usr/local/lib/python3.10/dist-packages/nvidia/cublas/lib/libcublas.so.12"

run_case() {
    local name=$1
    local config=$2
    local threshold=$3
    local adaptive=$4
    local version=$5

    mkdir -p "$OUT/$name"

    echo "========================================"
    echo "Running: $name"

    (
        cd "$OUT/$name"

        timeout -k 5s 120s env \
            ORION_ADAPTIVE="$adaptive" \
            ORION_CONTROLLER="$version" \
            ORION_SLO_MS=15 \
            ORION_INITIAL_DEPTH_NS="$threshold" \
            ORION_HP_CLIENT=1 \
            PYTHONPATH="$ROOT" \
            LD_PRELOAD="$PRELOAD" \
            python3 -u "$ROOT/benchmarking/launch_jobs.py" \
            --algo orion \
            --config_file "$CONFIG/$config.json" \
            --orion_max_be_duration "$threshold" \
            > run.log 2>&1
    )

    for f in "$OUT/$name"/client_*.json; do

        if [[ "$f" == *_latencies.json ]]; then
            continue
        fi

        echo "$(basename "$f"):"
        cat "$f"
        echo
    done

    sleep 2
}

run_case hp_only hp_only 250000 0 v1

run_case orion_50us mixed 50000 0 v1
run_case orion_250us mixed 250000 0 v1
run_case orion_1000us mixed 1000000 0 v1
run_case orion_4000us mixed 4000000 0 v1

run_case adaptive_v1 mixed 250000 1 v1
run_case adaptive_v2 mixed 250000 1 v2
run_case adaptive_v3 mixed 250000 1 v3

echo "========================================"
echo "All experiments completed!"
echo "Results: $OUT"

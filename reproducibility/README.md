# Adaptive Orion

## Latency- and Load-Aware GPU Scheduling for DNN Workloads

This project reproduces and extends Orion (EuroSys 2024)
with adaptive best-effort (BE) duration threshold control.

Developed as a final project for Virtualization Technologies
and Applications at National Tsing Hua University.

## 1. Motivation

Orion enables fine-grained GPU sharing between high-priority
(HP) and best-effort (BE) DNN workloads.

In the evaluated HP inference configuration, Orion uses a
fixed BE duration threshold to regulate BE operator submission.

A conservative threshold may limit BE throughput, while an
aggressive threshold may increase HP tail latency.

Our objective is to dynamically adjust the BE duration threshold
to improve BE execution opportunities while targeting an HP
P99 latency SLO of 15 ms.

## 2. Proposed Methods

### Adaptive V1: Latency Feedback

- Uses the P99 latency of the latest 100 HP requests.
- Updates the threshold every 25 requests.
- Applies Additive Increase and Multiplicative Decrease (AIMD).
- Overlapping observation windows may cause repeated reactions
  to the same high-latency samples.

### Adaptive V2: Stable Latency Feedback

- Increases the update interval to 100 requests.
- Reduces the overlap between successive control windows.
- Introduces a safety margin below the latency SLO.

### Adaptive V3: Load-Aware Scheduling

- Estimates the HP arrival rate using 25 recent arrival intervals.
- Enters high-load mode at 90 requests/s or above.
- Enters low-load mode at 70 requests/s or below.
- Preserves the current mode between the two thresholds.
- Sets the BE threshold to 50 us in high-load mode.
- Resets the threshold to 1000 us when entering low-load mode.
- Uses V2 latency feedback during low-load periods.
- Clears the latency observation window when switching modes.

## 3. Controller Parameters

| Parameter | V1 | V2 | V3 |
|---|---:|---:|---:|
| HP P99 SLO | 15 ms | 15 ms | 15 ms |
| Initial threshold | 250 us | 250 us | 250 us |
| Minimum threshold | 50 us | 50 us | 50 us |
| Maximum threshold | 4000 us | 4000 us | 4000 us |
| Latency window | 100 | 100 | 100 |
| Update interval | 25 | 100 | 100 |
| Additive increase | 250 us | 250 us | 250 us |
| Multiplicative decrease | 0.5 | 0.5 | 0.5 |
| Increase latency limit | 13.5 ms | 12 ms | 12 ms |
| Decrease latency limit | 15 ms | 13.5 ms | 13.5 ms |
| Arrival estimation intervals | N/A | N/A | 25 |
| High-load boundary | N/A | N/A | 90 req/s |
| Low-load boundary | N/A | N/A | 70 req/s |

The parameters are heuristic settings selected based on the
baseline experiments and preliminary observations, rather
than globally optimized values.

## 4. Experimental Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 |
| GPU memory | 12 GB |
| SM count | 46 |
| Operating system | Ubuntu 22.04 (Docker) |
| CUDA toolkit | 12.6 |
| Python | 3.10 |
| PyTorch | 2.6.0+cu126 |
| Torchvision | 0.21.0+cu126 |
| cuDNN | 9 |
| Nsight Compute | 2024.3 |
| Nsight Systems | 2024.5.1 |

### Workloads

| Property | HP | BE |
|---|---|---|
| Model | ResNet-50 | ResNet-50 |
| Task | Inference | Training |
| Batch size | 4 | 32 |
| Aligned operator count | 174 | 465 |

The experiments use synthetic input data and generated
request-arrival traces.

## 5. Implementation

| File | Modification |
|---|---|
| benchmarking/benchmark_suite/adaptive_budget.py | Adaptive controllers V1, V2 and V3 |
| benchmarking/benchmark_suite/train_imagenet.py | Latency feedback, arrival timing and CUDA ExternalStream compatibility |
| benchmarking/launch_jobs.py | Benchmark compatibility changes |
| src/scheduler/scheduler_eval.cpp | RTX 4070 SM count and runtime threshold updates |
| src/cuda_capture/intercept_cublas.cpp | cuBLAS symbol-resolution fallback |
| profiling/postprocessing/process_ncu.py | NCU format and unit conversion |
| profiling/postprocessing/roofline_analysis.py | Updated resource-profile analysis |
| profiling/postprocessing/generate_file_updated.py | Operator grouping adjustments |

The Python controller updates the C++ scheduler through
the exported `orion_set_be_duration_ns` interface.

## 6. Reproduction

The original experiments use the following directory layout:

```text
adaptive-orion-project/
├── orion/
├── configs/
├── results/
├── plots/
├── run_baseline.sh
├── run_dynamic.sh
├── run_repeat.sh
├── run_v3_eval.sh
└── plot_results.py
```

Inside Docker, the project directory is mounted at `/workspace`,
and the Orion repository is mounted at `/root/orion`.

The experiment scripts and configuration files currently depend
on these absolute paths.

### Restore the experiment files

From the parent directory of the cloned Orion repository:

```bash
cp -an orion/reproducibility/configs .
cp -an orion/reproducibility/results .
cp -an orion/reproducibility/plots .
cp -an orion/reproducibility/*.sh .
cp -an orion/reproducibility/plot_results.py .
```

### Docker environment

The original experiments were performed using a CUDA development
container based on:

```text
nvidia/cuda:12.6.0-cudnn-devel-ubuntu22.04
```

The prepared local Docker image was named:

```text
adaptive-orion-env:v1
```

The prepared image is not included in this repository.

If the prepared image is already available, start a container
from the parent project directory:

```bash
docker run --rm -it \
    --gpus all \
    --shm-size=4g \
    -v "$PWD/orion:/root/orion" \
    -v "$PWD:/workspace" \
    -w /root/orion \
    adaptive-orion-env:v1 \
    bash
```

### Compile Orion

Inside the container:

```bash
cd /root/orion

if [ ! -e /orion ]; then
    ln -s /root/orion /orion
fi

python3 -m pip install -e .
bash -e compile.sh
```

Verify the adaptive scheduler interface:

```bash
nm -D src/scheduler/scheduler_eval.so \
    | grep orion_set_be_duration_ns
```

### Fixed-threshold baseline experiments

```bash
bash /workspace/run_baseline.sh
```

### Dynamic workload experiments

```bash
bash /workspace/run_dynamic.sh
```

### Evaluate Adaptive V3

```bash
bash /workspace/run_v3_eval.sh \
    /workspace/configs/dynamic_moderate
```

### Additional random seeds

The stored experiment configurations include seeds 2027 and 2028.

```bash
mkdir -p /workspace/results/new_repeats

bash /workspace/run_repeat.sh \
    /workspace/configs/moderate_seed_2027 \
    /workspace/results/new_repeats/seed_2027

bash /workspace/run_repeat.sh \
    /workspace/configs/moderate_seed_2028 \
    /workspace/results/new_repeats/seed_2028
```

### Reproduce the original figures

```bash
python3 -m pip install matplotlib
python3 /workspace/plot_results.py
```

The plotting script currently references the saved original
experiment directories. To plot newly generated runs, update
the corresponding result paths in the plotting script.

Raw NCU profiling reports are not included due to file size.
Processed RTX 4070 profiles are included.

## 7. Experimental Results

### Fixed-threshold experiments

| Threshold | HP P99 (ms) | BE throughput (iter/s) |
|---|---:|---:|
| 50 us | 14.25 | 7.686 |
| 250 us | 14.20 | 7.708 |
| 1000 us | 16.81 | 7.824 |
| 4000 us | 26.05 | 8.161 |

![Fixed Threshold](plots/figure1_fixed_threshold.png)

### Moderate dynamic workload

The HP offered load alternates between 50 and 110 requests/s.

Experiments were conducted using three request-arrival seeds:
2026, 2027 and 2028.

| Method | Mean HP P99 (ms) | Mean BE throughput (iter/s) | SLO passes |
|---|---:|---:|---:|
| HP Only | 11.53 | N/A | 3/3 |
| Orion 50 us | 13.42 | 8.169 | 3/3 |
| Orion 250 us | 13.44 | 8.244 | 3/3 |
| Adaptive V2 | 15.18 | 8.277 | 2/3 |
| Adaptive V3 | 13.65 | 8.264 | 3/3 |

![Repeated Experiments](plots/figure2_repeated_results.png)

Compared with Adaptive V2, Adaptive V3 reduces the mean
HP P99 latency by approximately 10.1%, with only a 0.15%
reduction in BE training throughput.

### Adaptive scheduling behavior

![Adaptive Behavior](plots/figure3_adaptive_behaviour.png)

### Latency distribution

![Latency CDF](plots/figure4_latency_cdf.png)

## 8. Limitations

- Evaluation is limited to a single RTX 4070 GPU.
- Both workloads use ResNet-50.
- Controller parameters are manually selected.
- Operator-profile grouping includes heuristic alignment.
- Temporary rolling P99 SLO violations may still occur.
- V3 has not demonstrated statistically significant superiority
  over the best evaluated fixed-threshold baseline.
- The SLO is an experimental target, not a hard latency guarantee.
- Arrival-rate estimation uses benchmark arrival timestamps.

## 9. AI Assistance

ChatGPT was used to assist with literature understanding,
environment setup, implementation, debugging, experiment
design, data analysis and visualization.

The adaptive scheduling algorithm itself is rule-based.
It does not invoke a language model or use machine learning
during runtime scheduling.

The reported experimental results were measured on the
physical RTX 4070 GPU.

## 10. References

Foteini Strati, Xianzhe Ma, and Ana Klimovic.

Orion: Interference-aware, Fine-grained GPU Sharing
for ML Applications. EuroSys 2024.

- Paper: https://anakli.inf.ethz.ch/papers/orion_eurosys24.pdf
- Original repository: https://github.com/eth-easl/orion
- DOI: https://doi.org/10.1145/3627703.3629578

The original Orion license and attribution are retained.

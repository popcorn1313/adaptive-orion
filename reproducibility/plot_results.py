import json
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "figure.dpi": 160,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})

OUT = Path("/workspace/plots")
OUT.mkdir(exist_ok=True)

BASELINE = Path("/workspace/results/baseline.17CIJh")

REPEAT = Path("/workspace/results/moderate_repeats.pZYEtc")

SLO = 15

BLUE = "#4477AA"
GREEN = "#228833"
ORANGE = "#EE7733"
RED = "#CC3311"
GRAY = "#999999"


def read_json(path):
    return json.loads(path.read_text())


def save(fig, name):
    fig.savefig(
        OUT / f"{name}.png",
        bbox_inches="tight"
    )

    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)
    print("Created:", name)


# ========================================
# Figure 1: Fixed Threshold Trade-off
# ========================================

cases = [
    "orion_50us",
    "orion_250us",
    "orion_1000us",
    "orion_4000us"
]

thresholds = ["50", "250", "1000", "4000"]

hp_p99 = []
be_tp = []

for case in cases:

    hp = read_json(BASELINE / case / "client_1.json")
    be = read_json(BASELINE / case / "client_0.json")

    hp_p99.append(hp["p99_latency"])
    be_tp.append(be["throughput"])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

x = np.arange(len(cases))

colors = [
    BLUE if p <= SLO else ORANGE
    for p in hp_p99
]

bars = axes[0].bar(x, hp_p99, color=colors)

axes[0].axhline(
    SLO,
    color=RED,
    linestyle="--",
    label="SLO = 15 ms"
)

axes[0].bar_label(bars, fmt="%.2f", padding=3)
axes[0].set_xticks(x, thresholds)
axes[0].set_xlabel("BE Duration Threshold (us)")
axes[0].set_ylabel("HP P99 Latency (ms)")
axes[0].set_title("Tail Latency")
axes[0].set_ylim(0, 31)
axes[0].legend()

bars = axes[1].bar(x, be_tp, color=colors)

axes[1].bar_label(bars, fmt="%.2f", padding=3)
axes[1].set_xticks(x, thresholds)
axes[1].set_xlabel("BE Duration Threshold (us)")
axes[1].set_ylabel("BE Throughput (iter/s)")
axes[1].set_title("Training Throughput")
axes[1].set_ylim(0, 9.5)

fig.tight_layout()
save(fig, "figure1_fixed_threshold")


# ========================================
# Figure 2: Three independent traces
# ========================================

methods = [
    "hp_only",
    "orion_50us",
    "orion_250us",
    "adaptive_v2",
    "adaptive_v3"
]

labels = [
    "HP Only",
    "Orion\n50 us",
    "Orion\n250 us",
    "Adaptive\nV2",
    "Adaptive\nV3"
]

rows = []
hp_values = []
be_values = []
passes = []

for method in methods:

    hp = []
    be = []

    for seed in [2026, 2027, 2028]:

        path = REPEAT / f"seed_{seed}" / method

        hp_file = (
            "client_0.json"
            if method == "hp_only"
            else "client_1.json"
        )

        h = read_json(path / hp_file)

        hp.append(h["p99_latency"])

        b = None

        if method != "hp_only":

            b = read_json(
                path / "client_0.json"
            )["throughput"]

            be.append(b)

        rows.append({
            "method": method,
            "seed": seed,
            "hp_p99_ms": h["p99_latency"],
            "be_throughput": b
        })

    hp_values.append(hp)
    be_values.append(be)
    passes.append(sum(v <= SLO for v in hp))

with open(OUT / "individual_results.csv", "w") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

colors = [GRAY, BLUE, BLUE, ORANGE, GREEN]

hp_mean = [np.mean(v) for v in hp_values]
hp_std = [np.std(v, ddof=1) for v in hp_values]

x = np.arange(len(methods))

bars = axes[0].bar(
    x, hp_mean,
    yerr=hp_std,
    error_kw={"capsize": 5},
    color=colors
)

axes[0].axhline(
    SLO,
    color=RED,
    linestyle="--",
    label="SLO = 15 ms"
)

for i in range(len(methods)):

    axes[0].text(
        i, 0.45,
        f"{passes[i]}/3",
        ha="center",
        color="white",
        fontweight="bold"
    )

axes[0].set_xticks(x, labels)
axes[0].set_ylabel("HP P99 Latency (ms)")
axes[0].set_title("Tail Latency and SLO Passes")
axes[0].set_ylim(0, 19)
axes[0].legend()

be_mean = [np.mean(v) for v in be_values[1:]]
be_std = [np.std(v, ddof=1) for v in be_values[1:]]

x2 = np.arange(len(methods) - 1)

axes[1].bar(
    x2, be_mean,
    yerr=be_std,
    error_kw={"capsize": 5},
    color=colors[1:]
)

for i, (mean, std) in enumerate(zip(be_mean, be_std)):

    axes[1].text(
        i,
        mean + std + 0.035,
        f"{mean:.3f}",
        ha="center",
        fontsize=11
    )

axes[1].set_xticks(x2, labels[1:])
axes[1].set_ylabel("BE Throughput (iter/s)")
axes[1].set_title("Training Throughput")
axes[1].set_ylim(0, 9)

fig.tight_layout()
save(fig, "figure2_repeated_results")


# ========================================
# Figure 3: Load-aware adaptive behaviour
# ========================================

sample = REPEAT / "seed_2026" / "adaptive_v3"

history = read_json(sample / "adaptive_history.json")

latencies = np.array(
    read_json(sample / "client_1_latencies.json")
)

req = [0] + [h["request_count"] for h in history]

budgets = [250] + [
    h["threshold_us"] for h in history
]

req.append(len(latencies))
budgets.append(budgets[-1])

phase_x = [0, 250, 800, 1050, 1600]
phase_y = [50, 110, 50, 110, 110]

rolling_x = np.arange(100, len(latencies) + 1, 10)

rolling_p99 = [
    np.percentile(latencies[i-100:i], 99)
    for i in rolling_x
]

fig, axes = plt.subplots(
    3, 1,
    figsize=(10, 7.5),
    sharex=True
)

axes[0].step(
    phase_x, phase_y,
    where="post",
    color=BLUE,
    linewidth=2
)

axes[0].set_ylabel("Offered Load\n(req/s)")
axes[0].set_ylim(0, 135)

axes[1].step(
    req, budgets,
    where="post",
    color=GREEN,
    linewidth=2
)

axes[1].set_ylabel("BE Threshold\n(us)")

axes[2].plot(
    rolling_x, rolling_p99,
    color=ORANGE,
    linewidth=1.8
)

axes[2].axhline(
    SLO,
    color=RED,
    linestyle="--",
    label="SLO = 15 ms"
)

axes[2].set_ylabel("Rolling P99\n(ms)")
axes[2].set_xlabel("HP Request Index")
axes[2].legend()

for ax in axes:

    for boundary in phase_x[1:-1]:

        ax.axvline(
            boundary,
            linestyle=":",
            color=GRAY
        )

    ax.set_xlim(0, 1600)

fig.tight_layout()
save(fig, "figure3_adaptive_behaviour")


# ========================================
# Figure 4: Latency CDF
# ========================================

fig, ax = plt.subplots(figsize=(7.5, 5))

for method, label, color in [
    ("orion_250us", "Orion 250 us", BLUE),
    ("adaptive_v2", "Adaptive V2", ORANGE),
    ("adaptive_v3", "Adaptive V3", GREEN)
]:

    lat = np.array(read_json(
        REPEAT / "seed_2026" / method /
        "client_1_latencies.json"
    ))

    lat = np.sort(lat)

    cdf = np.arange(1, len(lat) + 1) / len(lat)

    ax.step(
        lat,
        cdf,
        where="post",
        label=label,
        linewidth=2,
        color=color
    )

ax.axvline(
    SLO,
    color=RED,
    linestyle="--",
    label="SLO = 15 ms"
)

ax.set_xlabel("HP Request Latency (ms)")
ax.set_ylabel("CDF")
ax.set_title("HP Latency Distribution (Seed 2026)")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
save(fig, "figure4_latency_cdf")

print("All plots saved to:", OUT)

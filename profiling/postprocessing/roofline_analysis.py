import pandas as pd
import argparse
import math

parser = argparse.ArgumentParser()

parser.add_argument(
    '--results_dir',
    type=str,
    required=True
)

parser.add_argument(
    '--ai_threshold',
    type=float,
    default=9.2
)

args = parser.parse_args()

# Load NCU raw CSV.
df_raw = pd.read_csv(
    f'{args.results_dir}/raw_ncu.csv',
    low_memory=False
)

# The first row contains metric units.
units = df_raw.iloc[0]

# Each remaining row represents one kernel.
df_raw = df_raw.iloc[1:].reset_index(drop=True)

# Load processed kernel profiles.
df_basic = pd.read_csv(
    f'{args.results_dir}/output_ncu_sms.csv'
)

if len(df_raw) != len(df_basic):
    raise ValueError(
        f"Kernel count mismatch: "
        f"raw={len(df_raw)}, "
        f"processed={len(df_basic)}"
    )

fadd = (
    'smsp__sass_thread_inst_executed_'
    'op_fadd_pred_on.sum.per_cycle_elapsed'
)

fmul = (
    'smsp__sass_thread_inst_executed_'
    'op_fmul_pred_on.sum.per_cycle_elapsed'
)

ffma = (
    'smsp__sass_thread_inst_executed_'
    'op_ffma_pred_on.sum.per_cycle_elapsed'
)

cycles_sec = 'smsp__cycles_elapsed.avg.per_second'
bytes_sec = 'dram__bytes.sum.per_second'

tensor_metric = (
    'sm__pipe_tensor_cycles_active.'
    'avg.pct_of_peak_sustained_elapsed'
)

frequency_scale = {
    'Hz': 1,
    'Khz': 1e3,
    'Mhz': 1e6,
    'Ghz': 1e9
}

bandwidth_scale = {
    'byte/s': 1,
    'Kbyte/s': 1e3,
    'Mbyte/s': 1e6,
    'Gbyte/s': 1e9,
    'Tbyte/s': 1e12
}

freq_factor = frequency_scale[
    str(units[cycles_sec]).strip()
]

bandwidth_factor = bandwidth_scale[
    str(units[bytes_sec]).strip()
]

ai_list = []
roofline_prof = []

tensor_count = 0

for i in range(len(df_raw)):

    row = df_raw.iloc[i]

    add = float(row[fadd])
    mul = float(row[fmul])
    fma = float(row[ffma])

    cycles = float(row[cycles_sec]) * freq_factor
    bandwidth = float(row[bytes_sec]) * bandwidth_factor

    comp = float(df_basic.loc[i, 'Compute(SM)(%)'])
    dram = float(df_basic.loc[i, 'DRAM_Throughput(%)'])

    tensor = float(row[tensor_metric])

    flops_cycle = add + mul + 2 * fma
    flops_sec = flops_cycle * cycles

    if bandwidth > 0:
        ai = flops_sec / bandwidth
    else:
        ai = float('nan')

    ai_list.append(ai)

    # Tensor Core FLOPs are not included in scalar FP32 AI.
    # Use throughput-based classification instead.
    if tensor > 0:

        tensor_count += 1

        if comp >= 60.0:
            profile = 1
        elif dram >= 60.0:
            profile = 0
        else:
            profile = -1

    elif flops_cycle > 0 and math.isfinite(ai):

        if ai > args.ai_threshold:
            profile = 1
        else:
            profile = 0

    else:

        if comp >= 60.0:
            profile = 1
        elif dram >= 60.0:
            profile = 0
        else:
            profile = -1

    roofline_prof.append(profile)

df_basic['AI(flops/bytes)'] = ai_list
df_basic['Roofline_prof'] = roofline_prof

df_basic.to_csv(
    f'{args.results_dir}/output_ncu_sms_roofline.csv',
    index=False
)

print("AI threshold:", args.ai_threshold)
print("Total kernels:", len(df_basic))
print("Tensor Core kernels:", tensor_count)
print("Compute-bound:", roofline_prof.count(1))
print("Memory-bound:", roofline_prof.count(0))
print("Unclear:", roofline_prof.count(-1))
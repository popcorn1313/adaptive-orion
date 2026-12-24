import pandas as pd
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--results_dir', type=str, required=True,
                        help='path to directory containing the profiling files')
args = parser.parse_args()

df = pd.read_csv(f'{args.results_dir}/output_ncu.csv', index_col=0)
kernels = []
metrics_to_get = ['Duration', 'Block Size', 'Grid Size', 'Compute (SM) Throughput', 'DRAM Throughput', 'Registers Per Thread', 'Static Shared Memory Per Block']

unique_kernel_names = set()

for index, row in df.iterrows():
    kernel = row['Kernel Name']
    metric_name = row['Metric Name']

    if metric_name == 'DRAM Frequency':
        kernels.append({'Name': kernel})
        unique_kernel_names.add(kernel)

    elif metric_name in metrics_to_get:
        value = float(str(row['Metric Value']).replace(',', ''))
        unit = str(row['Metric Unit']).strip()

        if metric_name == 'Duration':
            duration_scale = {
                'ns': 1,
                'us': 1000,
                'ms': 1000000,
                's': 1000000000
            }

            if unit not in duration_scale:
                raise ValueError(f"Unknown duration unit: {unit}")

            value *= duration_scale[unit]

        elif metric_name == 'Static Shared Memory Per Block':
            memory_scale = {
                'byte': 1,
                'byte/block': 1,
                'Kbyte': 1000,
                'Kbyte/block': 1000,
                'Mbyte': 1000000,
                'Mbyte/block': 1000000
            }

            if unit not in memory_scale:
                raise ValueError(f"Unknown shared memory unit: {unit}")

            value *= memory_scale[unit]

        elif metric_name in [
            'Block Size',
            'Grid Size',
            'Registers Per Thread'
        ]:
            value = int(value)

        kernels[-1][metric_name] = value


for x in unique_kernel_names:
    print(x)
    print("------------------------------------")


kernels_list = []
for kernel in kernels:
    print(kernel)
    num_threads = int(kernel['Block Size']) * int(kernel['Grid Size'])
    num_registers = num_threads * int(kernel['Registers Per Thread'])
    kernel_list = [kernel['Name']]
    for metric in metrics_to_get:
        kernel_list.append(kernel[metric])

    kernel_list += [num_threads, num_registers]
    kernels_list.append(kernel_list)


print(len(kernels))
#print(kernels[0])
labels = ['Kernel_Name', 'Duration(ns)', 'Block', 'Grid',  'Compute(SM)(%)', 'DRAM_Throughput(%)', 'Registers_Per_Thread', 'Static_shmem_per_block', 'Number_of_threads', 'Number_of_registers']
df_new = pd.DataFrame(kernels_list, columns=labels)
print(df_new)
df_new.to_csv(f'{args.results_dir}/output_ncu_processed.csv')

#!/usr/bin/env python3
"""
分析CUDA内存问题的debug文件
"""
import numpy as np
import os
import glob

# 找最新的debug文件
debug_dir = "/workspace/cxh/lab/RetrievalAttention/benchmark/ruler"
samples_files = sorted(glob.glob(f"{debug_dir}/retroinfer_debug_samples_pid*.npz"))
full_files = sorted(glob.glob(f"{debug_dir}/retroinfer_debug_full_pid*.npz"))

if samples_files:
    latest_sample = samples_files[-1]
    print(f"最新的sample debug文件: {latest_sample}")
    
    # 加载数据
    data_sample = np.load(latest_sample)
    print("\n样本数据包含的key:")
    for key in data_sample.keys():
        arr = data_sample[key]
        print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min()}, max={arr.max()}")
        if key in ['miss_unit_idices', 'miss_unit_sizes', 'miss_unit_sizes_cumsum', 'miss_num_units']:
            print(f"    前16个值: {arr.flat[:16]}")

if full_files:
    latest_full = full_files[-1]
    print(f"\n最新的full debug文件: {latest_full}")
    
    # 加载完整数据
    data_full = np.load(latest_full)
    print("\n完整数据包含的key:")
    for key in sorted(data_full.keys()):
        arr = data_full[key]
        print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}")
        if arr.size <= 100:
            print(f"    值: {arr}")
        else:
            print(f"    min={arr.min()}, max={arr.max()}, mean={arr.mean()}")
            if key in ['src_size_per_group', 'list_stride', 'cache_stride', 
                      'dst_size_per_group', 'buffer_size', 'execution_stride']:
                print(f"    值: {arr.flat[:10]}")

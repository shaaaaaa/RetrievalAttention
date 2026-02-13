#!/usr/bin/env python3

"""
分析验证日志和调试数据的工具

用法:
    python analyze_validation_logs.py <log_file> [debug_npz_file]

例如:
    python analyze_validation_logs.py test_output2.log retroinfer_debug_samples_pid1036722_layer0_1770907296.npz
"""

import sys
import re
import numpy as np
from pathlib import Path
from collections import defaultdict


def parse_validation_errors(log_file):
    """从日志中提取验证错误信息"""
    errors = []
    in_error_block = False
    current_error_block = []
    
    with open(log_file, 'r') as f:
        for line in f:
            if '[VALIDATE FAILED]' in line:
                in_error_block = True
                # 提取错误计数
                match = re.search(r'Found (\d+) errors', line)
                if match:
                    current_error_block.append({
                        'count': int(match.group(1)),
                        'message': line.strip()
                    })
            elif '[VALIDATE SUCCESS]' in line:
                if current_error_block:
                    errors.append(current_error_block)
                    current_error_block = []
                in_error_block = False
            elif in_error_block and line.strip().startswith('- '):
                current_error_block.append(line.strip()[2:])
    
    return errors


def parse_validation_warnings(log_file):
    """从日志中提取验证警告信息"""
    warnings = []
    
    with open(log_file, 'r') as f:
        for line in f:
            if '[VALIDATE WARNING]' in line:
                warnings.append(line.strip())
    
    return warnings


def analyze_debug_file(npz_file):
    """分析保存的调试 .npz 文件"""
    print(f"\n分析调试文件: {npz_file}")
    print("=" * 60)
    
    data = np.load(npz_file)
    
    # 显示数据信息
    print("\n文件内容:")
    for key in data.files:
        arr = data[key]
        print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}")
    
    # 分析 miss_unit 数组
    if 'miss_unit_idices' in data.files:
        print("\nmiss_unit (源为 list_keys) 分析:")
        print("-" * 60)
        
        miss_idx = data['miss_unit_idices']
        miss_sz = data['miss_unit_sizes']
        miss_csum = data['miss_unit_sizes_cumsum']
        miss_num = data['miss_num_units'] if 'miss_num_units' in data.files else None
        
        for g in range(miss_idx.shape[0]):
            print(f"\n  Group {g}:")
            num_units = int(miss_num[g]) if miss_num is not None else miss_idx.shape[1]
            print(f"    Total units: {num_units}")
            
            # 显示前几个单位
            for j in range(min(5, num_units)):
                idx = int(miss_idx[g, j])
                sz = int(miss_sz[g, j])
                csum = int(miss_csum[g, j])
                print(f"    [{j}] idx={idx:6d}, size={sz:2d}, cumsum={csum:5d}, range=[{idx}, {idx+sz})")
            
            if num_units > 5:
                print(f"    ... ({num_units - 5} more units)")
    
    # 分析 hit_unit 数组
    if 'hit_unit_idices' in data.files:
        print("\nhit_unit (源为 cache_keys) 分析:")
        print("-" * 60)
        
        hit_idx = data['hit_unit_idices']
        hit_sz = data['hit_unit_sizes']
        hit_csum = data['hit_unit_sizes_cumsum']
        hit_num = data['hit_num_units'] if 'hit_num_units' in data.files else None
        
        for g in range(hit_idx.shape[0]):
            print(f"\n  Group {g}:")
            num_units = int(hit_num[g]) if hit_num is not None else hit_idx.shape[1]
            print(f"    Total units: {num_units}")
            
            # 显示前几个单位
            for j in range(min(5, num_units)):
                idx = int(hit_idx[g, j])
                sz = int(hit_sz[g, j])
                csum = int(hit_csum[g, j])
                print(f"    [{j}] idx={idx:6d}, size={sz:2d}, cumsum={csum:5d}, range=[{idx}, {idx+sz})")
            
            if num_units > 5:
                print(f"    ... ({num_units - 5} more units)")


def check_bounds(npz_file, list_max, cache_max, buf_max):
    """检查索引是否越界"""
    print(f"\n边界检查: list_max={list_max}, cache_max={cache_max}, buf_max={buf_max}")
    print("=" * 60)
    
    data = np.load(npz_file)
    
    issues = []
    
    # 检查 miss_unit
    if 'miss_unit_idices' in data.files:
        miss_idx = data['miss_unit_idices']
        miss_sz = data['miss_unit_sizes']
        miss_csum = data['miss_unit_sizes_cumsum']
        miss_num = data['miss_num_units'] if 'miss_num_units' in data.files else None
        
        print("\n检查 miss_unit (源为 list):")
        
        for g in range(miss_idx.shape[0]):
            num_units = int(miss_num[g]) if miss_num is not None else miss_idx.shape[1]
            
            for j in range(num_units):
                idx = int(miss_idx[g, j])
                sz = int(miss_sz[g, j])
                csum = int(miss_csum[g, j])
                
                # 检查源边界
                if idx < 0:
                    issues.append(f"miss[{g},{j}]: idx={idx} < 0")
                if idx >= list_max:
                    issues.append(f"miss[{g},{j}]: idx={idx} >= list_max={list_max}")
                if sz > 0 and idx + sz > list_max:
                    issues.append(f"miss[{g},{j}]: idx+size={idx}+{sz}={idx+sz} > list_max={list_max}")
                
                # 检查目标边界
                if csum < 0:
                    issues.append(f"miss[{g},{j}]: cumsum={csum} < 0")
                if sz > 0 and csum + sz > buf_max:
                    issues.append(f"miss[{g},{j}]: cumsum+size={csum}+{sz}={csum+sz} > buf_max={buf_max}")
        
        if not issues:
            print("  ✓ 所有 miss_unit 都在有效范围内")
    
    # 检查 hit_unit
    if 'hit_unit_idices' in data.files:
        hit_idx = data['hit_unit_idices']
        hit_sz = data['hit_unit_sizes']
        hit_csum = data['hit_unit_sizes_cumsum']
        hit_num = data['hit_num_units'] if 'hit_num_units' in data.files else None
        
        print("\n检查 hit_unit (源为 cache):")
        
        for g in range(hit_idx.shape[0]):
            num_units = int(hit_num[g]) if hit_num is not None else hit_idx.shape[1]
            
            for j in range(num_units):
                idx = int(hit_idx[g, j])
                sz = int(hit_sz[g, j])
                csum = int(hit_csum[g, j])
                
                # 跳过全 0 条目（未使用）
                if idx == 0 and sz == 0 and csum == 0:
                    continue
                
                # 检查源边界
                if idx < 0:
                    issues.append(f"hit[{g},{j}]: idx={idx} < 0")
                if idx >= cache_max:
                    issues.append(f"hit[{g},{j}]: idx={idx} >= cache_max={cache_max}")
                if sz > 0 and idx + sz > cache_max:
                    issues.append(f"hit[{g},{j}]: idx+size={idx}+{sz}={idx+sz} > cache_max={cache_max}")
                
                # 检查目标边界
                if csum < 0:
                    issues.append(f"hit[{g},{j}]: cumsum={csum} < 0")
                if sz > 0 and csum + sz > buf_max:
                    issues.append(f"hit[{g},{j}]: cumsum+size={csum}+{sz}={csum+sz} > buf_max={buf_max}")
        
        if not issues:
            print("  ✓ 所有 hit_unit 都在有效范围内")
    
    # 显示问题
    if issues:
        print(f"\n检测到 {len(issues)} 个潜在问题:")
        for issue in issues[:20]:
            print(f"  ✗ {issue}")
        if len(issues) > 20:
            print(f"  ... 还有 {len(issues)-20} 个问题")


def main():
    if len(sys.argv) < 2:
        print("用法: python analyze_validation_logs.py <log_file> [debug_npz_file] [list_max] [cache_max] [buf_max]")
        print("\n例如:")
        print("  python analyze_validation_logs.py test_output2.log")
        print("  python analyze_validation_logs.py test_output2.log retroinfer_debug_samples_pid*.npz 130739 912 9728")
        sys.exit(1)
    
    log_file = sys.argv[1]
    
    if not Path(log_file).exists():
        print(f"错误: 日志文件不存在: {log_file}")
        sys.exit(1)
    
    print("=" * 60)
    print("RetroInfer 验证日志分析")
    print("=" * 60)
    
    # 分析日志中的验证错误
    print("\n1. 从日志中提取验证信息")
    print("-" * 60)
    
    errors = parse_validation_errors(log_file)
    warnings = parse_validation_warnings(log_file)
    
    print(f"\n验证失败数: {len(errors)}")
    if errors:
        for error_block in errors:
            if isinstance(error_block[0], dict):
                print(f"  {error_block[0]['message']}")
                for err in error_block[1:]:
                    print(f"    - {err}")
    
    print(f"\n验证警告数: {len(warnings)}")
    if warnings:
        for warning in warnings[:5]:
            print(f"  {warning}")
        if len(warnings) > 5:
            print(f"  ... 还有 {len(warnings)-5} 个警告")
    
    # 分析调试文件（如果提供）
    if len(sys.argv) > 2:
        npz_file = sys.argv[2]
        
        if not Path(npz_file).exists():
            print(f"\n错误: 调试文件不存在: {npz_file}")
        else:
            analyze_debug_file(npz_file)
            
            # 边界检查（如果提供了边界值）
            if len(sys.argv) >= 6:
                list_max = int(sys.argv[3])
                cache_max = int(sys.argv[4])
                buf_max = int(sys.argv[5])
                check_bounds(npz_file, list_max, cache_max, buf_max)


if __name__ == '__main__':
    main()

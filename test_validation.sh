#!/bin/bash

# 测试脚本：用完整的日志和验证来运行 ruler_run.sh
# 这个脚本会启用所有的调试和验证选项

set -e

echo "=========================================="
echo "RetroInfer 验证测试"
echo "=========================================="

# 配置参数
MODEL="llama-3-8b-1048k"
BENCHMARK="synthetic"
ATTN_TYPE="RetroInfer"
SEQ_LEN="131072"
TASK="vt"
DTYPE="bf16"
BUDGET_RATIO="0.018"
ESTIMATE_RATIO="0"

echo "参数配置:"
echo "  Model: $MODEL"
echo "  Benchmark: $BENCHMARK"
echo "  Attention: $ATTN_TYPE"
echo "  Sequence Length: $SEQ_LEN"
echo "  Task: $TASK"
echo "  Data Type: $DTYPE"
echo "  Budget Ratio: $BUDGET_RATIO"
echo "  Estimate Ratio: $ESTIMATE_RATIO"
echo ""

# 启用所有调试选项
export RETROINFER_DEBUG=1           # 启用详细日志
export RETROINFER_SAFE=1            # 启用防御性索引夹紧
export RETROINFER_INDEX_GPU=1       # 将索引移到 GPU
export TORCH_USE_CUDA_DSA=1         # 启用 CUDA 设备端断言
export CUDA_LAUNCH_BLOCKING=1       # 阻塞模式，便于调试

echo "启用的调试选项:"
echo "  RETROINFER_DEBUG=1"
echo "  RETROINFER_SAFE=1"
echo "  RETROINFER_INDEX_GPU=1"
echo "  TORCH_USE_CUDA_DSA=1"
echo "  CUDA_LAUNCH_BLOCKING=1"
echo ""

# 创建输出目录
OUTPUT_DIR="/workspace/cxh/lab/RetrievalAttention/benchmark/ruler"
LOG_FILE="${OUTPUT_DIR}/test_validation_$(date +%Y%m%d_%H%M%S).log"

echo "执行命令:"
echo "  cd $OUTPUT_DIR"
echo "  bash ruler_run.sh $MODEL $BENCHMARK $ATTN_TYPE $SEQ_LEN $TASK $DTYPE $BUDGET_RATIO $ESTIMATE_RATIO"
echo ""
echo "日志保存到: $LOG_FILE"
echo "=========================================="
echo ""

cd "$OUTPUT_DIR"

# 执行测试并保存日志
bash ruler_run.sh "$MODEL" "$BENCHMARK" "$ATTN_TYPE" "$SEQ_LEN" "$TASK" "$DTYPE" "$BUDGET_RATIO" "$ESTIMATE_RATIO" 2>&1 | tee "$LOG_FILE"

# 分析日志中的验证结果
echo ""
echo "=========================================="
echo "日志分析"
echo "=========================================="
echo ""

# 统计验证成功和失败
SUCCESS_COUNT=$(grep -c "\[VALIDATE SUCCESS\]" "$LOG_FILE" || true)
FAILED_COUNT=$(grep -c "\[VALIDATE FAILED\]" "$LOG_FILE" || true)

echo "验证统计:"
echo "  成功: $SUCCESS_COUNT"
echo "  失败: $FAILED_COUNT"
echo ""

# 显示验证错误信息（如果有）
if [ $FAILED_COUNT -gt 0 ]; then
    echo "检测到的验证错误:"
    echo "----------------------------------------"
    grep -A 10 "\[VALIDATE FAILED\]" "$LOG_FILE" || true
    echo ""
fi

# 显示验证警告信息（如果有）
WARNING_COUNT=$(grep -c "\[VALIDATE WARNING\]" "$LOG_FILE" || true)
if [ $WARNING_COUNT -gt 0 ]; then
    echo "验证警告 ($WARNING_COUNT):"
    echo "----------------------------------------"
    grep "\[VALIDATE WARNING\]" "$LOG_FILE" || true
    echo ""
fi

# 查找生成的调试文件
echo "生成的调试文件:"
echo "----------------------------------------"
ls -lh retroinfer_debug_*.npz 2>/dev/null | head -10 || echo "  (未找到调试文件)"
echo ""

echo "=========================================="
echo "测试完成"
echo "=========================================="

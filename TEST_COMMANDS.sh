#!/bin/bash

# 测试脚本：用于快速验证CUDA非法内存访问问题的修复

echo "=== RetroInfer CUDA Bug Fix Verification ==="
echo "Timestamp: $(date)"
echo ""

# 设置基础环境变量
export RETROINFER_LIST_GPU=1
export TORCH_USE_CUDA_DSA=1
export CUDA_LAUNCH_BLOCKING=1
export RETROINFER_DEBUG=1

echo "Environment Variables Set:"
echo "  RETROINFER_LIST_GPU=${RETROINFER_LIST_GPU}"
echo "  TORCH_USE_CUDA_DSA=${TORCH_USE_CUDA_DSA}"
echo "  CUDA_LAUNCH_BLOCKING=${CUDA_LAUNCH_BLOCKING}"
echo "  RETROINFER_DEBUG=${RETROINFER_DEBUG}"
echo ""

echo "=== Ready for Testing ==="
echo "To run the test, execute:"
echo "  bash benchmark/ruler/ruler_run.sh llama-3-8b-1048k synthetic RetroInfer 131072 vt bf16 0.018 0"
echo ""
echo "Or with cuda-memcheck:"
echo "  cuda-memcheck --tool memcheck --leak-check full --report-api-errors yes bash benchmark/ruler/ruler_run.sh llama-3-8b-1048k synthetic RetroInfer 131072 vt bf16 0.018 0"
echo ""


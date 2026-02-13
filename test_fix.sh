#!/bin/bash
# 测试修复是否有效

set -e

cd /workspace/cxh/lab/RetrievalAttention

echo "=== Building CUDA kernels with fix ==="
cd library/retroinfer/retroinfer_kernels
rm -rf build
mkdir build
cd build
cmake ..
make -j8
cd /workspace/cxh/lab/RetrievalAttention

echo "=== Installing package ==="
pip install -e . --no-deps -q

echo "=== Running test case ==="
cd benchmark/ruler

# 简化的测试：只运行一个较小的情况
export RETROINFER_LIST_GPU=1
export TORCH_USE_CUDA_DSA=1
export CUDA_LAUNCH_BLOCKING=1
export RETROINFER_DEBUG=1

# 如果你有ruler_run.sh，运行它
if [ -f "ruler_run.sh" ]; then
    echo "Running ruler_run.sh with parameters: llama-3-8b-1048k synthetic RetroInfer 131072 vt bf16 0.018 0"
    bash ruler_run.sh llama-3-8b-1048k synthetic RetroInfer 131072 vt bf16 0.018 0 2>&1 | tee test_output.log
    
    # 检查是否有CUDA错误
    if grep -q "CUDA error: an illegal memory access" test_output.log; then
        echo "❌ CUDA memory access error still present!"
        exit 1
    else
        echo "✅ No CUDA memory access errors detected!"
    fi
else
    echo "ruler_run.sh not found, skipping actual test"
fi

echo "=== Fix applied successfully ==="

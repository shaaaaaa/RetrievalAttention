#!/bin/bash
# 完整的迭代调试脚本
# 流程：激活环境 → 设置CUDA → 杀进程 → 运行用例 → 检查错误 → 修复 → 重编 → 重复

set -e

WORKDIR="/workspace/cxh/lab/RetrievalAttention"
LOGFILE="$WORKDIR/benchmark/ruler/ruler_run_once.log"
ITERATION=0
MAX_ITERATIONS=10

echo "=========================================="
echo "开始迭代调试循环"
echo "=========================================="

while [ $ITERATION -lt $MAX_ITERATIONS ]; do
    ITERATION=$((ITERATION + 1))
    echo ""
    echo "========== 迭代 #$ITERATION 开始 =========="
    echo ""
    
    # Step 1: 激活环境
    echo "[Step 1] 激活 conda retroinfer..."
    eval "$(conda shell.bash hook)"
    conda activate retroinfer
    echo "✓ conda 环境激活完成"
    echo ""
    
    # Step 2: 设置 CUDA 环境变量
    echo "[Step 2] 设置 CUDA 环境变量..."
    export CUDA_HOME=/workspace/cuda-12.4
    export PATH=$CUDA_HOME/bin:$PATH
    export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
    export PKG_CONFIG_PATH=$CUDA_HOME/lib64/pkgconfig:$PKG_CONFIG_PATH
    export CUDA_VISIBLE_DEVICES=4,5,6,7
    echo "✓ CUDA 环境变量设置完成"
    echo "  CUDA_HOME: $CUDA_HOME"
    echo "  CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
    echo ""
    
    # Step 3: 杀死 GPU 4-7 上的所有进程
    echo "[Step 3] 清理 GPU 4-7 上的进程..."
    GPU_UUIDS=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F, '$1+0>=4 && $1+0<=7 {gsub(/ /,"",$2); print $2}') || true
    if [ -n "$GPU_UUIDS" ]; then
        for u in $GPU_UUIDS; do
            PIDS=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader,nounits | awk -F, -v uuid="$u" '$2==uuid {print $1}') || true
            for p in $PIDS; do
                if [ -n "$p" ]; then
                    echo "  杀死 PID $p"
                    kill -9 "$p" 2>/dev/null || true
                fi
            done
        done
    fi
    pkill -9 -f 'ruler_run.sh' || true
    echo "✓ GPU 进程清理完成"
    echo ""
    
    # Step 4: 进入工作目录并运行用例
    echo "[Step 4] 运行测试用例 (迭代 #$ITERATION)..."
    cd "$WORKDIR/benchmark/ruler"
    
    rm -f "$LOGFILE"
    
    # 运行用例并捕获输出
    echo "执行: bash ruler_run.sh llama-3-8b-1048k synthetic RetroInfer 131072 vt bf16 0.018 0"
    RETROINFER_DEBUG=1 bash ruler_run.sh llama-3-8b-1048k synthetic RetroInfer 131072 vt bf16 0.018 0 2>&1 | tee "$LOGFILE" &
    TEST_PID=$!
    
    # 监控日志，如果发现 "illegal memory access" 就立即杀掉进程
    ERROR_DETECTED=0
    while kill -0 "$TEST_PID" 2>/dev/null; do
        sleep 0.5
        if grep -q "an illegal memory access was encountered" "$LOGFILE" 2>/dev/null; then
            echo ""
            echo "!!! 检测到非法内存访问错误 !!!"
            ERROR_DETECTED=1
            sleep 2
            kill -9 "$TEST_PID" 2>/dev/null || true
            break
        fi
    done
    
    wait "$TEST_PID" 2>/dev/null || true
    echo "✓ 用例执行完成"
    echo ""
    
    # Step 5: 检查日志是否有错误
    echo "[Step 5] 分析日志..."
    if [ -f "$LOGFILE" ]; then
        LINES=$(wc -l < "$LOGFILE")
        echo "  日志行数: $LINES"
        
        if grep -q "an illegal memory access was encountered" "$LOGFILE"; then
            echo ""
            echo "!!! 发现非法内存访问错误 !!!"
            echo ""
            
            # 显示错误上下文
            echo "=== 错误日志摘要 ==="
            grep -n "an illegal memory access was encountered" "$LOGFILE" | head -5
            echo ""
            
            # 显示最后 50 行日志
            echo "=== 最后 50 行日志 ==="
            tail -n 50 "$LOGFILE"
            echo ""
            
            echo "请检查上面的日志，确定问题的具体位置。"
            echo "检查完成后，请修改代码并重新编译。"
            echo ""
            echo "提示："
            echo "  1. 查看错误行号附近的代码"
            echo "  2. 找出问题根源（越界访问、索引计算错误等）"
            echo "  3. 修改相关文件"
            echo "  4. 运行: cd $WORKDIR && python setup.py build_ext --inplace"
            echo "  5. 按 Enter 继续下一次迭代"
            echo ""
            read -p "按 Enter 继续迭代 #$((ITERATION + 1))..." || true
            
        else
            echo "✓ 未发现非法内存访问错误"
            echo ""
            echo "========== 迭代 #$ITERATION 成功完成！问题已解决！=========="
            echo ""
            break
        fi
    else
        echo "! 日志文件不存在: $LOGFILE"
    fi
    
    echo ""
done

if [ $ITERATION -eq $MAX_ITERATIONS ]; then
    echo "达到最大迭代次数 ($MAX_ITERATIONS)，停止调试。"
else
    echo "调试完成！"
fi

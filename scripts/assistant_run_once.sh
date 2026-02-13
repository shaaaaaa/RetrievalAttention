#!/usr/bin/env bash
# Run reproducer once with robust monitoring: poll logfile every 0.5s
# Kills reproducer immediately on detection of illegal memory access

set -euo pipefail

WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"
LOGDIR="$WORKDIR/benchmark/ruler"
LOGFILE="$LOGDIR/ruler_run_once.log"

REPRO_CMD="RETROINFER_DEBUG=1 bash /workspace/cxh/lab/RetrievalAttention/benchmark/ruler/ruler_run.sh llama-3-8b-1048k synthetic RetroInfer 131072 vt bf16 0.018 0"

mkdir -p "$LOGDIR"
rm -f "$LOGFILE"

echo "Starting reproducer -> $LOGFILE"
# kill any existing compute apps on GPUs 4-7 before starting (user requested)
echo "Checking GPUs 4-7 for existing compute apps and killing them..."
# gather UUIDs for GPUs 4-7 if present
GPU_UUIDS=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F, '$1+0 >= 4 && $1+0 <=7 {gsub(/ /,"",$2); print $2}') || true
if [ -n "$GPU_UUIDS" ]; then
    for u in $GPU_UUIDS; do
        echo "GPU UUID: $u"
        PIDS=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader,nounits | awk -F, -v uuid="$u" '$2==uuid {print $1}') || true
        for p in $PIDS; do
            if [ -n "$p" ]; then
                echo "Killing PID $p on GPU uuid $u"
                kill -9 "$p" 2>/dev/null || true
            fi
        done
    done
fi
# also kill common reproducer processes as a fallback
pkill -9 -f 'ruler_run.sh' || true
pkill -9 -f 'call_api.py' || true

# start reproducer in background, capture pid
bash -c "$REPRO_CMD" >"$LOGFILE" 2>&1 &
REPRO_PID=$!

echo "Reproducer PID=$REPRO_PID"

# Poll logfile for the error string. When detected, give the process
# a short grace period to perform its post-mortem (write device diag),
# then attempt graceful shutdown before forcing kill.
ERROR_STR="CUDA error: an illegal memory access was encountered"
while kill -0 "$REPRO_PID" 2>/dev/null; do
    sleep 0.5
    if grep -q "$ERROR_STR" "$LOGFILE"; then
        echo "Detected illegal memory access; allowing 3s for post-mortem (PID $REPRO_PID)"
        # wait briefly to let the process run its exception handler and persist diag files
        sleep 3
        # check for device diag files written by the process
        DIAG_FOUND=0
        for f in "$WORKDIR"/benchmark/ruler/retroinfer_device_diag_pid*.npz; do
            if [ -f "$f" ]; then
                DIAG_FOUND=1
                echo "Device diag detected: $f"
            fi
        done
        if [ "$DIAG_FOUND" -eq 0 ]; then
            echo "No device diag found; attempting graceful termination (SIGTERM) of PID $REPRO_PID"
            kill -15 "$REPRO_PID" 2>/dev/null || true
            # wait a short window for cleanup
            sleep 1
            if kill -0 "$REPRO_PID" 2>/dev/null; then
                echo "Process still running; forcing kill (SIGKILL) PID $REPRO_PID"
                kill -9 "$REPRO_PID" 2>/dev/null || true
            fi
        else
            echo "Device diag(s) present; leaving process to exit naturally"
        fi
        break
    fi
done

wait "$REPRO_PID" 2>/dev/null || true

echo "Run finished. Collecting device diag files..."

# collect any retroinfer device diag files
cd "$WORKDIR/benchmark/ruler"
for f in retroinfer_device_diag_pid*.npz; do
    if [ -f "$f" ]; then
        echo "Found device diag: $f"
    fi
done

echo "Log available at: $LOGFILE"

echo "Done."

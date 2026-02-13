#!/usr/bin/env bash
# Assistant command session script
# Edit the environment variables below to match your setup, then tell me to run this script.

# --- User-editable environment ---
# GPU devices to use, e.g. 4,5,6,7
CUDA_VISIBLE_DEVICES="4,5,6,7"
# Enable device-side assertions (DSA) for better kernel trapping
TORCH_USE_CUDA_DSA=1
# RetroInfer debug logs
RETROINFER_DEBUG=1
# Force synchronous launches (helps debugging)
CUDA_LAUNCH_BLOCKING=1
# Conda env name (edit if needed)
CONDA_ENV_NAME="retroinfer"
# Optional: path to your cuda_visible.sh if needed
CUDA_VISIBLE_SH="./cuda_visible.sh"

# --- End editable section ---

set -euo pipefail
export CUDA_VISIBLE_DEVICES
export TORCH_USE_CUDA_DSA
export RETROINFER_DEBUG
export CUDA_LAUNCH_BLOCKING

echo "Assistant session starting with CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

# Source user's environment (edit path as needed)
if [ -f "$CUDA_VISIBLE_SH" ]; then
    echo "Sourcing $CUDA_VISIBLE_SH"
    source "$CUDA_VISIBLE_SH"
fi

# Activate conda env if present
if command -v conda >/dev/null 2>&1; then
    # try to activate
    set +u
    source $(conda info --base)/etc/profile.d/conda.sh || true
    set -u
    if conda env list | grep -q "${CONDA_ENV_NAME}\b"; then
        echo "Activating conda env: ${CONDA_ENV_NAME}"
        conda activate "${CONDA_ENV_NAME}" || true
    else
        echo "Conda env ${CONDA_ENV_NAME} not found — continue without conda activation"
    fi
fi

# Working directory
WORKDIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WORKDIR"

# Build native extension (DSA controlled by env var)
echo "Building native extensions (TORCH_USE_CUDA_DSA=$TORCH_USE_CUDA_DSA)"
TORCH_USE_CUDA_DSA=$TORCH_USE_CUDA_DSA python3 library/retroinfer/setup.py build_ext --inplace 2>&1 | tee build_ext.log

# Reproducer command (wrapper script). Edit params below if needed.
REPRO_CMD="bash benchmark/ruler/ruler_run.sh llama-3-8-8b-1048k synthetic RetroInfer 131072 vt bf16 0.018 0"
# Alternate direct call (if you prefer):
# REPRO_CMD="python3 benchmark/ruler/pred/call_api.py --data_dir <DATA_DIR> --save_dir <SAVE_DIR> --synthetic_len 131072 --model_name gradientai/Llama-3-8B-Instruct-Gradient-1048k --task vt --dtype bf16"

LOGDIR="$WORKDIR/benchmark/ruler"
LOGFILE="$LOGDIR/ruler_run_assistant.log"

# Helper: monitor log and kill run on illegal memory access
monitor_and_kill() {
  local pid=$1
  local logfile=$2
  echo "Monitoring $logfile for illegal memory access..."
  ( tail -n0 -F "$logfile" 2>/dev/null | while read -r line; do
      echo "$line" | tee -a "$logfile"
      if echo "$line" | grep -q "CUDA error: an illegal memory access was encountered"; then
        echo "Detected illegal memory access; killing PID $pid"
        kill -9 "$pid" || true
        break
      fi
    done
  ) &
  MON_PID=$!
}

# Run reproducer and monitor
mkdir -p "$LOGDIR"
echo "Running reproducer; stdout+stderr -> $LOGFILE"
# Start reproducer in background
bash -c "$REPRO_CMD" >"$LOGFILE" 2>&1 &
REPRO_PID=$!
# Start monitor
monitor_and_kill $REPRO_PID "$LOGFILE"
# Wait for reproducer to exit
wait $REPRO_PID || true
# Stop monitor
if [ -n "${MON_PID-}" ]; then
  kill $MON_PID 2>/dev/null || true
fi

echo "Reproducer finished (or was killed). Logs: $LOGFILE"

echo "You can now inspect logs or tell me to collect debug files (.npz) and run further diagnostics."

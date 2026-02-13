#!/usr/bin/env bash
set -euo pipefail

# Kills all processes reported by nvidia-smi that are running on GPUs 4..7.
# Usage:
#   ./scripts/kill_gpus_4_7.sh        # dry-run: show which PIDs would be killed
#   ./scripts/kill_gpus_4_7.sh -y     # actually kill the PIDs

RANGE_START=4
RANGE_END=7

FORCE=0
if [[ "${1:-}" == "-y" || "${1:-}" == "--yes" ]]; then
  FORCE=1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found in PATH" >&2
  exit 2
fi

# Collect UUIDs for GPUs in the target range
mapfile -t GPU_UUIDS < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader,nounits 2>/dev/null | \
  awk -F', ' -v s=$RANGE_START -v e=$RANGE_END '$1>=s && $1<=e {print $2}')

if [[ ${#GPU_UUIDS[@]} -eq 0 ]]; then
  echo "No GPUs ${RANGE_START}-${RANGE_END} found or `nvidia-smi --query-gpu` not supported."
  exit 0
fi

# Build a regex to match any of the UUIDs
uuid_regex=$(printf "%s\n" "${GPU_UUIDS[@]}" | sed -e 's/[\/\.^$*[]/\\&/g' | paste -sd'|' -)

# Query compute apps (PIDs) and filter by GPU UUID
set +e
raw_procs=$(nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name --format=csv,noheader,nounits 2>/dev/null)
rc=$?
set -e

if [[ -z "$raw_procs" || $rc -ne 0 ]]; then
  echo "No compute-app processes reported by nvidia-smi (or query unsupported)."
  echo "This script expects `nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name` to be available." 
  exit 0
fi

mapfile -t MATCHED < <(printf "%s\n" "$raw_procs" | awk -F', ' -v re="$uuid_regex" '$2 ~ re {print $1","$2","$3}')

if [[ ${#MATCHED[@]} -eq 0 ]]; then
  echo "No processes found on GPUs ${RANGE_START}-${RANGE_END}."
  exit 0
fi

echo "Found processes on GPUs ${RANGE_START}-${RANGE_END}:"
printf "%s\n" "${MATCHED[@]}"

if [[ $FORCE -ne 1 ]]; then
  echo "\nDry-run: no processes were killed. Rerun with -y to kill the listed PIDs."
  exit 0
fi

# Extract PIDs and attempt to kill them
pids=()
for line in "${MATCHED[@]}"; do
  pid=${line%%,*}
  pids+=("$pid")
done

if [[ ${#pids[@]} -eq 0 ]]; then
  echo "No PIDs to kill."; exit 0
fi

echo "Killing PIDs: ${pids[*]}"
for pid in "${pids[@]}"; do
  if kill -0 "$pid" 2>/dev/null; then
    if kill -9 "$pid" 2>/dev/null; then
      echo "Killed $pid"
    else
      echo "Failed to kill $pid" >&2
    fi
  else
    echo "PID $pid not running";
  fi
done

echo "Done."

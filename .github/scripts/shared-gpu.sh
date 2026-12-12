#!/usr/bin/env bash
# Take a shared NVIDIA GPU for the rest of a job, or give it back.
#
#   shared-gpu.sh acquire   Hold the host-wide flock named by MUSE_INFERENCE_SHARED_GPU_LOCK
#                           in a background process, then wait until the GPU is idle: no compute
#                           process listed by nvidia-smi, and no more than
#                           MUSE_INFERENCE_GPU_IDLE_MAX_MIB (default 2048) of memory in use, which
#                           also catches Windows processes that WSL cannot list. Both waits share
#                           one deadline, MUSE_INFERENCE_GPU_WAIT_MINUTES (default 90); exceeding
#                           it fails. While waiting, log what occupies the GPU once a minute.
#   shared-gpu.sh release   Stop the holder. The runner also stops it when the job ends.
#
# Every other user of the GPU must take the same file with flock(1) before using it.
set -euo pipefail

# The holder outlives no job: test jobs time out well before this.
HOLD_SECONDS=10800

busy() {
  # Print what occupies the GPU, or nothing when it is idle. Fail if nvidia-smi fails.
  local apps used
  if ! apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1); then
    echo "::error::nvidia-smi failed: $apps" >&2
    return 1
  fi
  if ! used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>&1) ||
    [[ ! $used =~ ^[0-9]+$ ]]; then
    echo "::error::nvidia-smi failed: $used" >&2
    return 1
  fi
  # Any row counts; WSL can report a real process with placeholder fields.
  if [[ -n $apps ]] || ((used > ${MUSE_INFERENCE_GPU_IDLE_MAX_MIB:-2048})); then
    echo "memory.used=${used} MiB; compute processes (pid, name, memory):"
    echo "${apps:-  none listed}"
  fi
}

case "${1:-}" in
  acquire)
    lock=${MUSE_INFERENCE_SHARED_GPU_LOCK:?Set MUSE_INFERENCE_SHARED_GPU_LOCK in the runner environment}
    minutes=${MUSE_INFERENCE_GPU_WAIT_MINUTES:-90}
    if [[ ! $minutes =~ ^[1-9][0-9]*$ ]] || [[ ! ${MUSE_INFERENCE_GPU_IDLE_MAX_MIB:-2048} =~ ^[0-9]+$ ]]; then
      echo "::error::MUSE_INFERENCE_GPU_WAIT_MINUTES and MUSE_INFERENCE_GPU_IDLE_MAX_MIB must be whole numbers"
      exit 1
    fi
    if [[ ! -w $(dirname "$lock") && ! -w $lock ]]; then
      echo "::error::Cannot create or open $lock"
      exit 1
    fi
    deadline=$((SECONDS + minutes * 60))
    held="${RUNNER_TEMP:?}/shared-gpu-held"
    holder_log="$RUNNER_TEMP/shared-gpu-holder.log"
    rm -f "$held"
    # setsid makes the holder (flock and its child) its own process group for release.
    # shellcheck disable=SC2016  # $1 and $2 expand in the inner shell.
    setsid flock -w "$((minutes * 60))" "$lock" sh -c ': > "$1"; exec sleep "$2"' sh "$held" "$HOLD_SECONDS" \
      </dev/null >"$holder_log" 2>&1 &
    holder=$!
    echo "MUSE_INFERENCE_GPU_HOLDER=$holder" >> "$GITHUB_ENV"
    sleep 1
    logged=-60
    while [[ ! -e $held ]]; do
      if ! kill -0 "$holder" 2>/dev/null; then
        rc=0
        wait "$holder" || rc=$?
        if ((rc == 1)); then
          echo "::error::Timed out after $minutes min waiting for $lock"
        else
          echo "::error::flock failed ($rc): $(cat "$holder_log")"
        fi
        busy || true
        exit 1
      fi
      if ((SECONDS - logged >= 60)); then
        logged=$SECONDS
        echo "Waiting for $lock, held by another GPU user."
        busy || true
      fi
      sleep 5
    done
    echo "Holding $lock"
    logged=-60
    while :; do
      occupied=$(busy)
      [[ -z $occupied ]] && break
      if ((SECONDS >= deadline)); then
        echo "::error::GPU still busy after $minutes min"
        echo "$occupied"
        exit 1
      fi
      if ((SECONDS - logged >= 60)); then
        logged=$SECONDS
        echo "GPU busy; waiting. $occupied"
      fi
      sleep 15
    done
    nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader
    ;;
  release)
    holder=${MUSE_INFERENCE_GPU_HOLDER:-}
    # Stop only our holder: the PID may have been reused if it already exited.
    if [[ -n $holder && -r /proc/$holder/cmdline ]] &&
      tr '\0' ' ' < "/proc/$holder/cmdline" | grep -q "^flock .*${MUSE_INFERENCE_SHARED_GPU_LOCK:-}"; then
      kill -- "-$holder" 2>/dev/null || true
    fi
    ;;
  *)
    echo "usage: $0 acquire|release" >&2
    exit 2
    ;;
esac

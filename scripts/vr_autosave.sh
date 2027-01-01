#!/usr/bin/env bash
# SIGTERM-safe automated backup & sync daemon for VISI World / Unreal Engine 5.5
# on RunPod (On-Demand or Spot) and other cloud GPU VMs.
#
# Continuously snapshots UE5 project work + VISI world configs to a persistent
# Network Volume (/workspace/backups) and optionally mirrors to Cloudflare R2 /
# S3 via rclone when BACKUP_RCLONE_REMOTE is set. On Spot preemption (SIGTERM /
# SIGINT), immediately flushes one final snapshot before exiting cleanly.

set -euo pipefail

WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
APP_DIR="${APP_DIR:-${WORKSPACE_DIR}/VISI}"
UE_PROJECT_DIR="${UE_PROJECT_DIR:-${WORKSPACE_DIR}/UE5Project}"
BACKUP_DIR="${BACKUP_DIR:-${WORKSPACE_DIR}/backups}"
INTERVAL_SECONDS="${AUTOSAVE_INTERVAL_SECONDS:-180}"
MAX_SNAPSHOTS="${AUTOSAVE_MAX_SNAPSHOTS:-12}"
BACKUP_RCLONE_REMOTE="${BACKUP_RCLONE_REMOTE:-}"

mkdir -p "${BACKUP_DIR}"

log() {
  printf '[vr-autosave %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

sync_once() {
  local reason="${1:-scheduled}"
  local stamp
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  local snap_dir="${BACKUP_DIR}/snapshot_${stamp}"
  mkdir -p "${snap_dir}"

  if [[ -d "${APP_DIR}/data/vr_worlds" ]]; then
    cp -a "${APP_DIR}/data/vr_worlds" "${snap_dir}/vr_worlds"
  fi

  if [[ -d "${UE_PROJECT_DIR}/Config" ]]; then
    mkdir -p "${snap_dir}/ue5"
    cp -a "${UE_PROJECT_DIR}/Config" "${snap_dir}/ue5/Config"
  fi
  if [[ -d "${UE_PROJECT_DIR}/Saved/Autosaves" ]]; then
    mkdir -p "${snap_dir}/ue5"
    cp -a "${UE_PROJECT_DIR}/Saved/Autosaves" "${snap_dir}/ue5/Autosaves"
  fi

  # Prune old local snapshots beyond MAX_SNAPSHOTS
  local count=0
  while IFS= read -r dir; do
    count=$((count + 1))
    if (( count > MAX_SNAPSHOTS )); then
      rm -rf "${dir}"
    fi
  done < <(ls -1dt "${BACKUP_DIR}"/snapshot_* 2>/dev/null || true)

  if [[ -n "${BACKUP_RCLONE_REMOTE}" ]] && command -v rclone >/dev/null 2>&1; then
    if rclone sync "${BACKUP_DIR}" "${BACKUP_RCLONE_REMOTE}" --fast-list --transfers 4 --quiet; then
      log "Snapshot (${reason}) saved to ${snap_dir} and synced to ${BACKUP_RCLONE_REMOTE}"
    else
      log "WARNING: Local snapshot (${reason}) saved to ${snap_dir}, but rclone sync failed"
    fi
  else
    log "Snapshot (${reason}) saved to ${snap_dir}"
  fi
}

handle_signal() {
  log "Received termination signal — flushing emergency final snapshot before exit..."
  sync_once "preemption-flush" || true
  exit 0
}

trap handle_signal SIGTERM SIGINT

if [[ "${1:-}" == "--once" ]]; then
  sync_once "manual"
  exit 0
fi

log "Starting VISI VR autosave daemon (interval=${INTERVAL_SECONDS}s, max_snapshots=${MAX_SNAPSHOTS})"
sync_once "startup"

while true; do
  sleep "${INTERVAL_SECONDS}" &
  wait $! || true
  sync_once "scheduled"
done

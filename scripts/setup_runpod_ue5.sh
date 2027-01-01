#!/usr/bin/env bash
# Bootstrap script for a RunPod RTX 4090 (or L40S / RTX 5090) Linux GPU Pod
# running headless Unreal Engine 5.5 Pixel Streaming + VISI Science & Robotics
# bridge + automated persistent-volume saving.
#
# Run manually inside your RunPod Pod — this script does NOT create pods or
# spend RunPod credits automatically. Attach a RunPod Network Volume mounted
# at /workspace so your UE5 assets, Python venv, and autosaves survive restarts
# and Spot interruptions.

set -euo pipefail

WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
REPO_URL="${VISI_REPO_URL:-https://github.com/MiahMontgomery/VISI.git}"
APP_DIR="${APP_DIR:-${WORKSPACE_DIR}/VISI}"
VENV_DIR="${VENV_DIR:-${WORKSPACE_DIR}/.venv}"
UE_PROJECT_DIR="${UE_PROJECT_DIR:-${WORKSPACE_DIR}/UE5Project}"
STREAM_PORT="${STREAM_PORT:-8088}"
SIGNAL_PORT="${SIGNAL_PORT:-8888}"
MCP_PORT="${MCP_PORT:-8000}"
AUTOSAVE_INTERVAL_SECONDS="${AUTOSAVE_INTERVAL_SECONDS:-180}"
UE_AUTOSAVE_MINUTES="${UE_AUTOSAVE_MINUTES:-3}"

echo "=== VISI World Cloud GPU Bootstrap (RunPod RTX 4090 / UE5.5 Pixel Streaming) ==="

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "Detected GPU:"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found; confirm this Pod has an NVIDIA RTX GPU attached."
fi

if mountpoint -q "${WORKSPACE_DIR}" 2>/dev/null; then
  echo "Persistent RunPod volume detected at ${WORKSPACE_DIR}."
else
  echo "NOTE: ${WORKSPACE_DIR} is not a separate mountpoint — attach a RunPod Network Volume for durable storage."
fi

apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  git curl ca-certificates python3 python3-pip python3-venv \
  libvulkan1 mesa-vulkan-drivers libgl1 libglib2.0-0 ffmpeg rsync >/dev/null

# 1. Clone or fast-forward VISI from GitHub onto the persistent volume
if [[ -d "${APP_DIR}/.git" ]]; then
  echo "Updating existing VISI checkout in ${APP_DIR}..."
  git -C "${APP_DIR}" pull --ff-only
else
  echo "Cloning VISI into ${APP_DIR}..."
  git clone "${REPO_URL}" "${APP_DIR}"
fi

# 2. Persistent Python virtualenv on /workspace so restarts skip reinstalls
if [[ ! -d "${VENV_DIR}" ]]; then
  python3 -m venv "${VENV_DIR}"
fi
"${VENV_DIR}/bin/pip" install --upgrade pip -q
"${VENV_DIR}/bin/pip" install -r "${APP_DIR}/requirements.txt" sympy -q

# 3. Pre-configure Unreal Engine 5.5 aggressive autosave config on the volume
mkdir -p "${UE_PROJECT_DIR}/Config"
UE_AUTOSAVE_INI="${UE_PROJECT_DIR}/Config/DefaultEditorPerProjectUserSettings.ini"
if [[ ! -f "${UE_AUTOSAVE_INI}" ]]; then
  cat > "${UE_AUTOSAVE_INI}" <<EOF
[/Script/UnrealEd.EditorLoadingSavingSettings]
bAutoSaveEnable=True
AutoSaveTimeMinutes=${UE_AUTOSAVE_MINUTES}
AutoSaveInteractionDelayInSeconds=5
bAutomaticallyCheckoutOnAssetModification=False
EOF
  echo "Wrote UE5 autosave policy (${UE_AUTOSAVE_MINUTES} min) to ${UE_AUTOSAVE_INI}"
fi

# 4. Launch SIGTERM-safe autosave daemon in background (logs to /workspace/autosave.log)
chmod +x "${APP_DIR}/scripts/vr_autosave.sh"
if ! pgrep -f "vr_autosave.sh" >/dev/null 2>&1; then
  nohup env \
    WORKSPACE_DIR="${WORKSPACE_DIR}" \
    APP_DIR="${APP_DIR}" \
    UE_PROJECT_DIR="${UE_PROJECT_DIR}" \
    AUTOSAVE_INTERVAL_SECONDS="${AUTOSAVE_INTERVAL_SECONDS}" \
    BACKUP_RCLONE_REMOTE="${BACKUP_RCLONE_REMOTE:-}" \
    bash "${APP_DIR}/scripts/vr_autosave.sh" > "${WORKSPACE_DIR}/autosave.log" 2>&1 &
  echo "Started background autosave daemon (interval=${AUTOSAVE_INTERVAL_SECONDS}s, log=${WORKSPACE_DIR}/autosave.log)."
fi

POD_ID="${RUNPOD_POD_ID:-<YOUR_POD_ID>}"
echo ""
echo "=== Startup Commands ==="
echo "1. Start VISI Science/MCP bridge (scheduler disabled so Railway owns iMessage cron):"
echo "   cd ${APP_DIR} && SCHEDULER_ENABLED=false UNREAL_MCP_MOCK=false ${VENV_DIR}/bin/python -m uvicorn main:app --host 0.0.0.0 --port ${MCP_PORT}"
echo ""
echo "2. Start packaged Linux UE5.5 project with Pixel Streaming 2:"
echo "   ${UE_PROJECT_DIR}/VISIWorld.sh -RenderOffScreen -AudioMixer -PixelStreamingURL=ws://127.0.0.1:${SIGNAL_PORT}"
echo ""
echo "3. Paste these RunPod HTTPS proxy URLs into VISI /world -> Cloud GPU VM tab:"
echo "   UNREAL_MCP_URL      = https://${POD_ID}-${MCP_PORT}.proxy.runpod.net/mcp"
echo "   VR_PIXEL_STREAM_URL = https://${POD_ID}-${STREAM_PORT}.proxy.runpod.net"
echo ""
echo "NOTE: Expose HTTP ports ${MCP_PORT} and ${STREAM_PORT} in your RunPod Pod settings."

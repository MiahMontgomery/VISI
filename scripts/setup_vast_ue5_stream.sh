#!/usr/bin/env bash
# Bootstrap script for a Vast.ai / Linux RTX 4090 or 5090 container running
# headless Unreal Engine 5.5 Pixel Streaming + VISI Science & Robotics bridge.
#
# Run manually inside your rented GPU container — this script does NOT rent
# instances or spend any Vast.ai credits automatically.

set -euo pipefail

APP_DIR="${APP_DIR:-/workspace/VISI}"
STREAM_PORT="${STREAM_PORT:-8088}"
SIGNAL_PORT="${SIGNAL_PORT:-8888}"
MCP_PORT="${MCP_PORT:-8000}"

echo "=== VISI World Cloud GPU Bootstrap (Vast.ai Linux / UE5 Pixel Streaming) ==="

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "Detected GPU:"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found; verify CUDA/Vulkan drivers before launching UE5."
fi

apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  git curl ca-certificates python3 python3-pip python3-venv \
  libvulkan1 mesa-vulkan-drivers libgl1 libglib2.0-0 ffmpeg >/dev/null

if [[ -d "${APP_DIR}" && -f "${APP_DIR}/requirements.txt" ]]; then
  echo "Installing VISI Python dependencies in ${APP_DIR}..."
  python3 -m pip install --upgrade pip -q
  python3 -m pip install -r "${APP_DIR}/requirements.txt" -q
else
  echo "Upload or clone your VISI repo into ${APP_DIR} before starting the bridge."
fi

echo ""
echo "=== Startup Commands ==="
echo "1. Start VISI Science/MCP bridge (scheduler disabled so Railway owns iMessage cron):"
echo "   SCHEDULER_ENABLED=false UNREAL_MCP_MOCK=false python3 -m uvicorn main:app --host 0.0.0.0 --port ${MCP_PORT}"
echo ""
echo "2. Start your packaged Linux UE5.5 project with Pixel Streaming 2:"
echo "   ./VISIWorld.sh -RenderOffScreen -AudioMixer -PixelStreamingURL=ws://127.0.0.1:${SIGNAL_PORT}"
echo ""
echo "3. Paste into VISI /world -> Cloud GPU VM tab (use SSH tunnel or IP-allowlist!):"
echo "   UNREAL_MCP_URL=http://<VAST_PUBLIC_IP>:<MAPPED_${MCP_PORT}>/mcp"
echo "   VR_PIXEL_STREAM_URL=http://<VAST_PUBLIC_IP>:<MAPPED_${STREAM_PORT}>"

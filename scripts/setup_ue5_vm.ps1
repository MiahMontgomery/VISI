#Requires -Version 5.1
<#
.SYNOPSIS
  Bootstrap script for a Windows Cloud GPU VM (TensorDock / AirGPU / Shadow PC Power)
  running Unreal Engine 5.5+ (Lumen, MetaHumans, Pixel Streaming) + VISI Science Bridge.
.DESCRIPTION
  Run inside an elevated PowerShell prompt on your RTX 4090 / L40S Windows VM.
  Does NOT auto-spend credits or expose unauthenticated services to 0.0.0.0 without notice.
#>

param(
    [string]$VisiRepoUrl = "",
    [string]$InstallDir = "C:\VISI-World",
    [int]$PixelStreamPort = 8088,
    [int]$SignalingPort = 8888,
    [int]$McpPort = 8000
)

$ErrorActionPreference = "Stop"

Write-Host "=== VISI World Cloud GPU VM Bootstrap (Windows / UE5.5) ===" -ForegroundColor Cyan

# 1. Ensure winget basics (Git + Python 3.12)
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "[1/5] Installing Git..." -ForegroundColor Yellow
    winget install --id Git.Git -e --accept-source-agreements --accept-package-agreements
}
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "[2/5] Installing Python 3.12..." -ForegroundColor Yellow
    winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
}

# 2. Prepare project folder
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
if ($VisiRepoUrl -ne "" -and -not (Test-Path "$InstallDir\VISI")) {
    Write-Host "[3/5] Cloning VISI repository..." -ForegroundColor Yellow
    git clone $VisiRepoUrl "$InstallDir\VISI"
} else {
    Write-Host "[3/5] Copy your VISI folder into $InstallDir\VISI (excluding .env secrets if public)." -ForegroundColor DarkCyan
}

# 3. Install Python dependencies (uv preferred, pip fallback)
if (Test-Path "$InstallDir\VISI\requirements.txt") {
    Write-Host "[4/5] Installing scientific + FastAPI dependencies..." -ForegroundColor Yellow
    Push-Location "$InstallDir\VISI"
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    Pop-Location
}

# 4. Open Windows Firewall rules ONLY for Pixel Streaming + MCP (restrict to your IP in cloud console!)
Write-Host "[5/5] Configuring Windows Firewall ports ($PixelStreamPort, $SignalingPort, $McpPort)..." -ForegroundColor Yellow
New-NetFirewallRule -DisplayName "VISI UE5 Pixel Stream HTTP" -Direction Inbound -Action Allow -Protocol TCP -LocalPort $PixelStreamPort -ErrorAction SilentlyContinue | Out-Null
New-NetFirewallRule -DisplayName "VISI UE5 Signaling" -Direction Inbound -Action Allow -Protocol TCP -LocalPort $SignalingPort -ErrorAction SilentlyContinue | Out-Null
New-NetFirewallRule -DisplayName "VISI Unreal MCP" -Direction Inbound -Action Allow -Protocol TCP -LocalPort $McpPort -ErrorAction SilentlyContinue | Out-Null

# 5. Print summary and exact URLs to paste into /world
$PublicIp = "YOUR_VM_PUBLIC_IP"
try {
    $PublicIp = (Invoke-RestMethod -Uri "https://api.ipify.org" -TimeoutSec 5).Trim()
} catch { }

Write-Host ""
Write-Host "=== Ready! Next Steps ===" -ForegroundColor Green
Write-Host "1. Install Epic Games Launcher -> Unreal Engine 5.5 + MetaHuman + Pixel Streaming 2 plugin."
Write-Host "2. For Meta Quest PCVR: install Virtual Desktop Streamer OR SteamVR on this VM."
Write-Host "3. Launch UE5 with Pixel Streaming:"
Write-Host "   MyProject.exe -AudioMixer -PixelStreamingURL=ws://127.0.0.1:$SignalingPort -RenderOffScreen"
Write-Host "4. Paste these URLs into VISI /world -> Cloud GPU VM tab (restrict firewall to your home IP!):"
Write-Host "   UNREAL_MCP_URL      = http://${PublicIp}:${McpPort}/mcp" -ForegroundColor Cyan
Write-Host "   VR_PIXEL_STREAM_URL = http://${PublicIp}:${PixelStreamPort}" -ForegroundColor Cyan

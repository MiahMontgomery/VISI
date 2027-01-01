# VISI — Multi-Agent Companion, Gaming & STEM Lab Engine

Modular, local-first Python backend and iPad-optimized web UI where agent identities, prompts, memory namespaces, voice models, proactive schedules, and SFX cues are loaded strictly from external YAML files in `/personas/`.

## Architecture

| Module | Purpose |
| --- | --- |
| `core/persona_loader.py` | Dynamic YAML loader & registry (`PersonaConfig`, `PersonaRegistry`) with 1-on-1 handle and group `@mention` routing |
| `core/scheduler.py` | `APScheduler` cron engine triggering autonomous context-aware check-ins from per-agent memory |
| `brain/llm_client.py` | Async OpenAI-compatible router for `TEXT_MODEL` / `VISION_MODEL` (vLLM, Ollama, RunPod) with multi-bubble chunking |
| `memory/mem0_client.py` | `mem0ai` wrapper (`mem0_local` / `mem0_cloud`) with strict namespace isolation and persistent SQLite fallback |
| `gateway/openbubbles_bridge.py` | FastAPI webhook listener & outbound client matching OpenBubbles / BlueBubbles REST schema |
| `gateway/photon_bridge.py` | Managed Photon iMessage API webhook (`POST /webhooks/photon`, Standard Webhooks `whsec_` HMAC verification) & multi-bubble sender ($0 Free tier, no Mac required) |
| `gateway/twilio_bridge.py` | Cloud-native Twilio SMS fallback webhook (`POST /webhooks/twilio`, TwiML XML) & outbound client for headless 24/7 phone texting |
| `gateway/openpigeon_handler.py` | Modular codec decoder/encoder for turn-based iMessage game payloads (`EightBallPoolCodec`, `TicTacToeCodec`, `CardGameCodec`, `GenericTurnGameCodec`) with GamePigeon bundle & `imessage://gamepigeon?...` URL support |
| `gateway/pool_engine.py` | Deterministic 2D 8-Ball Pool physics simulator & ghost-ball / 1-rail bank shot solver |
| `gateway/pool_solver.py` | Skill-scaled shot solver (`compute_best_shot(table_state, skill_level=0.75)`) adding spin vectors and human-like Gaussian variance |
| `vr/osc_bridge.py` | VRChat (9000/9001) & Resonite OSC/UDP + MCP bridge mapping `[EMO:...]`/`[SFX:...]` tags and WAV visemes to avatar parameters (`POST /api/v1/vr/action`) |
| `core/activity_engine.py` | Ambient daily room activity scheduler (getting ready, tidying, studying, cooking, listening to vinyl) grounding video calls & VR presence |
| `avatar/video_call_bridge.py` | FaceTime-style neural video avatar bridge (`liveportrait`, `musetalk`, `heygen`, `simli`, plus offline Pillow `mock` renderer) synced with WAV audio & visemes |
| `vr/unreal_mcp_client.py` | Unreal Engine 5.8/5.9 MCP HTTP/JSON-RPC client (`set_lighting_mood`, `spawn_asset`, `arrange_room_preset`, `load_gaussian_splat`, `drive_metahuman_audio2face`, `trigger_chemistry_reaction`, `capture_viewport_screenshot`) with offline mock server |
| `gaming/mindcraft_bridge.py` | Mindcraft co-op JSON profile generator mapping YAML personas to `LLM_BASE_URL` and isolated Mem0 namespaces |
| `audio/mixer.py` | Pure-NumPy spatial audio pipeline with `[SFX: <tag>]` regex parser, open-source TTS client (Kokoro/Orpheus/F5-TTS), and equal-power WAV crossfading |
| `web_lab/` | FastAPI API + iPad Safari / Apple Pencil UI with Excalidraw (plus native pressure-sensitive fallback), tabbed PhET / Falstad / Desmos simulators, and vision handwriting grading |
| `vr/science_engine.py` | Real SymPy/SciPy chemistry, 4-DOF robotics IK & 96-well sequencing, B-DNA, quantum orbitals, and ODE solvers |
| `vr/world_director.py` & `vr/world_router.py` | VISI World (`/world`) persistent scene presets, prompt/vibe-photo generator, `.glb`/`.vrm`/`.splat` uploads, and Cloud GPU VM config |
| `finance/` | 2FA-locked personal CFO & investment portal (`/finance`) with SimpleFIN, SnapTrade, Wise, CSV import, budgets, and alert ingestion |
| `health/` | Session-gated Apple iOS Health Hub (`/health-hub`) with Shortcuts/Health Auto Export webhook & meal photo calorie estimator |
| `news_show/` | Session-gated Morning Desk 8-segment rundown studio (`/show`) with live RSS feeds, prop cues, and optional TTS narration |
| `scripts/setup_runpod_ue5.sh` & `scripts/vr_autosave.sh` | RunPod RTX 4090 UE5.5 Pixel Streaming bootstrap + SIGTERM-safe persistent volume & cloud autosave daemon |
| `scripts/runpod_vr_pod.py` | Read-only-by-default RunPod GraphQL CLI for live RTX 4090 pricing, Network Volumes, and explicit `--confirm-spend` pod deployment |
| `scripts/distill_persona.py` | Standalone CLI that distills `/raw_logs/*.{json,txt}` into `/personas/<agent_id>.yaml` and seeds facts into the agent's namespace |
| `scripts/runpod_handler.py` | RunPod Serverless worker wrapper for text & multimodal vision jobs |

## Quick Start

1. Copy `.env.example` to `.env` and configure your LLM/Vision endpoint (`LLM_BASE_URL`, `TEXT_MODEL`, `VISION_MODEL`), OpenBubbles URL, and TTS endpoint.
2. Add agent profiles in `personas/*.yaml` (a dummy `personas/test_tutor.yaml` is included for automated tests).
3. Start the server:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```
4. Open the web hubs:
   - `/hub` — Unified Companion Hub
   - `/lab` — iPad Interactive STEM Lab UI
   - `/world` — VISI 3D VR & Science World Studio
   - `/finance` — 2FA-Protected Finance & Budget Portal
   - `/health-hub` — Apple iOS Health & Meal Photo Hub
   - `/show` — The Morning Desk News Show Studio

## Persona YAML Schema

```yaml
agent_id: my_agent
display_name: "My Agent"
system_prompt: "Core persona instructions..."
apple_id_handle: "my.agent@example.local"
memory_namespace: "ns_my_agent"
voice_model_id: "kokoro_af_bella"
proactive_schedule_cron: "0 16 * * 1-5"
available_sfx_tags: ["chime", "applause", "thinking"]
group_trigger_aliases: ["@myagent"]
communication_style_rules:
  - "Keep replies concise."
```

## Distilling a Persona from Raw Logs

```bash
python3 scripts/distill_persona.py \
  --logs raw_logs/ \
  --output-dir personas/ \
  --agent-id companion_a \
  --display-name "Companion A" \
  --handle "companion.a@example.local" \
  --voice-id kokoro_af_bella \
  --cron "0 18 * * *" \
  --sfx chime,applause
```

## Key API Routes

- `GET /health` — Server status, loaded personas, memory backend, scheduler state
- `POST /api/v1/personas/reload` — Hot-reload YAML files from `/personas/` and sync cron jobs
- `POST /webhooks/openbubbles` — OpenBubbles / BlueBubbles webhook listener (1-on-1, group chat, and OpenPigeon games)
- `POST /webhooks/photon` — Photon managed iMessage webhook listener (Standard Webhooks `whsec_` HMAC verification)
- `POST /api/v1/game/turn` — Direct turn-based game evaluation endpoint
- `POST /api/v1/vr/action` — Trigger VRChat/Resonite avatar emotions, movement, gaze, spatial position, and lip-sync visemes
- `GET /api/v1/vr/mcp/tools` — List MCP tool schemas for avatar control and Unreal scene direction
- `POST /api/v1/vr/scene/{tool_name}` — Call Unreal MCP scene tools (`set_lighting_mood`, `spawn_asset`, `arrange_room_preset`, `capture_viewport_screenshot`)
- `GET /world` & `/api/v1/world/*` — VISI 3D VR & Science World Studio (presets, chemistry/robotics/bio-math solvers, prompt-to-world generator, 3D asset uploads, Cloud GPU VM settings)
- `GET /finance` & `/api/v1/finance/*` — 2FA-locked Finance Portal, live snapshots, budgets, and bank alert ingestion
- `GET /health-hub` & `/api/v1/health/*` — Apple iOS Health webhook, daily summary, and meal photo calorie estimation
- `GET /show` & `/api/v1/show/*` — Morning Desk 8-segment news show generator and TTS playback
- `GET /api/v1/gaming/mindcraft/profiles` & `/{agent_id}` — Generate Mindcraft co-op agent JSON profiles from YAML personas
- `POST /api/v1/audio/synthesize` — Synthesize speech + crossfaded `[SFX: <tag>]` WAV audio
- `POST /api/v1/scheduler/trigger/{agent_id}` — Manually trigger a proactive check-in
- `GET /hub` — Unified Companion Hub (FaceTime calls, ambient room activity, Unreal VR world director, chemistry lab reactions, Gaussian Splat loader, Mindcraft JSON preview)
- `GET /lab` — iPad Interactive STEM Lab UI
- `GET /api/v1/presence/activities`, `GET/POST /api/v1/presence/{agent_id}` — Ambient daily room presence
- `POST /api/v1/call/start`, `POST /api/v1/call/{session_id}/turn`, `POST /api/v1/call/{session_id}/end` — FaceTime-style video call lifecycle
- `GET /api/lab/personas` & `GET /api/lab/simulators` — Lab metadata
- `POST /api/lab/grade` — Submit handwritten canvas PNG for persona-aware vision grading

## Cloud GPU VR World (RunPod / TensorDock / Vast.ai)

Check live RunPod RTX 4090 availability, pricing, and existing Network Volumes (read-only):

```bash
RUNPOD_API_KEY=<your-key> python3 scripts/runpod_vr_pod.py check --gpu "RTX 4090"
```

Bootstrap a RunPod RTX 4090 Pod with a persistent `/workspace` Network Volume and SIGTERM-safe autosave daemon:

```bash
bash scripts/setup_runpod_ue5.sh
```

For Windows RTX VMs (TensorDock / AirGPU / Shadow PC Power), run `scripts/setup_ue5_vm.ps1`.

## Docker & RunPod Deployment

```bash
docker compose up --build -d
# Optional GPU worker profile:
docker compose --profile gpu up --build -d
```

## Cloud Deployment (Mac Offline — Railway / Fly.io + Vast.ai Serverless)

Deployment configs are included in `railway.toml`, `fly.toml`, and `Dockerfile` (automatically binding `${PORT:-8000}`).

Set these environment variables on your host to connect directly to Vast.ai Serverless (`visi-llm-serverless`):

```bash
LLM_PROVIDER=vast_serverless
VAST_API_KEY=<your-vast-api-key>
VAST_ENDPOINT_NAME=visi-llm-serverless
TEXT_MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ
```

Optionally enable headless SMS fallback without a Mac online by setting `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, and `TWILIO_FROM_NUMBER`, and pointing your Twilio number's inbound webhook to `POST https://<your-app>/webhooks/twilio`.

Run `python3 scripts/deploy_check.py` before deploying, and use `POST /api/v1/personas/save` (see `personas/companion.yaml.example`) to save and hot-reload personas without restarting the server.

## Running Tests

```bash
python3 -m pytest -v
```

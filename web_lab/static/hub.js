const state = {
  agentId: "",
  sessionId: null,
  lastAudioB64: "",
  lastEmotion: "neutral",
  lastActivityLabel: "",
};

const els = {
  agentSelect: document.getElementById("agentSelect"),
  activityPill: document.getElementById("activityPill"),
  activitySelect: document.getElementById("activitySelect"),
  updateActivityBtn: document.getElementById("updateActivityBtn"),
  startCallBtn: document.getElementById("startCallBtn"),
  endCallBtn: document.getElementById("endCallBtn"),
  micBtn: document.getElementById("micBtn"),
  callStatus: document.getElementById("callStatus"),
  videoFrame: document.getElementById("videoFrame"),
  videoPlaceholder: document.getElementById("videoPlaceholder"),
  hudEmotion: document.getElementById("hudEmotion"),
  hudProvider: document.getElementById("hudProvider"),
  callAudio: document.getElementById("callAudio"),
  transcript: document.getElementById("transcript"),
  turnForm: document.getElementById("turnForm"),
  turnInput: document.getElementById("turnInput"),
  sendTurnBtn: document.getElementById("sendTurnBtn"),
  vrStatus: document.getElementById("vrStatus"),
  vrScreenshot: document.getElementById("vrScreenshot"),
  vrEmpty: document.getElementById("vrEmpty"),
  reactionInfo: document.getElementById("reactionInfo"),
  splatPath: document.getElementById("splatPath"),
  loadSplatBtn: document.getElementById("loadSplatBtn"),
  previewMindcraftBtn: document.getElementById("previewMindcraftBtn"),
  syncAudio2FaceBtn: document.getElementById("syncAudio2FaceBtn"),
  ecoOutput: document.getElementById("ecoOutput"),
  vaultStatus: document.getElementById("vaultStatus"),
  vaultNoteSelect: document.getElementById("vaultNoteSelect"),
  vaultNewPath: document.getElementById("vaultNewPath"),
  vaultFileInput: document.getElementById("vaultFileInput"),
  vaultNewBtn: document.getElementById("vaultNewBtn"),
  vaultUploadBtn: document.getElementById("vaultUploadBtn"),
  vaultSaveBtn: document.getElementById("vaultSaveBtn"),
  vaultActivateBtn: document.getElementById("vaultActivateBtn"),
  vaultEditor: document.getElementById("vaultEditor"),
  vaultLinks: document.getElementById("vaultLinks"),
  newAgentId: document.getElementById("newAgentId"),
  newDisplayName: document.getElementById("newDisplayName"),
  newAgentHandle: document.getElementById("newAgentHandle"),
  newAgentCron: document.getElementById("newAgentCron"),
  createPersonaBtn: document.getElementById("createPersonaBtn"),
  newPersonaStatus: document.getElementById("newPersonaStatus"),
};

function appendMsg(role, text) {
  const placeholder = els.transcript.querySelector(".muted");
  if (placeholder) placeholder.remove();
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  els.transcript.appendChild(div);
  els.transcript.scrollTop = els.transcript.scrollHeight;
}

function applyCallMedia(data) {
  state.lastAudioB64 = data.audio_wav_base64 || "";
  state.lastEmotion = data.emotion || "neutral";
  state.lastActivityLabel = data.activity?.label || "";

  if (data.frame_base64) {
    els.videoFrame.src = `data:${data.frame_mime_type || "image/png"};base64,${data.frame_base64}`;
    els.videoPlaceholder.classList.add("hidden");
  }
  els.hudEmotion.textContent = `EMO: ${state.lastEmotion}`;
  els.hudProvider.textContent = data.avatar_provider || "mock";
  if (data.activity?.label) {
    els.activityPill.textContent = data.activity.label;
    els.activitySelect.value = data.activity.activity_id;
  }
  if (data.audio_wav_base64) {
    els.callAudio.src = `data:${data.audio_mime_type || "audio/wav"};base64,${data.audio_wav_base64}`;
    els.callAudio.classList.remove("hidden");
    els.callAudio.play().catch(() => {});
  }
  if (data.transcript) {
    appendMsg("agent", `${data.display_name || data.agent_id}: ${data.transcript}`);
  }
}

async function loadPersonasAndPresence() {
  const [pRes, aRes] = await Promise.all([
    fetch("/api/lab/personas"),
    fetch("/api/v1/presence/activities"),
  ]);
  const pData = await pRes.json();
  const aData = await aRes.json();

  els.agentSelect.innerHTML = "";
  for (const p of pData.personas || []) {
    const opt = document.createElement("option");
    opt.value = p.agent_id;
    opt.textContent = p.display_name;
    els.agentSelect.appendChild(opt);
  }
  state.agentId = els.agentSelect.value;

  els.activitySelect.innerHTML = "";
  for (const act of aData.activities || []) {
    const opt = document.createElement("option");
    opt.value = act.activity_id;
    opt.textContent = act.label;
    els.activitySelect.appendChild(opt);
  }
  if (state.agentId) {
    await refreshPresence();
    await loadVaultNotes();
  }
}

async function loadVaultNotes(selectPath = "") {
  if (!state.agentId || !els.vaultNoteSelect) return;
  const res = await fetch(`/api/v1/vault/${encodeURIComponent(state.agentId)}/notes`);
  if (!res.ok) return;
  const data = await res.json();
  const notes = data.notes || [];
  els.vaultNoteSelect.innerHTML = "";
  for (const n of notes) {
    const opt = document.createElement("option");
    opt.value = n.path;
    opt.textContent = n.pinned ? `★ ${n.path}` : n.path;
    els.vaultNoteSelect.appendChild(opt);
  }
  const target = selectPath || (notes[0] && notes[0].path) || "Profile.md";
  if (target) {
    els.vaultNoteSelect.value = target;
    await openVaultNote(target);
  }
  els.vaultStatus.textContent = `${notes.length} note${notes.length === 1 ? "" : "s"}`;
}

async function openVaultNote(notePath) {
  if (!state.agentId || !notePath) return;
  const res = await fetch(
    `/api/v1/vault/${encodeURIComponent(state.agentId)}/note?path=${encodeURIComponent(notePath)}`
  );
  if (!res.ok) {
    const title = notePath.split("/").pop().replace(/\.md$/i, "") || "Note";
    els.vaultEditor.value = `---\ntitle: ${title}\ntags:\n  - memory\npinned: false\n---\n\n# ${title}\n\nRelated: [[Profile]]\n`;
    els.vaultLinks.textContent = "New unsaved note — click Save Note to create.";
    return;
  }
  const data = await res.json();
  els.vaultEditor.value = data.content || "";
  const links = (data.links || []).map((l) => `[[${l}]]`).join(", ") || "none";
  const backlinks = (data.backlinks || []).join(", ") || "none";
  els.vaultLinks.textContent = `Links: ${links}  •  Backlinks: ${backlinks}`;
}

async function saveVaultNote() {
  if (!state.agentId) return;
  const path = (els.vaultNewPath.value.trim() || els.vaultNoteSelect.value || "Profile.md").trim();
  els.vaultStatus.textContent = "Saving...";
  const res = await fetch(`/api/v1/vault/${encodeURIComponent(state.agentId)}/note`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path, content: els.vaultEditor.value }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    els.vaultStatus.textContent = err.detail || "Save failed";
    return;
  }
  els.vaultNewPath.value = "";
  const saved = await res.json();
  await loadVaultNotes(saved.path);
  els.vaultStatus.textContent = `Saved ${saved.path}`;
}

function ensureActivePersonalityFrontmatter(rawText) {
  const text = (rawText || "").replace(/\r\n/g, "\n");
  const fmMatch = text.match(/^---\s*\n([\s\S]*?)\n---\s*(?:\n|$)/);
  if (!fmMatch) {
    return (
      "---\n" +
      "title: Personality\n" +
      "active: true\n" +
      "mode: replace\n" +
      "tags:\n" +
      "  - personality\n" +
      "  - persona\n" +
      "---\n\n" +
      text.trim() +
      "\n"
    );
  }
  let fm = fmMatch[1];
  const body = text.slice(fmMatch[0].length).trim();
  if (/^active\s*:/m.test(fm)) {
    fm = fm.replace(/^active\s*:.*$/m, "active: true");
  } else {
    fm += "\nactive: true";
  }
  if (!/^mode\s*:/m.test(fm)) {
    fm += "\nmode: replace";
  }
  return `---\n${fm.trim()}\n---\n\n${body}\n`;
}

async function activateVaultPersonality() {
  if (!state.agentId) return;
  const content = ensureActivePersonalityFrontmatter(els.vaultEditor.value);
  els.vaultStatus.textContent = "Activating...";
  const res = await fetch(`/api/v1/vault/${encodeURIComponent(state.agentId)}/note`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path: "Personality.md", content }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    els.vaultStatus.textContent = err.detail || "Activation failed";
    return;
  }
  els.vaultNewPath.value = "";
  await loadVaultNotes("Personality.md");
  els.vaultStatus.textContent = "Personality active! Ready for next text.";
}

async function handleVaultFileUpload(evt) {
  const file = evt.target.files && evt.target.files[0];
  if (!file) return;
  const text = await file.text();
  els.vaultEditor.value = text;
  const lower = file.name.toLowerCase();
  if (els.vaultNoteSelect.value === "Personality.md" || lower.includes("personality") || lower.includes("persona")) {
    els.vaultNewPath.value = "Personality.md";
  } else {
    const cleanName = file.name.replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9._-]+/g, "-") || "Uploaded";
    els.vaultNewPath.value = `Topics/${cleanName}.md`;
  }
  els.vaultStatus.textContent = `Loaded ${file.name} — click Save Note or Activate as Personality`;
  evt.target.value = "";
}

async function createNewPersona() {
  const agentId = els.newAgentId.value.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "_");
  const displayName = els.newDisplayName.value.trim() || agentId;
  const handle = els.newAgentHandle.value.trim() || `${agentId}@example.local`;
  const cron = els.newAgentCron.value.trim() || null;
  if (!agentId) {
    els.newPersonaStatus.textContent = "Enter an Agent ID first (letters, numbers, _ or -).";
    return;
  }
  els.newPersonaStatus.textContent = "Creating persona...";
  const payload = {
    agent_id: agentId,
    display_name: displayName,
    system_prompt: `You are ${displayName}. Reply naturally and stay consistent with your Personality.md and Profile.md notes.`,
    apple_id_handle: handle,
    memory_namespace: `ns_${agentId}`,
    voice_model_id: "kokoro_af_bella",
    proactive_schedule_cron: cron,
    available_sfx_tags: ["chime"],
  };
  const res = await fetch("/api/v1/personas/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    els.newPersonaStatus.textContent = data.detail || "Could not create persona.";
    return;
  }
  els.newAgentId.value = "";
  els.newDisplayName.value = "";
  els.newAgentHandle.value = "";
  await loadPersonasAndPresence();
  els.agentSelect.value = agentId;
  state.agentId = agentId;
  await refreshPresence();
  await loadVaultNotes("Personality.md");
  els.newPersonaStatus.textContent = `Created ${displayName}! Webhook: ${data.webhook_path || "/webhooks/photon/" + agentId}`;
}

async function refreshPresence() {
  if (!state.agentId) return;
  const res = await fetch(`/api/v1/presence/${state.agentId}`);
  if (!res.ok) return;
  const data = await res.json();
  els.activityPill.textContent = data.label;
  els.activitySelect.value = data.activity_id;
}

async function setRoomActivity() {
  if (!state.agentId) return;
  const res = await fetch(`/api/v1/presence/${state.agentId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ activity_id: els.activitySelect.value }),
  });
  if (res.ok) {
    const data = await res.json();
    els.activityPill.textContent = data.label;
  }
}

async function startCall() {
  if (!state.agentId) return;
  els.startCallBtn.disabled = true;
  els.callStatus.textContent = "Connecting...";
  try {
    const res = await fetch("/api/v1/call/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        agent_id: state.agentId,
        activity_id: els.activitySelect.value,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Call failed");
    state.sessionId = data.session_id;
    els.callStatus.textContent = "Live";
    els.endCallBtn.disabled = false;
    els.sendTurnBtn.disabled = false;
    applyCallMedia(data);
  } catch (err) {
    els.callStatus.textContent = "Error";
    els.startCallBtn.disabled = false;
    appendMsg("agent", `Could not start call: ${err.message}`);
  }
}

async function endCall() {
  if (!state.sessionId) return;
  await fetch(`/api/v1/call/${state.sessionId}/end`, { method: "POST" });
  state.sessionId = null;
  els.callStatus.textContent = "Ended";
  els.startCallBtn.disabled = false;
  els.endCallBtn.disabled = true;
  els.sendTurnBtn.disabled = true;
}

async function sendTurn(evt) {
  evt.preventDefault();
  const text = els.turnInput.value.trim();
  if (!text || !state.sessionId) return;
  els.turnInput.value = "";
  appendMsg("user", `You: ${text}`);
  els.sendTurnBtn.disabled = true;
  try {
    const res = await fetch(`/api/v1/call/${state.sessionId}/turn`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Turn failed");
    applyCallMedia(data);
  } finally {
    els.sendTurnBtn.disabled = false;
  }
}

async function refreshViewport() {
  const res = await fetch("/api/v1/vr/scene/capture_viewport_screenshot", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ width: 640, height: 480 }),
  });
  if (!res.ok) return;
  const data = await res.json();
  if (data.image_base64) {
    els.vrScreenshot.src = `data:${data.mime_type || "image/png"};base64,${data.image_base64}`;
    els.vrEmpty.classList.add("hidden");
  }
}

async function loadWorldPreset(presetName) {
  els.vrStatus.textContent = `Loading ${presetName}...`;
  const res = await fetch("/api/v1/vr/scene/arrange_room_preset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ preset_name: presetName }),
  });
  const data = await res.json();
  if (res.ok) {
    els.vrStatus.textContent = `${presetName} (${data.spawned_count} actors)`;
    await refreshViewport();
  }
}

async function triggerReaction(reactionName) {
  const res = await fetch("/api/v1/vr/scene/trigger_chemistry_reaction", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reaction_name: reactionName, intensity: 1.0 }),
  });
  const data = await res.json();
  if (res.ok) {
    els.reactionInfo.classList.remove("hidden");
    els.reactionInfo.textContent = `${data.label}: ${data.equation} — ${data.safety_note}`;
    els.vrStatus.textContent = `VFX: ${data.label}`;
    await refreshViewport();
  }
}

async function loadGaussianSplat() {
  const path = els.splatPath.value.trim();
  if (!path) return;
  const res = await fetch("/api/v1/vr/scene/load_gaussian_splat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ splat_path: path, label: path.split("/").pop() || "splat" }),
  });
  if (res.ok) {
    els.vrStatus.textContent = `Splat loaded`;
    await refreshViewport();
  }
}

async function previewMindcraft() {
  if (!state.agentId) return;
  const res = await fetch(`/api/v1/gaming/mindcraft/profiles/${state.agentId}`);
  const data = await res.json();
  els.ecoOutput.textContent = JSON.stringify(data, null, 2);
  els.ecoOutput.classList.remove("hidden");
}

async function syncAudio2Face() {
  if (!state.agentId) return;
  const res = await fetch("/api/v1/vr/scene/drive_metahuman_audio2face", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      agent_id: state.agentId,
      wav_base64: state.lastAudioB64,
      emotion: state.lastEmotion,
      activity: state.lastActivityLabel,
    }),
  });
  const data = await res.json();
  els.ecoOutput.textContent = JSON.stringify(data, null, 2);
  els.ecoOutput.classList.remove("hidden");
  await refreshViewport();
}

// Browser voice dictation convenience
els.micBtn.addEventListener("click", () => {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    alert("Speech recognition is not supported in this browser.");
    return;
  }
  const rec = new SpeechRec();
  rec.lang = "en-US";
  rec.onresult = (e) => {
    const transcript = e.results[0]?.[0]?.transcript || "";
    els.turnInput.value = transcript;
  };
  rec.start();
});

els.agentSelect.addEventListener("change", async (e) => {
  state.agentId = e.target.value;
  await refreshPresence();
  await loadVaultNotes();
});
els.vaultNoteSelect.addEventListener("change", (e) => openVaultNote(e.target.value));
els.vaultNewBtn.addEventListener("click", () => {
  const path = els.vaultNewPath.value.trim();
  if (path) openVaultNote(path);
});
els.vaultUploadBtn.addEventListener("click", () => els.vaultFileInput.click());
els.vaultFileInput.addEventListener("change", handleVaultFileUpload);
els.vaultSaveBtn.addEventListener("click", saveVaultNote);
els.vaultActivateBtn.addEventListener("click", activateVaultPersonality);
els.createPersonaBtn.addEventListener("click", createNewPersona);
els.updateActivityBtn.addEventListener("click", setRoomActivity);
els.startCallBtn.addEventListener("click", startCall);
els.endCallBtn.addEventListener("click", endCall);
els.turnForm.addEventListener("submit", sendTurn);
els.loadSplatBtn.addEventListener("click", loadGaussianSplat);
els.previewMindcraftBtn.addEventListener("click", previewMindcraft);
els.syncAudio2FaceBtn.addEventListener("click", syncAudio2Face);

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => loadWorldPreset(btn.dataset.preset));
});
document.querySelectorAll("[data-reaction]").forEach((btn) => {
  btn.addEventListener("click", () => triggerReaction(btn.dataset.reaction));
});

loadPersonasAndPresence();

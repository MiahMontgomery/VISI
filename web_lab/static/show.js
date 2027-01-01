const state = {
  episode: null,
  segIdx: 0,
  playing: false,
};

const els = {
  authNotice: document.getElementById("showAuthNotice"),
  studio: document.getElementById("showStudio"),
  zodiacSelect: document.getElementById("zodiacSelect"),
  customFocus: document.getElementById("customFocus"),
  genScriptBtn: document.getElementById("genScriptBtn"),
  genAudioBtn: document.getElementById("genAudioBtn"),
  episodeSelect: document.getElementById("episodeSelect"),
  playShowBtn: document.getElementById("playShowBtn"),
  prevSegBtn: document.getElementById("prevSegBtn"),
  nextSegBtn: document.getElementById("nextSegBtn"),
  stopShowBtn: document.getElementById("stopShowBtn"),
  showStatus: document.getElementById("showStatus"),
  anchorSvgWrap: document.getElementById("anchorSvgWrap"),
  officeBeat: document.getElementById("officeBeat"),
  chyronRole: document.getElementById("chyronRole"),
  chyronText: document.getElementById("chyronText"),
  tickerTrack: document.getElementById("tickerTrack"),
  segAudio: document.getElementById("segAudio"),
  segTitle: document.getElementById("segTitle"),
  segMeta: document.getElementById("segMeta"),
  segScript: document.getElementById("segScript"),
  segSources: document.getElementById("segSources"),
  epTitle: document.getElementById("epTitle"),
  segmentsList: document.getElementById("segmentsList"),
};

function makeAnchorSvg(prop, idx) {
  const palettes = ["#38bdf8", "#a855f7", "#10b981", "#f59e0b", "#ec4899"];
  const suit = palettes[idx % palettes.length];
  let propSvg = "";
  if (prop === "moustache_stick" || prop === "snorkel_moustache") {
    propSvg += `<line x1="158" y1="120" x2="178" y2="178" stroke="#d4a373" stroke-width="5" stroke-linecap="round"/>`;
    propSvg += `<path d="M92 118 C100 106, 110 118, 118 112 C126 118, 136 106, 144 118 C134 128, 124 124, 118 120 C112 124, 102 128, 92 118 Z" fill="#18181b"/>`;
    if (prop === "snorkel_moustache") {
      propSvg += `<rect x="82" y="76" width="32" height="20" rx="8" fill="rgba(56,189,248,0.35)" stroke="#0ea5e9" stroke-width="3"/>`;
      propSvg += `<rect x="122" y="76" width="32" height="20" rx="8" fill="rgba(56,189,248,0.35)" stroke="#0ea5e9" stroke-width="3"/>`;
      propSvg += `<path d="M158 88 L176 88 L176 32" fill="none" stroke="#f59e0b" stroke-width="7" stroke-linecap="round"/>`;
    }
  } else if (prop === "tiny_glasses") {
    propSvg = `<rect x="88" y="80" width="24" height="14" rx="4" fill="none" stroke="#fde047" stroke-width="3"/><rect x="124" y="80" width="24" height="14" rx="4" fill="none" stroke="#fde047" stroke-width="3"/><line x1="112" y1="86" x2="124" y2="86" stroke="#fde047" stroke-width="3"/>`;
  } else if (prop === "coffee_mug") {
    propSvg = `<rect x="150" y="122" width="34" height="36" rx="5" fill="#f8fafc" stroke="#334155" stroke-width="2"/><path d="M184 130 C196 130, 196 150, 184 150" fill="none" stroke="#f8fafc" stroke-width="5"/><text x="156" y="144" font-size="9" fill="#0f172a" font-weight="bold">BOSS</text>`;
  } else if (prop === "water_bottle") {
    propSvg = `<rect x="158" y="102" width="24" height="58" rx="6" fill="#0ea5e9" stroke="#e0f2fe" stroke-width="2"/><rect x="163" y="92" width="14" height="10" rx="2" fill="#e0f2fe"/>`;
  } else if (prop === "sparkle_sign") {
    propSvg = `<rect x="148" y="90" width="60" height="34" rx="6" fill="#fde047"/><text x="155" y="111" font-size="11" fill="#0f172a" font-weight="bold">HOPE!</text>`;
  } else if (prop === "whiteboard") {
    propSvg = `<rect x="148" y="76" width="64" height="52" rx="4" fill="#f8fafc" stroke="#64748b" stroke-width="3"/><text x="156" y="100" font-size="10" fill="#0f172a" font-weight="bold">E=mc2</text><line x1="156" y1="112" x2="200" y2="112" stroke="#3b82f6" stroke-width="2"/>`;
  }
  return `
    <svg viewBox="0 0 240 190" xmlns="http://www.w3.org/2000/svg">
      <rect x="20" y="154" width="200" height="32" rx="8" fill="#1e293b" stroke="#475569" stroke-width="2"/>
      <ellipse cx="118" cy="158" rx="54" ry="38" fill="${suit}"/>
      <circle cx="118" cy="92" r="42" fill="#f3d2c1"/>
      <path d="M76 88 C78 44, 158 44, 160 88" fill="#1f2937"/>
      <circle cx="102" cy="88" r="4.5" fill="#0f172a"/>
      <circle cx="134" cy="88" r="4.5" fill="#0f172a"/>
      <path d="M104 112 Q118 122 132 112" fill="none" stroke="#9f1239" stroke-width="3.5" stroke-linecap="round"/>
      ${propSvg}
    </svg>
  `;
}

function renderSegment(idx) {
  if (!state.episode || !state.episode.segments.length) return;
  const segs = state.episode.segments;
  state.segIdx = Math.max(0, Math.min(segs.length - 1, idx));
  const seg = segs[state.segIdx];

  els.anchorSvgWrap.innerHTML = makeAnchorSvg(seg.prop, state.segIdx);
  els.officeBeat.textContent = seg.office_beat || "";
  els.chyronRole.textContent = seg.anchor_role || `SEG ${state.segIdx + 1}`;
  els.chyronText.textContent = seg.chyron || seg.title;
  els.segTitle.textContent = `${state.segIdx + 1}/${segs.length}: ${seg.title}`;
  els.segMeta.textContent = seg.audio_url ? "Audio ready (Venice Kokoro)" : "Browser voice fallback";
  els.segScript.textContent = seg.spoken_script || "";
  els.segSources.textContent = (seg.sources && seg.sources.length)
    ? `Sources: ${seg.sources.join(" • ")}`
    : "";

  document.querySelectorAll(".seg-card").forEach((card, i) => {
    card.classList.toggle("active", i === state.segIdx);
  });
}

function renderEpisode(ep) {
  state.episode = ep;
  if (!ep) return;
  els.epTitle.textContent = `${ep.title} (~${ep.estimated_minutes || 8} min, ${ep.word_count || 0} words)`;
  const tickerItems = (ep.ticker && ep.ticker.length) ? ep.ticker : [ep.tagline || ep.title];
  els.tickerTrack.textContent = tickerItems.join("   ★   ");

  els.segmentsList.replaceChildren();
  (ep.segments || []).forEach((seg, i) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "seg-card";
    const strong = document.createElement("strong");
    strong.textContent = `${i + 1}. ${seg.title}`;
    const sub = document.createElement("div");
    sub.className = "muted";
    sub.textContent = seg.anchor_role || "";
    btn.append(strong, sub);
    btn.addEventListener("click", () => {
      renderSegment(i);
      if (state.playing) playCurrentSegment();
    });
    els.segmentsList.appendChild(btn);
  });
  renderSegment(0);
}

function stopPlayback() {
  state.playing = false;
  els.segAudio.pause();
  els.segAudio.src = "";
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
  els.showStatus.textContent = "Stopped.";
}

function playCurrentSegment() {
  if (!state.episode) return;
  const seg = state.episode.segments[state.segIdx];
  if (!seg) return;
  els.showStatus.textContent = `Playing segment ${state.segIdx + 1}/${state.episode.segments.length}...`;

  if (seg.audio_url) {
    els.segAudio.src = seg.audio_url;
    els.segAudio.onended = () => {
      if (state.playing && state.segIdx < state.episode.segments.length - 1) {
        renderSegment(state.segIdx + 1);
        playCurrentSegment();
      } else {
        state.playing = false;
        els.showStatus.textContent = "Show finished!";
      }
    };
    els.segAudio.play().catch(() => {
      els.showStatus.textContent = "Tap play on the browser prompt to enable audio.";
    });
    return;
  }

  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(seg.spoken_script || "");
    utter.rate = 1.02;
    utter.onend = () => {
      if (state.playing && state.segIdx < state.episode.segments.length - 1) {
        renderSegment(state.segIdx + 1);
        playCurrentSegment();
      } else {
        state.playing = false;
        els.showStatus.textContent = "Show finished!";
      }
    };
    window.speechSynthesis.speak(utter);
  }
}

async function loadEpisodes() {
  const res = await fetch("/api/v1/show/episodes", { credentials: "same-origin" });
  if (res.status === 401) {
    els.studio.classList.add("hidden");
    els.authNotice.classList.remove("hidden");
    return;
  }
  els.authNotice.classList.add("hidden");
  els.studio.classList.remove("hidden");
  const data = await res.json();
  els.episodeSelect.replaceChildren();
  const list = data.episodes || [];
  for (const ep of list) {
    const opt = document.createElement("option");
    opt.value = ep.episode_id;
    opt.textContent = `${ep.date} — ${ep.title}`;
    els.episodeSelect.appendChild(opt);
  }
  if (list.length) {
    const latestRes = await fetch("/api/v1/show/latest", { credentials: "same-origin" });
    const latestData = await latestRes.json();
    if (latestData.episode) renderEpisode(latestData.episode);
  }
}

async function generateShow(synthesizeAudio) {
  els.genScriptBtn.disabled = true;
  els.genAudioBtn.disabled = true;
  els.showStatus.textContent = synthesizeAudio
    ? "Writing 8-min script & recording Venice Kokoro audio (~30-60s)..."
    : "Curating live feeds & writing your 8-min Office-vibe script...";
  try {
    const res = await fetch("/api/v1/show/generate", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        zodiac_sign: els.zodiacSelect.value,
        synthesize_audio: synthesizeAudio,
        custom_focus: els.customFocus.value.trim(),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Generation failed");
    renderEpisode(data.episode);
    await loadEpisodes();
    els.showStatus.textContent = synthesizeAudio ? "Episode + audio ready!" : "Script ready — hit Play!";
  } catch (err) {
    els.showStatus.textContent = err.message;
  } finally {
    els.genScriptBtn.disabled = false;
    els.genAudioBtn.disabled = false;
  }
}

els.genScriptBtn.addEventListener("click", () => generateShow(false));
els.genAudioBtn.addEventListener("click", () => generateShow(true));
els.playShowBtn.addEventListener("click", () => {
  if (!state.episode) return;
  state.playing = true;
  playCurrentSegment();
});
els.prevSegBtn.addEventListener("click", () => {
  renderSegment(state.segIdx - 1);
  if (state.playing) playCurrentSegment();
});
els.nextSegBtn.addEventListener("click", () => {
  renderSegment(state.segIdx + 1);
  if (state.playing) playCurrentSegment();
});
els.stopShowBtn.addEventListener("click", stopPlayback);
els.episodeSelect.addEventListener("change", async () => {
  const id = els.episodeSelect.value;
  if (!id) return;
  const res = await fetch(`/api/v1/show/episodes/${encodeURIComponent(id)}`, { credentials: "same-origin" });
  const data = await res.json();
  if (data.episode) renderEpisode(data.episode);
});

els.anchorSvgWrap.innerHTML = makeAnchorSvg("moustache_stick", 0);
loadEpisodes();

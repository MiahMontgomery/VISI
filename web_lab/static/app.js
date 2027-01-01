const state = {
  mode: "pencil",
  tool: "pen",
  color: "#0f172a",
  strokeWidth: 3,
  paperStyle: "grid",
  palmReject: false,
  strokes: [],
  redoStack: [],
  activeStroke: null,
  simulators: [],
  activeSimId: "phet",
  excalidrawAPI: null,
  excalidrawExportFn: null,
  excalidrawLoaded: false,
};

const els = {
  agentSelect: document.getElementById("agentSelect"),
  subjectSelect: document.getElementById("subjectSelect"),
  modePencilBtn: document.getElementById("modePencilBtn"),
  modeExcalidrawBtn: document.getElementById("modeExcalidrawBtn"),
  submitWorkBtn: document.getElementById("submitWorkBtn"),
  pencilToolbar: document.getElementById("pencilToolbar"),
  pencilStage: document.getElementById("pencilStage"),
  excalidrawStage: document.getElementById("excalidrawStage"),
  excalidrawMount: document.getElementById("excalidrawMount"),
  excalidrawNotice: document.getElementById("excalidrawNotice"),
  canvas: document.getElementById("drawCanvas"),
  strokeWidth: document.getElementById("strokeWidth"),
  paperStyle: document.getElementById("paperStyle"),
  palmRejectToggle: document.getElementById("palmRejectToggle"),
  undoBtn: document.getElementById("undoBtn"),
  redoBtn: document.getElementById("redoBtn"),
  clearBtn: document.getElementById("clearBtn"),
  studentNote: document.getElementById("studentNote"),
  simTabs: document.getElementById("simTabs"),
  simPresetSelect: document.getElementById("simPresetSelect"),
  openExternalSim: document.getElementById("openExternalSim"),
  simFrame: document.getElementById("simFrame"),
  feedbackDrawer: document.getElementById("feedbackDrawer"),
  drawerToggle: document.getElementById("drawerToggle"),
  drawerStatus: document.getElementById("drawerStatus"),
  verdictPill: document.getElementById("verdictPill"),
  feedbackBody: document.getElementById("feedbackBody"),
};

const ctx = els.canvas.getContext("2d");

/* -------------------------------------------------------------------------
 * Canvas Setup & Paper Backgrounds (High-DPI Retina + Apple Pencil Pressure)
 * -----------------------------------------------------------------------*/
function resizeCanvas() {
  const rect = els.pencilStage.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return;
  const dpr = Math.max(window.devicePixelRatio || 1, 1);
  els.canvas.width = Math.round(rect.width * dpr);
  els.canvas.height = Math.round(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  redrawAll(rect.width, rect.height);
}

function drawPaper(targetCtx, width, height) {
  targetCtx.save();
  targetCtx.fillStyle = "#ffffff";
  targetCtx.fillRect(0, 0, width, height);

  if (state.paperStyle === "grid") {
    targetCtx.strokeStyle = "#e2e8f0";
    targetCtx.lineWidth = 1;
    const step = 28;
    targetCtx.beginPath();
    for (let x = step; x < width; x += step) {
      targetCtx.moveTo(x, 0);
      targetCtx.lineTo(x, height);
    }
    for (let y = step; y < height; y += step) {
      targetCtx.moveTo(0, y);
      targetCtx.lineTo(width, y);
    }
    targetCtx.stroke();
  } else if (state.paperStyle === "ruled") {
    targetCtx.strokeStyle = "#dbeafe";
    targetCtx.lineWidth = 1;
    targetCtx.beginPath();
    for (let y = 36; y < height; y += 34) {
      targetCtx.moveTo(0, y);
      targetCtx.lineTo(width, y);
    }
    targetCtx.stroke();
    targetCtx.strokeStyle = "#fecaca";
    targetCtx.beginPath();
    targetCtx.moveTo(56, 0);
    targetCtx.lineTo(56, height);
    targetCtx.stroke();
  }
  targetCtx.restore();
}

function drawStroke(targetCtx, stroke) {
  const pts = stroke.points;
  if (!pts.length) return;
  targetCtx.save();
  targetCtx.lineCap = "round";
  targetCtx.lineJoin = "round";

  if (stroke.tool === "eraser") {
    targetCtx.strokeStyle = "#ffffff";
    targetCtx.globalAlpha = 1;
  } else if (stroke.tool === "highlighter") {
    targetCtx.strokeStyle = stroke.color;
    targetCtx.globalAlpha = 0.28;
  } else {
    targetCtx.strokeStyle = stroke.color;
    targetCtx.globalAlpha = 1;
  }

  const baseWidth = stroke.tool === "highlighter"
    ? stroke.width * 3.5
    : stroke.tool === "eraser"
      ? stroke.width * 4
      : stroke.width;

  if (pts.length === 1) {
    targetCtx.fillStyle = targetCtx.strokeStyle;
    targetCtx.beginPath();
    targetCtx.arc(pts[0].x, pts[0].y, Math.max(baseWidth * (pts[0].p || 0.5), 1), 0, Math.PI * 2);
    targetCtx.fill();
    targetCtx.restore();
    return;
  }

  for (let i = 1; i < pts.length; i += 1) {
    const prev = pts[i - 1];
    const curr = pts[i];
    const pressure = stroke.tool === "highlighter" ? 1 : (0.35 + (curr.p || 0.5) * 1.1);
    targetCtx.lineWidth = Math.max(baseWidth * pressure, 1);
    targetCtx.beginPath();
    targetCtx.moveTo(prev.x, prev.y);
    targetCtx.lineTo(curr.x, curr.y);
    targetCtx.stroke();
  }
  targetCtx.restore();
}

function redrawAll(width, height) {
  drawPaper(ctx, width, height);
  for (const stroke of state.strokes) {
    drawStroke(ctx, stroke);
  }
  if (state.activeStroke) {
    drawStroke(ctx, state.activeStroke);
  }
}

function getPoint(evt) {
  const rect = els.canvas.getBoundingClientRect();
  return {
    x: evt.clientX - rect.left,
    y: evt.clientY - rect.top,
    p: evt.pointerType === "pen" ? Math.max(evt.pressure || 0.5, 0.08) : 0.55,
  };
}

els.canvas.addEventListener("pointerdown", (evt) => {
  if (state.palmReject && evt.pointerType === "touch") return;
  evt.preventDefault();
  els.canvas.setPointerCapture(evt.pointerId);
  state.activeStroke = {
    tool: state.tool,
    color: state.color,
    width: state.strokeWidth,
    points: [getPoint(evt)],
  };
  const rect = els.pencilStage.getBoundingClientRect();
  redrawAll(rect.width, rect.height);
});

els.canvas.addEventListener("pointermove", (evt) => {
  if (!state.activeStroke) return;
  if (state.palmReject && evt.pointerType === "touch") return;
  evt.preventDefault();
  const events = typeof evt.getCoalescedEvents === "function" ? evt.getCoalescedEvents() : [evt];
  for (const e of events) {
    state.activeStroke.points.push(getPoint(e));
  }
  const rect = els.pencilStage.getBoundingClientRect();
  redrawAll(rect.width, rect.height);
});

function finishStroke(evt) {
  if (!state.activeStroke) return;
  if (evt && els.canvas.hasPointerCapture(evt.pointerId)) {
    els.canvas.releasePointerCapture(evt.pointerId);
  }
  state.strokes.push(state.activeStroke);
  state.redoStack = [];
  state.activeStroke = null;
  const rect = els.pencilStage.getBoundingClientRect();
  redrawAll(rect.width, rect.height);
}

els.canvas.addEventListener("pointerup", finishStroke);
els.canvas.addEventListener("pointercancel", finishStroke);

/* -------------------------------------------------------------------------
 * Optional Excalidraw Mode (dynamic ESM CDN with graceful offline fallback)
 * -----------------------------------------------------------------------*/
async function activateExcalidraw() {
  state.mode = "excalidraw";
  els.modeExcalidrawBtn.classList.add("active");
  els.modePencilBtn.classList.remove("active");
  els.pencilToolbar.classList.add("hidden");
  els.pencilStage.classList.add("hidden");
  els.excalidrawStage.classList.remove("hidden");
  els.excalidrawNotice.classList.add("hidden");

  if (state.excalidrawLoaded) return;

  try {
    const [reactMod, reactDomMod, excMod] = await Promise.all([
      import("https://esm.sh/react@18.3.1"),
      import("https://esm.sh/react-dom@18.3.1/client"),
      import("https://esm.sh/@excalidraw/excalidraw@0.17.6"),
    ]);
    const React = reactMod.default || reactMod;
    const { createRoot } = reactDomMod;
    const { Excalidraw, exportToBlob } = excMod;
    state.excalidrawExportFn = exportToBlob;

    const root = createRoot(els.excalidrawMount);
    root.render(
      React.createElement(Excalidraw, {
        excalidrawAPI: (api) => {
          state.excalidrawAPI = api;
        },
        initialData: { appState: { viewBackgroundColor: "#ffffff" } },
      })
    );
    state.excalidrawLoaded = true;
  } catch (err) {
    console.warn("Excalidraw CDN unavailable, falling back to Pencil Pad:", err);
    els.excalidrawNotice.classList.remove("hidden");
    setTimeout(() => activatePencilMode(), 1800);
  }
}

function activatePencilMode() {
  state.mode = "pencil";
  els.modePencilBtn.classList.add("active");
  els.modeExcalidrawBtn.classList.remove("active");
  els.pencilToolbar.classList.remove("hidden");
  els.pencilStage.classList.remove("hidden");
  els.excalidrawStage.classList.add("hidden");
  resizeCanvas();
}

async function exportCanvasAsPngBlob() {
  if (state.mode === "excalidraw" && state.excalidrawAPI && state.excalidrawExportFn) {
    return state.excalidrawExportFn({
      elements: state.excalidrawAPI.getSceneElements(),
      appState: { ...state.excalidrawAPI.getAppState(), exportBackground: true },
      files: state.excalidrawAPI.getFiles(),
      mimeType: "image/png",
    });
  }

  const rect = els.pencilStage.getBoundingClientRect();
  const exportCanvas = document.createElement("canvas");
  const dpr = Math.min(Math.max(window.devicePixelRatio || 1, 1), 2);
  exportCanvas.width = Math.max(Math.round(rect.width * dpr), 400);
  exportCanvas.height = Math.max(Math.round(rect.height * dpr), 300);
  const eCtx = exportCanvas.getContext("2d");
  eCtx.scale(dpr, dpr);
  drawPaper(eCtx, rect.width, rect.height);
  for (const stroke of state.strokes) {
    drawStroke(eCtx, stroke);
  }

  return new Promise((resolve, reject) => {
    exportCanvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Canvas PNG export failed."));
    }, "image/png");
  });
}

/* -------------------------------------------------------------------------
 * Dynamic Personas & Simulators Loading
 * -----------------------------------------------------------------------*/
async function loadPersonas() {
  const res = await fetch("/api/lab/personas");
  if (!res.ok) return;
  const data = await res.json();
  els.agentSelect.innerHTML = "";
  for (const persona of data.personas || []) {
    const opt = document.createElement("option");
    opt.value = persona.agent_id;
    opt.textContent = persona.display_name;
    els.agentSelect.appendChild(opt);
  }
}

async function loadSimulators() {
  const res = await fetch("/api/lab/simulators");
  if (!res.ok) return;
  const data = await res.json();
  state.simulators = data.simulators || [];
  selectSimulator(state.activeSimId);
}

function selectSimulator(simId) {
  const sim = state.simulators.find((s) => s.id === simId) || state.simulators[0];
  if (!sim) return;
  state.activeSimId = sim.id;

  els.simTabs.querySelectorAll(".sim-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.sim === sim.id);
  });

  els.simPresetSelect.innerHTML = "";
  for (const preset of sim.presets || []) {
    const opt = document.createElement("option");
    opt.value = preset.url;
    opt.textContent = preset.label;
    els.simPresetSelect.appendChild(opt);
  }
  const url = sim.default_url || (sim.presets?.[0]?.url ?? "");
  els.simFrame.src = url;
  els.openExternalSim.href = url;
}

/* -------------------------------------------------------------------------
 * Submit Work & Render Step-by-Step Grading Feedback
 * -----------------------------------------------------------------------*/
function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderFeedback(result) {
  const verdict = (result.final_verdict || "partial").toLowerCase();
  els.verdictPill.textContent = verdict.replaceAll("_", " ");
  els.verdictPill.className = `verdict-pill ${verdict}`;
  els.verdictPill.classList.remove("hidden");
  els.drawerStatus.textContent = `Graded by ${result.display_name || result.agent_id}`;

  const stepsHtml = (result.steps || []).map((step, idx) => {
    const st = (step.status || "hint").toLowerCase();
    return `
      <article class="step-card">
        <div class="step-head">
          <span>Step ${escapeHtml(step.step ?? idx + 1)}</span>
          <span class="step-status ${escapeHtml(st)}">${escapeHtml(st)}</span>
        </div>
        ${step.work_observed ? `<p class="step-work">${escapeHtml(step.work_observed)}</p>` : ""}
        <p>${escapeHtml(step.feedback || "")}</p>
      </article>
    `;
  }).join("");

  els.feedbackBody.innerHTML = `
    <div class="summary-box"><strong>Summary:</strong> ${escapeHtml(result.summary || "")}</div>
    ${stepsHtml ? `<div class="steps-grid">${stepsHtml}</div>` : ""}
    ${result.next_hint ? `<div class="hint-box"><strong>Next Hint:</strong> ${escapeHtml(result.next_hint)}</div>` : ""}
  `;
  els.feedbackDrawer.classList.remove("collapsed");
}

async function submitWork() {
  const agentId = els.agentSelect.value;
  if (!agentId) {
    alert("No agent persona is loaded. Add a YAML file under /personas/.");
    return;
  }

  els.submitWorkBtn.disabled = true;
  els.drawerStatus.textContent = "Exporting canvas & grading with vision model...";
  els.feedbackDrawer.classList.remove("collapsed");

  try {
    const pngBlob = await exportCanvasAsPngBlob();
    const form = new FormData();
    form.append("agent_id", agentId);
    form.append("subject", els.subjectSelect.value);
    form.append("student_note", els.studentNote.value.trim());
    form.append("simulator_tab", state.activeSimId);
    form.append("image", pngBlob, "handwriting.png");

    const res = await fetch("/api/lab/grade", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `Server returned ${res.status}`);
    }
    renderFeedback(data);
  } catch (err) {
    els.verdictPill.classList.add("hidden");
    els.drawerStatus.textContent = "Submission error";
    els.feedbackBody.innerHTML = `<div class="summary-box">Could not grade work: ${escapeHtml(err.message)}</div>`;
  } finally {
    els.submitWorkBtn.disabled = false;
  }
}

/* -------------------------------------------------------------------------
 * UI Wiring
 * -----------------------------------------------------------------------*/
document.querySelectorAll("[data-tool]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.tool = btn.dataset.tool;
    document.querySelectorAll("[data-tool]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
  });
});

document.querySelectorAll(".swatch").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.color = btn.dataset.color;
    document.querySelectorAll(".swatch").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    if (state.tool === "eraser") {
      state.tool = "pen";
      document.querySelector('[data-tool="pen"]').classList.add("active");
      document.querySelector('[data-tool="eraser"]').classList.remove("active");
    }
  });
});

els.strokeWidth.addEventListener("input", (evt) => {
  state.strokeWidth = Number(evt.target.value);
});

els.paperStyle.addEventListener("change", (evt) => {
  state.paperStyle = evt.target.value;
  const rect = els.pencilStage.getBoundingClientRect();
  redrawAll(rect.width, rect.height);
});

els.palmRejectToggle.addEventListener("change", (evt) => {
  state.palmReject = evt.target.checked;
});

els.undoBtn.addEventListener("click", () => {
  if (!state.strokes.length) return;
  state.redoStack.push(state.strokes.pop());
  const rect = els.pencilStage.getBoundingClientRect();
  redrawAll(rect.width, rect.height);
});

els.redoBtn.addEventListener("click", () => {
  if (!state.redoStack.length) return;
  state.strokes.push(state.redoStack.pop());
  const rect = els.pencilStage.getBoundingClientRect();
  redrawAll(rect.width, rect.height);
});

els.clearBtn.addEventListener("click", () => {
  state.strokes = [];
  state.redoStack = [];
  const rect = els.pencilStage.getBoundingClientRect();
  redrawAll(rect.width, rect.height);
});

els.modePencilBtn.addEventListener("click", activatePencilMode);
els.modeExcalidrawBtn.addEventListener("click", activateExcalidraw);
els.submitWorkBtn.addEventListener("click", submitWork);

els.drawerToggle.addEventListener("click", () => {
  els.feedbackDrawer.classList.toggle("collapsed");
});

els.simTabs.querySelectorAll(".sim-tab").forEach((btn) => {
  btn.addEventListener("click", () => selectSimulator(btn.dataset.sim));
});

els.simPresetSelect.addEventListener("change", (evt) => {
  els.simFrame.src = evt.target.value;
  els.openExternalSim.href = evt.target.value;
});

window.addEventListener("resize", resizeCanvas);

// Boot
resizeCanvas();
loadPersonas();
loadSimulators();

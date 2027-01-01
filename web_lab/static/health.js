const els = {
  authNotice: document.getElementById("healthAuthNotice"),
  dashboard: document.getElementById("healthDashboard"),
  toast: document.getElementById("healthToast"),
  hkCalories: document.getElementById("hkCalories"),
  hkCaloriesGoal: document.getElementById("hkCaloriesGoal"),
  hkProtein: document.getElementById("hkProtein"),
  hkProteinGoal: document.getElementById("hkProteinGoal"),
  hkSteps: document.getElementById("hkSteps"),
  hkStepsGoal: document.getElementById("hkStepsGoal"),
  hkSleep: document.getElementById("hkSleep"),
  hkSleepGoal: document.getElementById("hkSleepGoal"),
  hkWater: document.getElementById("hkWater"),
  hkWaterGoal: document.getElementById("hkWaterGoal"),
  hkWorkouts: document.getElementById("hkWorkouts"),
  hkWorkoutList: document.getElementById("hkWorkoutList"),
  photoForm: document.getElementById("photoForm"),
  photoFile: document.getElementById("photoFile"),
  photoCaption: document.getElementById("photoCaption"),
  analyzePhotoBtn: document.getElementById("analyzePhotoBtn"),
  photoResult: document.getElementById("photoResult"),
  mealForm: document.getElementById("mealForm"),
  mealDesc: document.getElementById("mealDesc"),
  mealCal: document.getElementById("mealCal"),
  mealPro: document.getElementById("mealPro"),
  metricsForm: document.getElementById("metricsForm"),
  mSteps: document.getElementById("mSteps"),
  mSleep: document.getElementById("mSleep"),
  mWater: document.getElementById("mWater"),
  mWorkout: document.getElementById("mWorkout"),
  mealsList: document.getElementById("mealsList"),
  goalsForm: document.getElementById("goalsForm"),
  gCal: document.getElementById("gCal"),
  gPro: document.getElementById("gPro"),
  gSteps: document.getElementById("gSteps"),
};

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = String(text);
  return n;
}

function showToast(msg) {
  els.toast.textContent = msg;
  els.toast.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => els.toast.classList.add("hidden"), 6000);
}

function renderSummary(s) {
  const m = s.metrics || {};
  const t = s.totals || {};
  const g = s.goals || {};
  const workouts = m.workouts || [];
  els.hkCalories.textContent = `${t.calories || 0} kcal`;
  els.hkCaloriesGoal.textContent = `Goal: ${Math.round(g.daily_calories || 2000)} kcal`;
  els.hkProtein.textContent = `${t.protein_g || 0} g`;
  els.hkProteinGoal.textContent = `Goal: ${Math.round(g.daily_protein_g || 100)} g`;
  els.hkSteps.textContent = Number(m.steps || 0).toLocaleString("en-CA");
  els.hkStepsGoal.textContent = `Goal: ${Math.round(g.daily_steps || 8000).toLocaleString("en-CA")}`;
  els.hkSleep.textContent = `${Number(m.sleep_hours || 0).toFixed(1)} h`;
  els.hkSleepGoal.textContent = `Goal: ${Number(g.daily_sleep_hours || 8).toFixed(1)} h`;
  els.hkWater.textContent = `${Math.round(m.water_ml || 0)} ml`;
  els.hkWaterGoal.textContent = `Goal: ${Math.round(g.daily_water_ml || 2200)} ml`;
  els.hkWorkouts.textContent = String(workouts.length);
  els.hkWorkoutList.textContent = workouts.length ? workouts.join(", ") : "Rest or move at your pace";
  els.gCal.value = Math.round(g.daily_calories || 2000);
  els.gPro.value = Math.round(g.daily_protein_g || 100);
  els.gSteps.value = Math.round(g.daily_steps || 8000);

  els.mealsList.replaceChildren();
  const meals = s.meals || [];
  if (!meals.length) {
    els.mealsList.appendChild(el("p", "muted", "No meals logged yet today — snap a photo or log one above!"));
    return;
  }
  for (const meal of meals) {
    const row = el("div", "alert-item info");
    row.append(
      el("strong", "", `${meal.description} — ${meal.calories} kcal`),
      el("span", "muted", `${meal.protein_g}g P • ${meal.carbs_g}g C • ${meal.fat_g}g F • ${meal.source}`)
    );
    els.mealsList.appendChild(row);
  }
}

async function loadDashboard() {
  const res = await fetch("/api/v1/health/dashboard", { credentials: "same-origin" });
  if (res.status === 401) {
    els.dashboard.classList.add("hidden");
    els.authNotice.classList.remove("hidden");
    return;
  }
  if (!res.ok) {
    showToast("Could not load Health Hub.");
    return;
  }
  els.authNotice.classList.add("hidden");
  els.dashboard.classList.remove("hidden");
  renderSummary(await res.json());
}

els.photoForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = els.photoFile.files && els.photoFile.files[0];
  if (!file) return;
  els.analyzePhotoBtn.disabled = true;
  els.analyzePhotoBtn.textContent = "Analyzing photo...";
  try {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("caption", els.photoCaption.value.trim());
    const res = await fetch("/api/v1/health/photo", {
      method: "POST",
      credentials: "same-origin",
      body: fd,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || "Photo analysis failed");
    els.photoResult.replaceChildren();
    if (data.logged && data.meal) {
      els.photoResult.append(
        el("strong", "", `${data.meal.description} — est. ${data.meal.calories} kcal (${data.meal.protein_g}g P / ${data.meal.carbs_g}g C / ${data.meal.fat_g}g F)`),
        el("span", "muted", data.encouraging_note || "Logged to today's meals!")
      );
      showToast(`Logged ${data.meal.description} (~${data.meal.calories} kcal)!`);
    } else {
      els.photoResult.append(
        el("strong", "", data.description || "Photo analyzed"),
        el("span", "muted", "Didn't look like food — nothing logged to calories.")
      );
    }
    els.photoResult.classList.remove("hidden");
    els.photoFile.value = "";
    els.photoCaption.value = "";
    if (data.summary) renderSummary(data.summary);
  } catch (err) {
    showToast(err.message);
  } finally {
    els.analyzePhotoBtn.disabled = false;
    els.analyzePhotoBtn.textContent = "Estimate Calories & Log Meal";
  }
});

els.mealForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const res = await fetch("/api/v1/health/meal", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      description: els.mealDesc.value.trim(),
      calories: Number(els.mealCal.value || 0),
      protein_g: Number(els.mealPro.value || 0),
    }),
  });
  const data = await res.json();
  if (res.ok) {
    els.mealDesc.value = "";
    els.mealCal.value = "";
    els.mealPro.value = "";
    renderSummary(data.summary);
    showToast("Meal logged!");
  }
});

els.metricsForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {};
  if (els.mSteps.value !== "") payload.steps = Number(els.mSteps.value);
  if (els.mSleep.value !== "") payload.sleep_hours = Number(els.mSleep.value);
  if (els.mWater.value !== "") payload.water_ml = Number(els.mWater.value);
  if (els.mWorkout.value.trim()) payload.workout = els.mWorkout.value.trim();
  const res = await fetch("/api/v1/health/metrics", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (res.ok) {
    els.mSteps.value = "";
    els.mSleep.value = "";
    els.mWater.value = "";
    els.mWorkout.value = "";
    renderSummary(data.summary);
    showToast("Metrics updated!");
  }
});

els.goalsForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const res = await fetch("/api/v1/health/goals", {
    method: "PUT",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      daily_calories: Number(els.gCal.value || 2000),
      daily_protein_g: Number(els.gPro.value || 100),
      daily_steps: Number(els.gSteps.value || 8000),
    }),
  });
  const data = await res.json();
  if (res.ok) {
    renderSummary(data.summary);
    showToast("Goals saved!");
  }
});

const iosIngestEl = document.getElementById("iosIngestUrl");
if (iosIngestEl && window.location.origin) {
  iosIngestEl.textContent = `POST ${window.location.origin}/api/v1/health/ingest/ios`;
}

loadDashboard();

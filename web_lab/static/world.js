/* VISI World v1 — Three.js + WebGL2 + WebXR Studio with Canvas2D fallback */

const $ = (id) => document.getElementById(id);

const state = {
  worlds: [],
  activeWorld: null,
  chemPresets: [],
  personas: [],
  selectedPersonas: new Set(),
  chemState: null,
  robState: null,
  robWaypoints: [],
  robWaypointIdx: 0,
  robWaypointTimer: 0,
  bioState: null,
  vmState: null,
  streamActive: false,
  threeReady: false,
  speakingAgentId: null,
  speakUntil: 0,
  customAssetObjects: [],
};

// Camera movement keys
const keysPressed = new Set();

function showToast(msg, isError = false) {
  const el = $("statusToast");
  el.textContent = msg;
  el.classList.remove("hidden", "error");
  if (isError) el.classList.add("error");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 4200);
}

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, opts);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
  return data;
}

function el(tag, attrs = {}, text = "") {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "className") node.className = v;
    else if (k === "style") node.setAttribute("style", v);
    else node.setAttribute(k, v);
  }
  if (text) node.textContent = text;
  return node;
}

// ---------------------------------------------------------------------------
// Three.js Engine (with graceful Canvas2D fallback)
// ---------------------------------------------------------------------------
let THREE = null;
let OrbitControls = null;
let GLTFLoader = null;
let renderer = null;
let scene = null;
let camera = null;
let controls = null;
let worldGroup = null;
let avatarGroup = null;
let holoGroup = null;
let particleSystem = null;
let labRefs = {};
let avatarMeshes = new Map();
let clockLast = performance.now();

async function initThree() {
  try {
    THREE = await import("https://esm.sh/three@0.170.0");
    const ocMod = await import("https://esm.sh/three@0.170.0/examples/jsm/controls/OrbitControls.js");
    const gltfMod = await import("https://esm.sh/three@0.170.0/examples/jsm/loaders/GLTFLoader.js");
    OrbitControls = ocMod.OrbitControls;
    GLTFLoader = gltfMod.GLTFLoader;

    const canvas = $("worldCanvas");
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.xr.enabled = true;

    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(50, 1, 0.05, 120);
    camera.position.set(0.3, 1.9, 4.4);

    controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.target.set(0, 0.95, 0);
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.minDistance = 1.2;
    controls.maxDistance = 18;

    worldGroup = new THREE.Group();
    avatarGroup = new THREE.Group();
    holoGroup = new THREE.Group();
    scene.add(worldGroup);
    scene.add(avatarGroup);
    scene.add(holoGroup);

    const resize = () => {
      const wrap = canvas.parentElement;
      if (!wrap) return;
      const w = wrap.clientWidth || 800;
      const h = wrap.clientHeight || 600;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    };
    window.addEventListener("resize", resize);
    resize();

    state.threeReady = true;
    renderer.setAnimationLoop(animateThree);
    setupWebXRButton();
  } catch (err) {
    console.warn("Three.js unavailable, using Canvas2D fallback:", err);
    state.threeReady = false;
    $("worldCanvas").classList.add("hidden");
    $("fallbackCanvas").classList.remove("hidden");
    $("renderBadge").textContent = "Canvas2D Preview";
    requestAnimationFrame(animateFallback2D);
  }
}

function setupWebXRButton() {
  const btn = $("vrModeBtn");
  if (!navigator.xr) {
    btn.title = "Open /world inside Meta Quest Browser for 6DoF WebXR";
    btn.addEventListener("click", () => {
      showToast("No VR headset detected on this Mac. Open /world in Meta Quest Browser to enter 6DoF VR!");
    });
    return;
  }
  navigator.xr.isSessionSupported("immersive-vr").then((supported) => {
    if (!supported) {
      btn.addEventListener("click", () => {
        showToast("WebXR headset not connected. Pair Meta Quest or open /world in Quest Browser.");
      });
      return;
    }
    btn.textContent = "Enter VR (Quest)";
    btn.addEventListener("click", async () => {
      try {
        const session = await navigator.xr.requestSession("immersive-vr", {
          optionalFeatures: ["local-floor", "bounded-floor", "hand-tracking"],
        });
        await renderer.xr.setSession(session);
        showToast("WebXR VR session active!");
      } catch (e) {
        showToast(`Could not start VR: ${e.message}`, true);
      }
    });
  }).catch(() => {});
}

function clearGroup(group) {
  while (group && group.children.length > 0) {
    const child = group.children.pop();
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
      else child.material.dispose();
    }
  }
}

function addPaletteSwatches(world) {
  const row = $("paletteRow");
  row.innerHTML = "";
  (world.palette || []).forEach((hex) => {
    row.appendChild(el("span", { className: "swatch", style: `background:${hex};`, title: hex }));
  });
}

function buildParticles(mode, accentHex) {
  if (particleSystem) {
    scene.remove(particleSystem);
    particleSystem.geometry.dispose();
    particleSystem.material.dispose();
    particleSystem = null;
  }
  const count = mode === "stars" ? 600 : mode === "rain" ? 420 : 180;
  const positions = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    positions[i * 3] = (Math.random() - 0.5) * (mode === "stars" ? 36 : 16);
    positions[i * 3 + 1] = mode === "stars" ? 2.5 + Math.random() * 14 : Math.random() * 8;
    positions[i * 3 + 2] = (Math.random() - 0.5) * (mode === "stars" ? 36 : 16);
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  const color = mode === "embers" ? 0xfbbf24 : mode === "rain" ? 0x67e8f9 : mode === "stars" ? 0xe2e8f0 : new THREE.Color(accentHex).getHex();
  const mat = new THREE.PointsMaterial({
    color,
    size: mode === "stars" ? 0.08 : mode === "rain" ? 0.04 : 0.055,
    transparent: true,
    opacity: mode === "rain" ? 0.55 : 0.8,
  });
  particleSystem = new THREE.Points(geom, mat);
  particleSystem.userData = { mode };
  scene.add(particleSystem);
}

function buildWorldScene(world) {
  if (!state.threeReady || !world) return;
  clearGroup(worldGroup);
  labRefs = {};

  const sky = new THREE.Color(world.sky_color || "#0e1726");
  const fogCol = new THREE.Color(world.fog_color || world.sky_color || "#0e1726");
  const accent = new THREE.Color(world.accent_color || "#38bdf8");
  const floorCol = new THREE.Color(world.floor_color || "#172030");

  scene.background = sky;
  scene.fog = new THREE.FogExp2(fogCol, world.fog_density || 0.025);

  // Lighting rig
  const hemi = new THREE.HemisphereLight(0xdbeafe, 0x0b0f1c, world.ambient_intensity || 0.7);
  worldGroup.add(hemi);

  const key = new THREE.DirectionalLight(world.theme === "cozy" ? 0xffdfb0 : 0xe0f2fe, world.theme === "cyberpunk" ? 1.1 : 1.7);
  key.position.set(4, 7, 5);
  worldGroup.add(key);

  const rim = new THREE.PointLight(accent, world.theme === "cyberpunk" ? 9 : 4, 16);
  rim.position.set(-3.2, 2.8, -1.8);
  worldGroup.add(rim);
  labRefs.rimLight = rim;

  // Reflective floor + subtle architectural grid
  const floorMat = new THREE.MeshStandardMaterial({
    color: floorCol,
    roughness: world.theme === "cyberpunk" ? 0.16 : 0.42,
    metalness: world.theme === "cyberpunk" ? 0.65 : 0.25,
  });
  const floor = new THREE.Mesh(new THREE.CircleGeometry(14, 48), floorMat);
  floor.rotation.x = -Math.PI / 2;
  worldGroup.add(floor);

  const grid = new THREE.GridHelper(16, 32, accent, 0x243248);
  grid.position.y = 0.005;
  grid.material.opacity = world.theme === "cozy" ? 0.14 : 0.3;
  grid.material.transparent = true;
  worldGroup.add(grid);

  const feats = new Set(world.features || []);

  // --- Feature 1: Precision Chem Bench + Borosilicate Convection Beaker + UV Flask + Macro Droplet ---
  if (feats.has("chemistry_bench") || feats.has("uv_flask")) {
    const bench = new THREE.Mesh(
      new THREE.BoxGeometry(2.8, 0.88, 1.0),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.32, metalness: 0.65 })
    );
    bench.position.set(-1.1, 0.44, -0.3);
    worldGroup.add(bench);

    const benchTop = new THREE.Mesh(
      new THREE.BoxGeometry(2.9, 0.05, 1.08),
      new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.2, metalness: 0.78 })
    );
    benchTop.position.set(-1.1, 0.905, -0.3);
    worldGroup.add(benchTop);

    // 500 mL Borosilicate Glass Beaker (convection oil/water reference)
    const beakerGlass = new THREE.Mesh(
      new THREE.CylinderGeometry(0.22, 0.22, 0.48, 32, 1, true),
      new THREE.MeshPhysicalMaterial({
        color: 0xe0f2fe,
        transparent: true,
        opacity: 0.28,
        roughness: 0.06,
        metalness: 0.05,
        side: THREE.DoubleSide,
      })
    );
    beakerGlass.position.set(-1.75, 1.17, -0.2);
    worldGroup.add(beakerGlass);

    const liquidMat = new THREE.MeshPhysicalMaterial({
      color: 0xe5d999,
      transparent: true,
      opacity: 0.62,
      roughness: 0.12,
    });
    const liquid = new THREE.Mesh(new THREE.CylinderGeometry(0.205, 0.205, 0.34, 28), liquidMat);
    liquid.position.set(-1.75, 1.1, -0.2);
    worldGroup.add(liquid);
    labRefs.beakerLiquidMat = liquidMat;

    // Animated red aqueous droplets rising/sinking in the oil
    const droplets = [];
    const dropMat = new THREE.MeshStandardMaterial({ color: 0xe11d48, emissive: 0x881337, emissiveIntensity: 0.25, roughness: 0.18 });
    for (let i = 0; i < 28; i++) {
      const r = 0.015 + Math.random() * 0.022;
      const d = new THREE.Mesh(new THREE.SphereGeometry(r, 14, 14), dropMat);
      const ang = Math.random() * Math.PI * 2;
      const rad = Math.random() * 0.16;
      d.userData = {
        bx: -1.75 + Math.cos(ang) * rad,
        bz: -0.2 + Math.sin(ang) * rad,
        phase: Math.random() * Math.PI * 2,
        speed: 0.6 + Math.random() * 0.9,
      };
      d.position.set(d.userData.bx, 1.0 + Math.random() * 0.24, d.userData.bz);
      worldGroup.add(d);
      droplets.push(d);
    }
    labRefs.droplets = droplets;
    labRefs.dropletMat = dropMat;

    // Macro acid-base H+ droplet on illuminated glass slide
    const slide = new THREE.Mesh(
      new THREE.BoxGeometry(0.42, 0.025, 0.32),
      new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.4 })
    );
    slide.position.set(-1.12, 0.945, -0.15);
    worldGroup.add(slide);

    const macroDropMat = new THREE.MeshPhysicalMaterial({ color: 0x2563eb, transparent: true, opacity: 0.78, roughness: 0.08 });
    const macroDrop = new THREE.Mesh(new THREE.SphereGeometry(0.085, 24, 18), macroDropMat);
    macroDrop.scale.set(1.2, 0.55, 1.0);
    macroDrop.position.set(-1.12, 0.99, -0.15);
    worldGroup.add(macroDrop);
    labRefs.macroDropMat = macroDropMat;

    // UV Chemiluminescence Erlenmeyer Flask + Glowing Light
    const flaskMat = new THREE.MeshPhysicalMaterial({
      color: 0x4338ca,
      emissive: 0x06b6d4,
      emissiveIntensity: 0.65,
      transparent: true,
      opacity: 0.8,
      roughness: 0.1,
    });
    const flaskBody = new THREE.Mesh(new THREE.ConeGeometry(0.18, 0.36, 28), flaskMat);
    flaskBody.position.set(-0.52, 1.11, -0.22);
    worldGroup.add(flaskBody);
    const flaskNeck = new THREE.Mesh(
      new THREE.CylinderGeometry(0.055, 0.065, 0.18, 20),
      new THREE.MeshPhysicalMaterial({ color: 0xc7d2fe, transparent: true, opacity: 0.45, roughness: 0.05 })
    );
    flaskNeck.position.set(-0.52, 1.32, -0.22);
    worldGroup.add(flaskNeck);

    const uvLight = new THREE.PointLight(0x06b6d4, 5.5, 6);
    uvLight.position.set(-0.52, 1.25, -0.15);
    worldGroup.add(uvLight);
    labRefs.flaskMat = flaskMat;
    labRefs.uvLight = uvLight;
  }

  // --- Feature 2: Blue Anodized iSynth-style Glovebox + 4-DOF Articulated Robot Arm + 96-Well Plate ---
  if (feats.has("robotics_glovebox")) {
    const gx = 1.25;
    const gz = -0.35;
    const frameMat = new THREE.MeshStandardMaterial({ color: 0x1d4ed8, roughness: 0.35, metalness: 0.72 });

    // Lower cabinet pedestal
    const pedestal = new THREE.Mesh(new THREE.BoxGeometry(1.7, 0.88, 1.1), frameMat);
    pedestal.position.set(gx, 0.44, gz);
    worldGroup.add(pedestal);

    // Enclosure top & side rails
    const topCap = new THREE.Mesh(new THREE.BoxGeometry(1.74, 0.1, 1.12), frameMat);
    topCap.position.set(gx, 1.92, gz);
    worldGroup.add(topCap);

    for (const sx of [-0.82, 0.82]) {
      const pillar = new THREE.Mesh(new THREE.BoxGeometry(0.08, 1.0, 0.08), frameMat);
      pillar.position.set(gx + sx, 1.38, gz + 0.5);
      worldGroup.add(pillar);
      const bPillar = new THREE.Mesh(new THREE.BoxGeometry(0.08, 1.0, 0.08), frameMat);
      bPillar.position.set(gx + sx, 1.38, gz - 0.5);
      worldGroup.add(bPillar);
    }

    // Clear polycarbonate front panel
    const glassBox = new THREE.Mesh(
      new THREE.BoxGeometry(1.58, 0.94, 0.98),
      new THREE.MeshPhysicalMaterial({ color: 0xbae6fd, transparent: true, opacity: 0.12, roughness: 0.08, depthWrite: false })
    );
    glassBox.position.set(gx, 1.38, gz);
    worldGroup.add(glassBox);

    // 96-well rack inside glovebox
    const plate = new THREE.Mesh(
      new THREE.BoxGeometry(0.42, 0.04, 0.28),
      new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.28, metalness: 0.5 })
    );
    plate.position.set(gx + 0.34, 0.92, gz);
    worldGroup.add(plate);

    // Live 4-DOF Robot Arm segments rendered between solved IK joint coordinates
    const armOrigin = new THREE.Vector3(gx - 0.25, 0.9, gz);
    const jointMeshes = [];
    const linkMeshes = [];
    const armMetal = new THREE.MeshStandardMaterial({ color: 0xdbeafe, roughness: 0.25, metalness: 0.82 });
    const jointDark = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.4, metalness: 0.7 });
    const tipMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 0.7 });

    for (let i = 0; i < 5; i++) {
      const jm = new THREE.Mesh(new THREE.SphereGeometry(i === 4 ? 0.025 : 0.045, 16, 16), i === 4 ? tipMat : jointDark);
      worldGroup.add(jm);
      jointMeshes.push(jm);
    }
    for (let i = 0; i < 4; i++) {
      const lm = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.028, 1, 14), armMetal);
      worldGroup.add(lm);
      linkMeshes.push(lm);
    }
    labRefs.armOrigin = armOrigin;
    labRefs.jointMeshes = jointMeshes;
    labRefs.linkMeshes = linkMeshes;
    updateRobotArmMesh(state.robState);
  }

  // --- Feature 3: Cozy Sofa / Lounge + Fireplace / Cyberpunk Skyline ---
  if (feats.has("lounge_sofa")) {
    const sofaMat = new THREE.MeshStandardMaterial({
      color: world.theme === "cyberpunk" ? 0x1e1b4b : 0xd6d3d1,
      roughness: 0.85,
    });
    const seat = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.38, 0.95), sofaMat);
    seat.position.set(0, 0.28, 1.3);
    worldGroup.add(seat);
    const back = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.56, 0.22), sofaMat);
    back.position.set(0, 0.66, 1.72);
    worldGroup.add(back);

    const table = new THREE.Mesh(
      new THREE.BoxGeometry(1.1, 0.36, 0.62),
      new THREE.MeshStandardMaterial({ color: world.theme === "cozy" ? 0x78350f : 0x0f172a, roughness: 0.28, metalness: world.theme === "cozy" ? 0.1 : 0.7 })
    );
    table.position.set(0, 0.18, 0.25);
    worldGroup.add(table);
  }

  if (feats.has("city_skyline")) {
    for (let i = 0; i < 18; i++) {
      const bw = 0.6 + Math.random() * 1.1;
      const bh = 2.5 + Math.random() * 7.5;
      const x = (i - 8.5) * 1.15;
      const z = -6.5 - Math.random() * 4.5;
      const tower = new THREE.Mesh(
        new THREE.BoxGeometry(bw, bh, bw),
        new THREE.MeshStandardMaterial({ color: 0x090d1a, roughness: 0.2, metalness: 0.8 })
      );
      tower.position.set(x, bh / 2, z);
      worldGroup.add(tower);

      const neonBand = new THREE.Mesh(
        new THREE.BoxGeometry(bw + 0.04, 0.08, bw + 0.04),
        new THREE.MeshBasicMaterial({ color: i % 2 === 0 ? 0x06b6d4 : 0xec4899 })
      );
      neonBand.position.set(x, bh * (0.4 + Math.random() * 0.45), z);
      worldGroup.add(neonBand);
    }
  }

  if (feats.has("fireplace")) {
    const hearth = new THREE.Mesh(
      new THREE.BoxGeometry(1.4, 1.1, 0.5),
      new THREE.MeshStandardMaterial({ color: 0x44403c, roughness: 0.85 })
    );
    hearth.position.set(0, 0.55, -2.5);
    worldGroup.add(hearth);
    const fire = new THREE.PointLight(0xf97316, 7, 8);
    fire.position.set(0, 0.55, -2.1);
    worldGroup.add(fire);
    const emberBox = new THREE.Mesh(
      new THREE.BoxGeometry(0.75, 0.42, 0.2),
      new THREE.MeshBasicMaterial({ color: 0xfb923c })
    );
    emberBox.position.set(0, 0.36, -2.28);
    worldGroup.add(emberBox);
  }

  if (feats.has("string_lights")) {
    const bulbMat = new THREE.MeshBasicMaterial({ color: 0xfde68a });
    for (let i = -5; i <= 5; i++) {
      const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.045, 10, 10), bulbMat);
      bulb.position.set(i * 0.48, 2.75 - Math.abs(i) * 0.04, -1.6 + Math.sin(i * 0.4) * 0.4);
      worldGroup.add(bulb);
    }
  }

  buildParticles(world.particle_mode || "stars", world.accent_color || "#38bdf8");
  applyChemVisuals(state.chemState);
  buildBioHologram(state.bioState);
  rebuildAvatars();

  // Load any uploaded .glb/.gltf/.vrm attached to this world
  (world.assets || []).forEach((a) => {
    if ([".glb", ".gltf", ".vrm"].includes(a.ext) && GLTFLoader) {
      const loader = new GLTFLoader();
      loader.load(a.url, (gltf) => {
        gltf.scene.position.set(0, 0, -1.2);
        worldGroup.add(gltf.scene);
      });
    }
  });
}

function updateRobotArmMesh(rob) {
  if (!rob || !labRefs.jointMeshes || !labRefs.armOrigin) return;
  const pts = rob.joint_positions_m;
  if (!pts || pts.length < 5) return;
  const origin = labRefs.armOrigin;
  // Convert robotics Z-up (x, y, z) into Three.js Y-up (x, z, -y)
  const vecs = pts.map(([x, y, z]) => new THREE.Vector3(origin.x + x, origin.y + z, origin.z - y));
  vecs.forEach((v, i) => labRefs.jointMeshes[i].position.copy(v));

  const up = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i < 4; i++) {
    const a = vecs[i];
    const b = vecs[i + 1];
    const dir = new THREE.Vector3().subVectors(b, a);
    const len = Math.max(0.01, dir.length());
    const lm = labRefs.linkMeshes[i];
    lm.scale.set(1, len, 1);
    lm.position.addVectors(a, b).multiplyScalar(0.5);
    lm.quaternion.setFromUnitVectors(up, dir.normalize());
  }
}

function applyChemVisuals(chem) {
  if (!chem || !state.threeReady) return;
  const vis = chem.fluid_visuals || {};
  if (labRefs.beakerLiquidMat && vis.primary_hex) {
    labRefs.beakerLiquidMat.color.set(vis.primary_hex);
  }
  if (labRefs.dropletMat && vis.secondary_hex) {
    labRefs.dropletMat.color.set(vis.secondary_hex);
    labRefs.dropletMat.emissive.set(vis.secondary_hex);
  }
  if (labRefs.macroDropMat && vis.primary_hex) {
    labRefs.macroDropMat.color.set(vis.primary_hex);
  }
  if (labRefs.flaskMat && labRefs.uvLight) {
    const glow = chem.uv_365nm ? Math.max(0.9, chem.glow_intensity * 2.2) : Math.max(0.15, chem.glow_intensity * 0.9);
    labRefs.flaskMat.emissive.set(chem.emission_nm === 515 ? "#10b981" : "#06b6d4");
    labRefs.flaskMat.emissiveIntensity = glow;
    labRefs.uvLight.color.set(chem.emission_nm === 515 ? "#10b981" : chem.uv_365nm ? "#4f46e5" : "#06b6d4");
    labRefs.uvLight.intensity = chem.uv_365nm ? 8.5 : 2.5;
  }
}

function buildBioHologram(bio) {
  if (!state.threeReady || !bio) return;
  clearGroup(holoGroup);
  holoGroup.position.set(0, 1.55, -1.65);

  if (bio.mode === "dna" && Array.isArray(bio.rungs)) {
    const matA = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    const matB = new THREE.MeshBasicMaterial({ color: 0xec4899 });
    const rungMat = new THREE.MeshBasicMaterial({ color: 0x99f6e4, transparent: true, opacity: 0.7 });
    const up = new THREE.Vector3(0, 1, 0);

    bio.rungs.forEach((r) => {
      const va = new THREE.Vector3(r.a.x * 0.25, r.a.y * 0.16, r.a.z * 0.25);
      const vb = new THREE.Vector3(r.b.x * 0.25, r.b.y * 0.16, r.b.z * 0.25);
      const sa = new THREE.Mesh(new THREE.SphereGeometry(0.025, 10, 10), matA);
      sa.position.copy(va);
      const sb = new THREE.Mesh(new THREE.SphereGeometry(0.025, 10, 10), matB);
      sb.position.copy(vb);
      const dir = new THREE.Vector3().subVectors(vb, va);
      const bar = new THREE.Mesh(new THREE.CylinderGeometry(0.007, 0.007, dir.length(), 6), rungMat);
      bar.position.addVectors(va, vb).multiplyScalar(0.5);
      bar.quaternion.setFromUnitVectors(up, dir.normalize());
      holoGroup.add(sa, sb, bar);
    });
    $("odeCanvas").classList.add("hidden");
  } else if (bio.mode === "orbital" && Array.isArray(bio.points)) {
    const pos = new Float32Array(bio.points.length * 3);
    const cols = new Float32Array(bio.points.length * 3);
    const cPos = new THREE.Color(0x38bdf8);
    const cNeg = new THREE.Color(0xec4899);
    bio.points.forEach((p, idx) => {
      pos[idx * 3] = p.x * 0.55;
      pos[idx * 3 + 1] = p.y * 0.55;
      pos[idx * 3 + 2] = p.z * 0.55;
      const c = p.phase >= 0 ? cPos : cNeg;
      cols[idx * 3] = c.r;
      cols[idx * 3 + 1] = c.g;
      cols[idx * 3 + 2] = c.b;
    });
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(cols, 3));
    const mat = new THREE.PointsMaterial({ size: 0.032, vertexColors: true, transparent: true, opacity: 0.92 });
    holoGroup.add(new THREE.Points(geom, mat));
    $("odeCanvas").classList.add("hidden");
  } else if (bio.mode === "lotka_volterra" && Array.isArray(bio.series)) {
    drawOdeChart(bio.series);
    $("odeCanvas").classList.remove("hidden");
  }
}

function drawOdeChart(series) {
  const c = $("odeCanvas");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (!series.length) return;
  const maxVal = Math.max(10, ...series.flatMap((s) => [s.prey, s.predator]));
  const drawLine = (key, color) => {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    series.forEach((s, i) => {
      const x = (i / (series.length - 1)) * (c.width - 16) + 8;
      const y = c.height - 12 - (s[key] / maxVal) * (c.height - 24);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  drawLine("prey", "#38bdf8");
  drawLine("predator", "#ec4899");
}

function rebuildAvatars() {
  if (!state.threeReady) return;
  clearGroup(avatarGroup);
  avatarMeshes.clear();
  const list = state.personas.filter((p) => state.selectedPersonas.has(p.agent_id));
  const spacing = 1.1;
  list.forEach((p, idx) => {
    const x = (idx - (list.length - 1) / 2) * spacing;
    const grp = new THREE.Group();
    grp.position.set(x, 0, 0.55);

    const hue = (idx * 73 + p.agent_id.length * 41) % 360;
    const suitColor = new THREE.Color(`hsl(${hue}, 62%, 52%)`);

    const torso = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.18, 0.62, 10, 18),
      new THREE.MeshStandardMaterial({ color: suitColor, roughness: 0.35, metalness: 0.25 })
    );
    torso.position.y = 0.85;
    grp.add(torso);

    const head = new THREE.Mesh(
      new THREE.SphereGeometry(0.16, 20, 20),
      new THREE.MeshStandardMaterial({ color: 0xf1c7a6, roughness: 0.5 })
    );
    head.position.y = 1.48;
    grp.add(head);

    const halo = new THREE.Mesh(
      new THREE.RingGeometry(0.24, 0.29, 32),
      new THREE.MeshBasicMaterial({ color: suitColor, side: THREE.DoubleSide, transparent: true, opacity: 0.55 })
    );
    halo.rotation.x = -Math.PI / 2;
    halo.position.y = 0.02;
    grp.add(halo);

    avatarGroup.add(grp);
    avatarMeshes.set(p.agent_id, { grp, head, halo, basePhase: idx * 1.4 });
  });
}

function animateThree(now) {
  const dt = Math.min(0.05, (now - clockLast) / 1000);
  clockLast = now;
  const t = now * 0.001;

  // WASD camera pan
  const speed = 2.4 * dt;
  const forward = new THREE.Vector3();
  camera.getWorldDirection(forward);
  forward.y = 0;
  forward.normalize();
  const right = new THREE.Vector3().crossVectors(forward, new THREE.Vector3(0, 1, 0)).normalize();
  if (keysPressed.has("KeyW") || keysPressed.has("ArrowUp")) {
    camera.position.addScaledVector(forward, speed);
    controls.target.addScaledVector(forward, speed);
  }
  if (keysPressed.has("KeyS") || keysPressed.has("ArrowDown")) {
    camera.position.addScaledVector(forward, -speed);
    controls.target.addScaledVector(forward, -speed);
  }
  if (keysPressed.has("KeyA") || keysPressed.has("ArrowLeft")) {
    camera.position.addScaledVector(right, -speed);
    controls.target.addScaledVector(right, -speed);
  }
  if (keysPressed.has("KeyD") || keysPressed.has("ArrowRight")) {
    camera.position.addScaledVector(right, speed);
    controls.target.addScaledVector(right, speed);
  }

  // Animate beaker convection droplets
  if (labRefs.droplets) {
    const conv = (state.chemState?.fluid_visuals?.convection_speed || 0.7);
    labRefs.droplets.forEach((d) => {
      const yOff = ((Math.sin(t * conv * d.userData.speed + d.userData.phase) + 1) * 0.5) * 0.28;
      d.position.y = 0.96 + yOff;
    });
  }

  // Animate 96-well glovebox sequence waypoints
  if (state.robWaypoints.length > 0) {
    state.robWaypointTimer += dt;
    if (state.robWaypointTimer >= 0.85) {
      state.robWaypointTimer = 0;
      const wp = state.robWaypoints[state.robWaypointIdx];
      updateRobotArmMesh(wp);
      state.robState = wp;
      updateHudTelemetry();
      state.robWaypointIdx = (state.robWaypointIdx + 1) % state.robWaypoints.length;
    }
  }

  // Spin hologram gently
  if (holoGroup) holoGroup.rotation.y += dt * 0.45;

  // Ambient particles
  if (particleSystem) {
    const pos = particleSystem.geometry.attributes.position;
    const mode = particleSystem.userData.mode;
    if (mode === "rain") {
      for (let i = 0; i < pos.count; i++) {
        let y = pos.getY(i) - dt * 5.2;
        if (y < 0) y = 8;
        pos.setY(i, y);
      }
      pos.needsUpdate = true;
    } else if (mode === "embers") {
      for (let i = 0; i < pos.count; i++) {
        let y = pos.getY(i) + dt * 0.35;
        if (y > 5) y = 0.1;
        pos.setY(i, y);
      }
      pos.needsUpdate = true;
    } else {
      particleSystem.rotation.y += dt * 0.02;
    }
  }

  // Persona breathing + speaking halo pulse
  avatarMeshes.forEach(({ grp, head, halo, basePhase }, aid) => {
    grp.position.y = Math.sin(t * 1.4 + basePhase) * 0.015;
    const speaking = state.speakingAgentId === aid && performance.now() < state.speakUntil;
    head.rotation.x = speaking ? Math.sin(t * 14) * 0.08 : Math.sin(t * 0.8 + basePhase) * 0.02;
    halo.scale.setScalar(speaking ? 1.18 + Math.sin(t * 10) * 0.12 : 1.0);
  });

  controls.update();
  renderer.render(scene, camera);
}

function animateFallback2D(now) {
  const c = $("fallbackCanvas");
  const w = c.parentElement?.clientWidth || 800;
  const h = c.parentElement?.clientHeight || 600;
  if (c.width !== w || c.height !== h) {
    c.width = w;
    c.height = h;
  }
  const ctx = c.getContext("2d");
  const t = now * 0.001;
  ctx.fillStyle = state.activeWorld?.sky_color || "#0b1220";
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "bold 18px system-ui, sans-serif";
  ctx.fillText(state.activeWorld?.name || "VISI World", 32, h * 0.32);
  ctx.fillStyle = "#38bdf8";
  ctx.font = "13px monospace";
  ctx.fillText("Canvas2D fallback active (Three.js CDN unavailable)", 32, h * 0.32 + 26);

  // Simple beaker droplet preview
  const bx = w * 0.5;
  const by = h * 0.62;
  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 3;
  ctx.strokeRect(bx - 55, by - 90, 110, 130);
  ctx.fillStyle = state.chemState?.fluid_visuals?.primary_hex || "#e5d999";
  ctx.fillRect(bx - 52, by - 45, 104, 82);
  for (let i = 0; i < 12; i++) {
    const dy = ((Math.sin(t * 1.6 + i) + 1) * 0.5) * 65;
    ctx.fillStyle = state.chemState?.fluid_visuals?.secondary_hex || "#e11d48";
    ctx.beginPath();
    ctx.arc(bx - 38 + (i % 6) * 15, by + 25 - dy, 5, 0, Math.PI * 2);
    ctx.fill();
  }
  requestAnimationFrame(animateFallback2D);
}

// ---------------------------------------------------------------------------
// UI Binding & API Calls
// ---------------------------------------------------------------------------

function updateHudTelemetry() {
  const c = state.chemState;
  const r = state.robState;
  const phText = c ? `pH ${c.ph}` : "pH --";
  const tText = c ? `${c.temperature_c}°C` : "--°C";
  const aText = r?.joint_angles_deg ? `q=[${r.joint_angles_deg.map((v) => Math.round(v)).join("°,")}°]` : "Arm --";
  $("hudTelemetry").textContent = `${phText} | ${tText} | ${aText}`;
}

function renderWorldList() {
  const wrap = $("worldList");
  wrap.innerHTML = "";
  const activeId = state.activeWorld?.world_id;
  state.worlds.forEach((w) => {
    const card = el("button", {
      className: `world-card ${w.world_id === activeId ? "active" : ""}`,
      type: "button",
    });
    card.appendChild(el("div", { className: "world-card-title" }, w.name));
    card.appendChild(el("div", { className: "world-card-desc" }, w.description || ""));
    card.addEventListener("click", () => selectWorld(w.world_id));
    wrap.appendChild(card);
  });
}

function renderAssetList() {
  const wrap = $("assetList");
  wrap.innerHTML = "";
  const assets = state.activeWorld?.assets || [];
  if (!assets.length) {
    wrap.textContent = "No custom 3D scans attached to this world yet.";
    return;
  }
  assets.forEach((a) => {
    wrap.appendChild(el("div", { className: "mono" }, `${a.filename} (${Math.round(a.size_bytes / 1024)} KB)`));
  });
}

function renderPersonaRoster() {
  const chips = $("personaRoster");
  const select = $("chatAgentSelect");
  chips.innerHTML = "";
  select.innerHTML = "";

  state.personas.forEach((p) => {
    const chip = el("button", {
      className: `persona-chip ${state.selectedPersonas.has(p.agent_id) ? "active" : ""}`,
      type: "button",
    }, p.display_name);
    chip.addEventListener("click", () => {
      if (state.selectedPersonas.has(p.agent_id)) state.selectedPersonas.delete(p.agent_id);
      else state.selectedPersonas.add(p.agent_id);
      renderPersonaRoster();
      rebuildAvatars();
    });
    chips.appendChild(chip);

    select.appendChild(el("option", { value: p.agent_id }, p.display_name));
  });
}

function applyActiveWorld(world) {
  state.activeWorld = world;
  $("worldBadge").textContent = world.name;
  $("hudWorldName").textContent = world.name;
  renderWorldList();
  renderAssetList();
  if (world.splat_prompt) {
    $("splatPromptBox").classList.remove("hidden");
    $("splatPromptText").textContent = world.splat_prompt;
    addPaletteSwatches(world);
  }
  buildWorldScene(world);
}

async function selectWorld(worldId) {
  try {
    const res = await apiJson("/api/v1/world/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ world_id: worldId }),
    });
    applyActiveWorld(res.active_world);
    showToast(`Teleported to ${res.active_world.name}`);
  } catch (err) {
    showToast(err.message, true);
  }
}

async function runChemistry() {
  try {
    const payload = {
      preset: $("chemPresetSelect").value,
      molarity_a: parseFloat($("chemMolA").value || "0.85"),
      molarity_b: parseFloat($("chemMolB").value || "0.80"),
      elapsed_s: parseFloat($("chemElapsed").value || "12"),
      uv_365nm: $("chemUvToggle").checked,
    };
    const res = await apiJson("/api/v1/world/sim/chemistry", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.chemState = res;
    $("chemReadout").textContent = res.summary;
    applyChemVisuals(res);
    updateHudTelemetry();
  } catch (err) {
    showToast(err.message, true);
  }
}

async function solveIk() {
  try {
    state.robWaypoints = [];
    const payload = {
      mode: "ik",
      target_x: parseFloat($("robX").value || "0.34"),
      target_y: parseFloat($("robY").value || "0"),
      target_z: parseFloat($("robZ").value || "0.14"),
    };
    const res = await apiJson("/api/v1/world/sim/robotics", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.robState = res;
    $("robReadout").textContent =
      `Reachable: ${res.reachable} | Err: ${(res.position_error_m * 1000).toFixed(2)} mm\n` +
      `Joints (deg): [${res.joint_angles_deg.join(", ")}]\n` +
      `Torques (N·m): shoulder=${res.joint_torques_nm.shoulder}, elbow=${res.joint_torques_nm.elbow}`;
    updateRobotArmMesh(res);
    updateHudTelemetry();
  } catch (err) {
    showToast(err.message, true);
  }
}

async function runGloveboxSequence() {
  try {
    const res = await apiJson("/api/v1/world/sim/robotics", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "sequence", wells: ["A1", "A6", "D6", "H12"] }),
    });
    state.robWaypoints = res.waypoints || [];
    state.robWaypointIdx = 0;
    state.robWaypointTimer = 0.9;
    $("robReadout").textContent = res.summary;
    showToast("Running 96-well plate robotic arm sequence!");
  } catch (err) {
    showToast(err.message, true);
  }
}

async function runBioMath(mode, orbital = "2p_z") {
  try {
    const res = await apiJson("/api/v1/world/sim/bio-math", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, orbital, base_pairs: 24 }),
    });
    state.bioState = res;
    $("bioReadout").textContent = res.summary;
    buildBioHologram(res);
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderVmStatus(vm) {
  state.vmState = vm;
  $("vmProvider").value = vm.provider || "local_webxr";
  $("vmMcpUrl").value = vm.unreal_mcp_url || "";
  $("vmStreamUrl").value = vm.pixel_stream_url || "";
  $("vmMockMode").checked = Boolean(vm.mock_mode);
  $("vmStatusBox").textContent =
    `Provider: ${vm.provider}\n` +
    `Reachable: ${vm.reachable}\n` +
    `${vm.detail}\n` +
    `Best regions: ${(vm.recommended_regions || []).join(", ")}`;
}

function togglePixelStream() {
  const frame = $("pixelStreamFrame");
  const url = state.vmState?.pixel_stream_url || "";
  if (!state.streamActive) {
    if (!url) {
      showToast("Add VR_PIXEL_STREAM_URL in the Cloud VM tab first.", true);
      document.querySelector('[data-tab="vm"]').click();
      return;
    }
    frame.src = url;
    frame.classList.remove("hidden");
    $("renderBadge").textContent = "Cloud UE5 Stream";
    $("streamToggleBtn").textContent = "Local M1 3D";
    state.streamActive = true;
  } else {
    frame.src = "about:blank";
    frame.classList.add("hidden");
    $("renderBadge").textContent = state.threeReady ? "Local M1 3D" : "Canvas2D Preview";
    $("streamToggleBtn").textContent = "Cloud UE5";
    state.streamActive = false;
  }
}

async function initApp() {
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${btn.dataset.tab}`);
      });
    });
  });

  // Keyboard movement (skip while typing in inputs)
  window.addEventListener("keydown", (e) => {
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    keysPressed.add(e.code);
  });
  window.addEventListener("keyup", (e) => keysPressed.delete(e.code));

  $("streamToggleBtn").addEventListener("click", togglePixelStream);
  $("runChemBtn").addEventListener("click", runChemistry);
  $("solveIkBtn").addEventListener("click", solveIk);
  $("runSeqBtn").addEventListener("click", runGloveboxSequence);
  $("bioDnaBtn").addEventListener("click", () => runBioMath("dna"));
  $("bioOrbitalBtn").addEventListener("click", () => runBioMath("orbital", "2p_z"));
  $("bioOrbital3dBtn").addEventListener("click", () => runBioMath("orbital", "3d_z2"));
  $("bioOdeBtn").addEventListener("click", () => runBioMath("lotka_volterra"));

  $("copySplatBtn").addEventListener("click", () => {
    navigator.clipboard?.writeText($("splatPromptText").textContent || "");
    showToast("Copied Gaussian Splat prompt!");
  });
  $("copyRunpodScriptBtn")?.addEventListener("click", () => {
    navigator.clipboard?.writeText($("runpodScriptCmd").textContent || "");
    showToast("Copied RunPod RTX 4090 bootstrap command!");
  });
  $("copyWinScriptBtn").addEventListener("click", () => {
    navigator.clipboard?.writeText($("winScriptCmd").textContent || "");
    showToast("Copied Windows UE5 VM bootstrap command!");
  });
  $("copyVastScriptBtn").addEventListener("click", () => {
    navigator.clipboard?.writeText($("vastScriptCmd").textContent || "");
    showToast("Copied Vast.ai Linux bootstrap command!");
  });

  $("generateWorldForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const fd = new FormData();
      fd.append("name", $("genWorldName").value.trim());
      fd.append("prompt", $("genWorldPrompt").value.trim());
      const imgFile = $("genVibeImage").files?.[0];
      if (imgFile) fd.append("vibe_image", imgFile);
      const res = await apiJson("/api/v1/world/generate", { method: "POST", body: fd });
      state.worlds.push(res.world);
      applyActiveWorld(res.world);
      showToast(`Generated "${res.world.name}"!`);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("uploadAssetForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = $("assetFileInput").files?.[0];
    if (!file) return;
    try {
      const fd = new FormData();
      fd.append("file", file);
      if (state.activeWorld?.world_id) fd.append("world_id", state.activeWorld.world_id);
      const res = await apiJson("/api/v1/world/assets/upload", { method: "POST", body: fd });
      if (state.activeWorld) {
        state.activeWorld.assets = [...(state.activeWorld.assets || []), res.asset];
        applyActiveWorld(state.activeWorld);
      }
      showToast(`Attached ${res.asset.filename}`);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("worldChatForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("worldChatInput");
    const text = input.value.trim();
    const agentId = $("chatAgentSelect").value;
    if (!text || !agentId) return;
    input.value = "";
    const log = $("worldChatLog");
    log.appendChild(el("div", { className: "chat-msg user" }, text));
    log.scrollTop = log.scrollHeight;
    try {
      const res = await apiJson("/api/v1/world/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ agent_id: agentId, message: text }),
      });
      log.appendChild(el("div", { className: "chat-msg bot" }, `${res.display_name}: ${res.reply}`));
      log.scrollTop = log.scrollHeight;
      state.speakingAgentId = agentId;
      state.speakUntil = performance.now() + 2600;
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("vmConfigForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await apiJson("/api/v1/world/vm/connect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: $("vmProvider").value,
          unreal_mcp_url: $("vmMcpUrl").value.trim(),
          pixel_stream_url: $("vmStreamUrl").value.trim(),
          mock_mode: $("vmMockMode").checked,
        }),
      });
      renderVmStatus(res.vm);
      showToast("Saved Cloud GPU VM settings!");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  await initThree();

  try {
    const [presets, worldState, personaData] = await Promise.all([
      apiJson("/api/v1/world/presets"),
      apiJson("/api/v1/world/state"),
      apiJson("/api/lab/personas"),
    ]);

    state.worlds = presets.worlds || [];
    state.chemPresets = presets.chemistry_presets || [];
    const chemSel = $("chemPresetSelect");
    chemSel.innerHTML = "";
    state.chemPresets.forEach((cp) => {
      chemSel.appendChild(el("option", { value: cp.id }, cp.label));
    });

    state.personas = personaData.personas || [];
    state.personas.slice(0, 2).forEach((p) => state.selectedPersonas.add(p.agent_id));
    renderPersonaRoster();

    state.chemState = worldState.sim_state?.chemistry || null;
    state.robState = worldState.sim_state?.robotics || null;
    state.bioState = worldState.sim_state?.bio_math || null;

    if (state.chemState) $("chemReadout").textContent = state.chemState.summary;
    if (state.robState) {
      $("robReadout").textContent =
        `Reachable: ${state.robState.reachable} | Err: ${(state.robState.position_error_m * 1000).toFixed(2)} mm\n` +
        `Joints (deg): [${state.robState.joint_angles_deg.join(", ")}]`;
    }
    if (state.bioState) $("bioReadout").textContent = state.bioState.summary;

    applyActiveWorld(worldState.active_world);
    renderVmStatus(worldState.vm || {});
    updateHudTelemetry();
  } catch (err) {
    showToast(`Failed to load world state: ${err.message}`, true);
  }
}

initApp();

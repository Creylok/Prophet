// Soul: the menu page "Soul" in Omniscient, a 3D graph of memory's things and
// links. Omniscient imports this module (/static/soul.js) the first time the
// page opens and calls open(body, { api }); the page draws only while it is
// shown. Data comes from the owner's API (/api/entities) and is shown as text,
// never as HTML. A click on a thing opens its card: its facts and links, which
// the owner edits there (the same API as the Memory page), and new links drawn
// to another thing or a new one.
// It draws only while something moves, so a still graph costs nothing.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import {
  buildGraph,
  keepPlaces,
  measureSector,
  forProject,
  distances,
  edgeBrightness,
  layoutSteps,
  nodeBrightness,
  placeLabels,
  search,
  sectors,
  timeline,
} from "./graph.js";

const SPACING = 14;
const MOVE_KEYS = ["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"];
const FONT = "12px ui-sans-serif, system-ui, -apple-system, sans-serif";
const LABEL_FADE_MS = 180; // labels come and go softly, never blink
const DEFAULTS = { labels: 60, fade_levels: 4, speed: 1, spin: false };
// The view's settings live in this browser only (a convenience, never needed).
const SAVED = "soul";
function savedSettings() {
  try {
    const s = JSON.parse(localStorage.getItem(SAVED) || "{}");
    return s && typeof s === "object" ? s : {};
  } catch {
    return {};
  }
}
function saveSettings(s) {
  try {
    localStorage.setItem(SAVED, JSON.stringify(s));
  } catch {
    /* private window: the settings last until the page reloads */
  }
}
const HELP =
  "Drag — rotate · right drag or Shift — pan · wheel — zoom · " +
  "WASD or arrows — fly · Q/E — down/up · 1–9 — sectors · 0 — overview · " +
  "F — fly to selected · Space — play the timeline · Esc — clear";

// Draws Soul into body. Returns { shown(on), theme() } for Omniscient to call
// when the page is shown or hidden and when the theme changes.
export function open(body, host) {
  try {
    return createView(host, body);
  } catch (err) {
    console.error("Soul:", err);
    const p = document.createElement("p");
    p.className = "hint";
    p.textContent = `Soul could not open: ${err?.message || err}`;
    body.append(p);
    return { shown() {}, theme() {} };
  }
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "style") Object.assign(node.style, v);
    else if (k === "class") node.className = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

// Play and pause drawn, not typed: "▶" turns into an emoji on some systems.
function icon(kind) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 12 12");
  svg.setAttribute("width", "10");
  svg.setAttribute("height", "10");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", kind === "pause" ? "M2.5 1.5h2.5v9H2.5zM7 1.5h2.5v9H7z" : "M3 1.2v9.6L10.5 6z");
  path.setAttribute("fill", "currentColor");
  svg.append(path);
  return svg;
}

function createView(host, body) {
  let opts = { ...DEFAULTS, ...savedSettings() };
  let graph = { nodes: [], edges: [] };
  let list = [];
  let pos = new Float64Array(0);
  let selected = -1;
  let hovered = -1;
  let found = new Set();
  let currentSector = -1;
  let running = false;
  // The timeline: steps are the times things and links came; `at` is where the
  // slider is (a step index, fractional while playing).
  let steps = [];
  let at = 0;
  let playing = false;
  let shownEdges = -1;

  // ---- the page --------------------------------------------------------------
  body.style.maxWidth = "none";
  const search_ = el("input", { class: "input", type: "search", placeholder: "Search memory…", "aria-label": "Search" });
  search_.style.width = "16rem";
  const projectSel = el("select", { class: "input", "aria-label": "Project" });
  projectSel.style.width = "auto";
  projectSel.append(el("option", { value: "" }, "All projects"));
  const reload = el("button", { type: "button", class: "btn btn-sm" }, "Refresh");
  const overview = el("button", { type: "button", class: "btn btn-sm" }, "Overview");
  const full = el("button", { type: "button", class: "btn btn-sm" }, "Full screen");
  const setBtn = el("button", { type: "button", class: "btn btn-sm", "aria-expanded": "false" }, "View");
  const status = el("span", { class: "hint" });
  const toolbar = el(
    "div",
    { style: { display: "flex", flexWrap: "wrap", gap: "8px", alignItems: "center", marginBottom: "10px" } },
    el("div", { style: { position: "relative" } }, search_),
    projectSel,
    reload,
    overview,
    full,
    el("div", { style: { position: "relative" } }, setBtn),
    status,
  );
  // The view's settings: a small panel under its button, kept in this browser.
  const FIELDS = [
    { key: "labels", title: "Labels on screen", tip: "At most this many labels, nearest and most linked first; labels never overlap, so a small graph may show fewer.", min: 5, max: 300, step: 1 },
    { key: "fade_levels", title: "Highlight levels", tip: "Seen on hover: how many steps along the links the highlight reaches, each half as bright.", min: 1, max: 8, step: 1 },
    { key: "speed", title: "Flight speed", tip: "Seen when flying: WASD, Q/E, a sector or a search result.", min: 0.2, max: 5, step: 0.1 },
  ];
  const setPanel = el("div", { class: "panel", style: { position: "absolute", zIndex: 7, top: "calc(100% + 4px)", left: "0", display: "none", padding: "10px 12px", width: "15rem", fontSize: "13px" } });
  const inputs = {};
  for (const f of FIELDS) {
    const input = el("input", { class: "input", type: "number", min: String(f.min), max: String(f.max), step: String(f.step), "aria-label": f.title });
    input.style.width = "5rem";
    inputs[f.key] = input;
    setPanel.append(el("label", { title: f.tip, style: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px", marginBottom: "6px" } }, f.title, input));
  }
  const spinBox = el("input", { type: "checkbox" });
  setPanel.append(el("label", { style: { display: "flex", alignItems: "center", gap: "8px" } }, spinBox, "Spin slowly while idle"));
  setBtn.parentElement.append(setPanel);
  function fillSettings() {
    for (const f of FIELDS) inputs[f.key].value = String(opts[f.key]);
    spinBox.checked = !!opts.spin;
  }
  function applySettings() {
    const next = { ...opts };
    for (const f of FIELDS) {
      const v = Number(inputs[f.key].value);
      if (Number.isFinite(v)) next[f.key] = Math.min(f.max, Math.max(f.min, f.step === 1 ? Math.round(v) : v));
    }
    next.spin = spinBox.checked;
    opts = next;
    saveSettings(opts);
    lit.focus = -1;
    paint();
    start();
  }
  // A number applies as it is typed or stepped, not only when the field is left.
  for (const input of Object.values(inputs)) input.addEventListener("input", applySettings);
  spinBox.addEventListener("change", applySettings);
  setBtn.onclick = () => {
    const on = setPanel.style.display === "none";
    if (on) fillSettings();
    setPanel.style.display = on ? "block" : "none";
    setBtn.setAttribute("aria-expanded", String(on));
  };
  document.addEventListener("mousedown", (ev) => {
    if (setPanel.style.display !== "none" && !setBtn.parentElement.contains(ev.target)) {
      setPanel.style.display = "none";
      setBtn.setAttribute("aria-expanded", "false");
    }
  });
  const results = el("div", { class: "panel", style: { position: "absolute", zIndex: 5, display: "none", padding: "4px", minWidth: "16rem", maxHeight: "18rem", overflowY: "auto" } });
  search_.parentElement.append(results);

  const root = el("div", {
    // Dragging the graph never selects the panels' or the help line's text.
    style: { position: "relative", width: "100%", height: "calc(100vh - 230px)", minHeight: "420px", overflow: "hidden", borderRadius: "12px", outline: "none", userSelect: "none", webkitUserSelect: "none" },
    tabindex: "0",
  });
  const canvas = el("canvas", { style: { display: "block", width: "100%", height: "100%", cursor: "grab" } });
  const labels = el("div", { style: { position: "absolute", inset: "0", pointerEvents: "none", overflow: "hidden" } });
  const sectorBox = el("div", {
    class: "panel",
    style: { position: "absolute", left: "10px", top: "10px", maxHeight: "calc(100% - 64px)", overflowY: "auto", padding: "6px", width: "13rem", fontSize: "12px", opacity: "0.92" },
  });
  const info = el("div", {
    class: "panel",
    style: { position: "absolute", right: "10px", top: "10px", maxHeight: "calc(100% - 64px)", overflowY: "auto", padding: "10px 12px", width: "min(24rem, calc(100% - 20px))", fontSize: "13px", display: "none", opacity: "0.97", userSelect: "text", webkitUserSelect: "text" },
  });
  const help = el("div", { class: "hint", style: { position: "absolute", left: "10px", right: "10px", bottom: "8px", fontSize: "11px", pointerEvents: "none", textAlign: "center" } }, HELP);
  const empty = el("div", { class: "hint", style: { position: "absolute", inset: "0", display: "none", alignItems: "center", justifyContent: "center", textAlign: "center", padding: "24px" } });
  const playBtn = el("button", { type: "button", class: "btn btn-ghost btn-sm", "aria-label": "Play", title: "Play (Space)" });
  Object.assign(playBtn.style, { width: "1.6rem", height: "1.6rem", padding: "0", flex: "none", display: "inline-flex", alignItems: "center", justifyContent: "center" });
  playBtn.append(icon("play"));
  const slider = el("input", { type: "range", min: "0", max: "0", step: "any", value: "0", "aria-label": "Time", class: "soul-time" });
  Object.assign(slider.style, { flex: "1", minWidth: "0", cursor: "pointer" });
  // A thin track and a small thumb, the same in every browser.
  const sliderStyle = el(
    "style",
    {},
    `.soul-time{-webkit-appearance:none;appearance:none;background:transparent;height:12px;margin:0}
.soul-time::-webkit-slider-runnable-track{height:3px;border-radius:2px;background:var(--soul-track)}
.soul-time::-moz-range-track{height:3px;border-radius:2px;background:var(--soul-track)}
.soul-time::-webkit-slider-thumb{-webkit-appearance:none;width:10px;height:10px;margin-top:-3.5px;border:none;border-radius:50%;background:var(--soul-thumb)}
.soul-time::-moz-range-thumb{width:10px;height:10px;border:none;border-radius:50%;background:var(--soul-thumb)}`,
  );
  // The date sits above the slider, in the middle of it (past the play button).
  const when = el("div", { class: "hint", style: { fontSize: "11px", whiteSpace: "nowrap", textAlign: "center", paddingLeft: "calc(1.6rem + 8px)" } });
  // Quiet until the mouse comes: no panel, a grey slider, half seen.
  const timebar = el(
    "div",
    {
      style: { position: "absolute", left: "50%", transform: "translateX(-50%)", bottom: "32px", width: "max(60%, min(320px, calc(100% - 40px)))", display: "none", flexDirection: "column", gap: "2px", padding: "2px 6px", opacity: "0.45", transition: "opacity 0.2s" },
    },
    when,
    el("div", { style: { display: "flex", alignItems: "center", gap: "8px" } }, playBtn, slider),
  );
  timebar.onmouseenter = () => (timebar.style.opacity = "0.9");
  timebar.onmouseleave = () => (timebar.style.opacity = playing ? "0.7" : "0.45");
  root.append(sliderStyle, canvas, labels, sectorBox, info, timebar, help, empty);
  body.append(toolbar, root);

  // ---- three.js ----------------------------------------------------------------
  // Transparent: the page's soft vignette shows through behind the graph.
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(55, 1, 0.5, 20000);
  camera.position.set(0, 0, 200);
  const controls = new OrbitControls(camera, canvas);
  controls.addEventListener("start", () => start());
  controls.addEventListener("change", () => start());
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.screenSpacePanning = true;
  controls.zoomSpeed = 1.1;
  controls.autoRotateSpeed = 0.35;
  scene.add(new THREE.AmbientLight(0xffffff, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  camera.add(sun);
  sun.position.set(1, 1, 2);
  scene.add(camera);
  scene.fog = new THREE.Fog(0x000000, 100, 1000);

  const sphere = new THREE.SphereGeometry(1, 16, 12);
  // Each thing has its own opacity (instanceAlpha), so it can come from nothing.
  const nodeMaterial = new THREE.MeshLambertMaterial({ color: 0xffffff, transparent: true });
  nodeMaterial.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nattribute float instanceAlpha;\nvarying float vAlpha;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvAlpha = instanceAlpha;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying float vAlpha;")
      .replace(
        "#include <opaque_fragment>",
        "#include <opaque_fragment>\ngl_FragColor.a *= vAlpha;" +
          // A soft rim of light: things read as round, like glass beads.
          "\nfloat rim = 1.0 - max(dot(normalize(normal), normalize(vViewPosition)), 0.0);\ngl_FragColor.rgb += diffuseColor.rgb * pow(rim, 2.2) * 0.55;",
      );
  };
  // A halo around each thing: a point sprite as big as a few of its radii, soft
  // to its edge, in the thing's own colour; it fades with the fog.
  const halo = new THREE.Points(
    new THREE.BufferGeometry(),
    new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { scale: { value: 1 }, strength: { value: 0.5 }, near: { value: 100 }, far: { value: 1000 }, least: { value: 6 } },
      vertexShader: `attribute float size; attribute float alpha; attribute vec3 tint;
uniform float scale; uniform float near; uniform float far; uniform float least;
varying vec3 vTint; varying float vAlpha; varying float vDot;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  float px = size * scale / -mv.z;
  gl_PointSize = max(px, least);
  // Far off, where the sphere is smaller than a pixel, a small dot stands for it.
  vDot = 1.0 - smoothstep(least * 0.5, least * 1.5, px);
  gl_Position = projectionMatrix * mv;
  vTint = tint;
  vAlpha = alpha * (1.0 - smoothstep(near, far, -mv.z));
}`,
      fragmentShader: `uniform float strength; varying vec3 vTint; varying float vAlpha; varying float vDot;
void main() {
  float d = length(gl_PointCoord - 0.5) * 2.0;
  float a = 1.0 - smoothstep(0.0, 1.0, d);
  float dot_ = (1.0 - smoothstep(0.3, 0.55, d)) * vDot;
  gl_FragColor = vec4(vTint, max(a * a * strength, dot_ * 0.9) * vAlpha);
}`,
    }),
  );
  halo.frustumCulled = false;
  scene.add(halo);
  // Far stars, only in the dark theme: depth without a distraction.
  const stars = (() => {
    const g = new THREE.BufferGeometry();
    const p = new Float32Array(600 * 3);
    let seed = 7;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < 600; i++) {
      const z = rnd() * 2 - 1;
      const a = rnd() * Math.PI * 2;
      const r = Math.sqrt(1 - z * z);
      p.set([Math.cos(a) * r, Math.sin(a) * r, z], i * 3);
    }
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    return new THREE.Points(g, new THREE.PointsMaterial({ size: 1.2, sizeAttenuation: false, transparent: true, opacity: 0.22, fog: false, depthWrite: false }));
  })();
  stars.frustumCulled = false;
  stars.visible = false;
  scene.add(stars);
  let nodeMesh = null;
  const baseLines = new THREE.LineSegments(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 1 }),
  );
  baseLines.frustumCulled = false; // its ends move as links come and go
  scene.add(baseLines);
  const glowMaterial = new LineMaterial({ vertexColors: true, linewidth: 1.6, worldUnits: false, transparent: true, opacity: 0.9 });
  let glowLines = null;

  let labelHalo = "";
  const colours = { bg: new THREE.Color(), fg: new THREE.Color(), hl: new THREE.Color(), panel: "" };
  const tmp = new THREE.Color();
  const mix = (a, b, t) => tmp.copy(a).lerp(b, t);

  function readTheme() {
    const dark = document.documentElement.classList.contains("dark");
    const style = getComputedStyle(document.body);
    const bg = style.backgroundColor;
    const fg = style.color;
    colours.bg.set((bg && cssColour(bg)) || (dark ? "#1c1c1f" : "#fafafa"));
    colours.fg.set((fg && cssColour(fg)) || (dark ? "#e4e4e7" : "#27272a"));
    colours.hl.set(dark ? "#93c5fd" : "#3b82f6");
    colours.dark = dark;
    scene.fog.color.copy(colours.bg);
    // A soft vignette behind the graph (the canvas is transparent).
    renderer.setClearColor(colours.bg, 0);
    const centre = colours.bg.clone().lerp(colours.fg, dark ? 0.07 : 0.035);
    const edge = colours.bg.clone().lerp(dark ? new THREE.Color(0, 0, 0) : colours.fg, dark ? 0.35 : 0.04);
    root.style.background = `radial-gradient(ellipse at 50% 45%, #${centre.getHexString()} 0%, #${colours.bg.getHexString()} 55%, #${edge.getHexString()} 100%)`;
    halo.material.blending = dark ? THREE.AdditiveBlending : THREE.NormalBlending;
    halo.material.uniforms.strength.value = dark ? 0.55 : 0.16;
    halo.material.needsUpdate = true;
    stars.visible = dark;
    stars.material.color.copy(colours.fg);
    slider.style.setProperty("--soul-track", `#${colours.bg.clone().lerp(colours.fg, 0.3).getHexString()}`);
    slider.style.setProperty("--soul-thumb", `#${colours.bg.clone().lerp(colours.fg, 0.7).getHexString()}`);
    const b = colours.bg;
    labelHalo = `0 0 3px #${colours.bg.getHexString()}, 0 0 6px #${colours.bg.getHexString()}`;
    colours.labelBg = `rgba(${Math.round(b.r * 255)},${Math.round(b.g * 255)},${Math.round(b.b * 255)},0.62)`;
  }

  // ---- data --------------------------------------------------------------------
  async function loadProjects() {
    try {
      const projects = await host.api("/api/projects");
      for (const p of projects || []) projectSel.append(el("option", { value: String(p.id) }, p.name));
    } catch {
      /* without projects the list stays "all" */
    }
  }

  // keep: read memory again after an edit; things keep their places, the camera
  // stays and the chosen thing stays chosen.
  // A big memory is laid out a little at a time between frames, so the page
  // never freezes; the status shows how far it is.
  async function laidOut(g, sectorList, opts_) {
    const steps = layoutSteps(g, sectorList, opts_);
    let t0 = performance.now();
    for (;;) {
      const { done, value } = steps.next();
      if (done) return value;
      if (performance.now() - t0 > 12) {
        status.textContent = `Laying out… ${Math.round(value * 100)}%`;
        await new Promise((r) => setTimeout(r, 0));
        t0 = performance.now();
      }
    }
  }
  let loads = 0;
  async function load(keep = false) {
    const mine = ++loads;
    const before = keep ? { graph, pos, chosen: selected >= 0 ? graph.nodes[selected].id : null } : null;
    status.textContent = "Reading memory…";
    empty.style.display = "none";
    let things;
    let facts = null;
    try {
      // All of memory: a project sees its own things and those that hold everywhere (forProject).
      // The facts only give the timeline its times; without them there is none.
      [things, facts] = await Promise.all([host.api("/api/entities"), host.api("/api/facts/dates").catch(() => null)]);
      things = forProject(Array.isArray(things) ? things : [], projectSel.value);
    } catch (err) {
      status.textContent = `Could not read memory: ${err?.message || err}`;
      return;
    }
    status.textContent = "Laying out…";
    await new Promise((r) => setTimeout(r, 20));
    if (mine !== loads) return;
    // Laid out apart from what is drawn: the view keeps working meanwhile.
    const g = buildGraph(Array.isArray(things) ? things : []);
    const sl = sectors(g);
    const st = timeline(g, Array.isArray(facts?.facts) ? facts.facts : []);
    const big = Math.max(0, ...sl.map((s) => (s.lonely ? 0 : s.members.length)));
    const kept = before ? keepPlaces(before.graph, before.pos, g, { spacing: SPACING }) : null;
    const p = kept || (await laidOut(g, sl, { spacing: SPACING, iterations: big > 1500 ? 90 : big > 600 ? 160 : 260 }));
    if (mine !== loads) return; // a newer read has started
    graph = g;
    list = sl;
    steps = st;
    pos = p;
    setPlaying(false);
    at = Math.max(0, steps.length - 1);
    shownEdges = -1;
    slider.max = String(at);
    timebar.style.display = steps.length > 1 ? "flex" : "none";
    if (kept) for (const sec of list) measureSector(sec, pos, SPACING);
    selected = kept && before.chosen != null ? graph.nodes.findIndex((n) => n.id === before.chosen) : -1;
    hovered = -1;
    aim = -1;
    found = new Set();
    if (!kept) currentSector = -1;
    labelWidths.clear();
    buildScene();
    drawSectors();
    drawInfo();
    status.textContent = `${graph.nodes.length} things · ${graph.edges.length} links · ${list.length} sectors`;
    if (!graph.nodes.length) {
      empty.textContent = "No things in memory yet. Links appear when links are switched on on the Memory page and there are confirmed facts.";
      empty.style.display = "flex";
    }
    if (!kept) flyOverview(true);
    else if (selected >= 0) currentSector = graph.nodes[selected].sector;
    drawSectors();
    start();
  }

  function radius(n) {
    return 1.8 + Math.log2(1 + n.degree) * 0.9 + Math.min(n.facts, 40) * 0.02;
  }

  function buildScene() {
    if (nodeMesh) {
      scene.remove(nodeMesh);
      nodeMesh.dispose();
    }
    const count = graph.nodes.length;
    nodeMesh = new THREE.InstancedMesh(sphere, nodeMaterial, Math.max(count, 1));
    sphere.setAttribute("instanceAlpha", new THREE.InstancedBufferAttribute(new Float32Array(Math.max(count, 1)).fill(1), 1));
    nodeMesh.count = count;
    for (const n of graph.nodes) nodeMesh.setColorAt(n.index, colours.fg);
    scene.add(nodeMesh);
    halo.geometry.dispose();
    halo.geometry = new THREE.BufferGeometry();
    halo.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
    halo.geometry.setAttribute("size", new THREE.BufferAttribute(new Float32Array(count), 1));
    halo.geometry.setAttribute("alpha", new THREE.BufferAttribute(new Float32Array(count), 1));
    halo.geometry.setAttribute("tint", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
    resetAppear();
    placeNodes();
    const p = new Float32Array(graph.edges.length * 6);
    baseLines.geometry.dispose();
    baseLines.geometry = new THREE.BufferGeometry();
    baseLines.geometry.setAttribute("position", new THREE.BufferAttribute(p, 3));
    baseLines.geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(graph.edges.length * 8), 4));
    placeEdges();
    drawWhen();
    let far = SPACING * 10;
    for (const s of list) far = Math.max(far, Math.hypot(...s.centre) + s.radius);
    scene.fog.near = far * 0.6;
    scene.fog.far = far * 3.2;
    halo.material.uniforms.near.value = scene.fog.near;
    halo.material.uniforms.far.value = scene.fog.far;
    stars.scale.setScalar(far * 5);
    camera.far = far * 8;
    camera.updateProjectionMatrix();
    resetGlow();
    paint();
  }

  // ---- the timeline ----------------------------------------------------------------
  const last_ = () => Math.max(0, steps.length - 1);
  const timeOn = () => steps.length > 1 && at < last_();
  const step = () => Math.floor(at + 1e-9);
  const isShown = (i) => !timeOn() || !(graph.nodes[i].step > step());
  // Highlights walk only the links there now.
  const atStep = () => (timeOn() ? step() : Infinity);

  const edgeThere = (e) => !(e.step > atStep());

  // Coming and going is soft, however fast the timeline runs. A thing that comes
  // grows out of nothing while it fades in (FADE_IN seconds); a link fades in the
  // same way; one that goes fades out. Once a thing or a link has faded in, it
  // flashes: lights up bright at once and dies out within FLASH seconds; a link
  // that has faded in lights up the things at both its ends too. Each has `alpha` (how far it
  // is there, 0 … 1) and `flash` (seconds into its flash; FLASH when done).
  // Seconds on screen, not memory's own time.
  const FADE_IN = 1.5;
  const FLASH = 1;
  const FLASH_RISE = 0.08;
  const FADE_OUT = 0.4;
  const ease = (k) => k * k * (3 - 2 * k);
  const grow = (k) => 1 - (1 - k) ** 3;
  const pulse = (f) => (f >= FLASH ? 0 : f < FLASH_RISE ? f / FLASH_RISE : (1 - (f - FLASH_RISE) / (FLASH - FLASH_RISE)) ** 2);
  let nodeA = new Float64Array(0);
  let nodeF = new Float64Array(0);
  let edgeA = new Float64Array(0);
  let edgeF = new Float64Array(0);
  let settling = false;

  function resetAppear() {
    nodeA = new Float64Array(graph.nodes.length);
    edgeA = new Float64Array(graph.edges.length);
    nodeF = new Float64Array(graph.nodes.length).fill(FLASH);
    edgeF = new Float64Array(graph.edges.length).fill(FLASH);
    graph.nodes.forEach((n, i) => (nodeA[i] = isShown(i) ? 1 : 0));
    graph.edges.forEach((e, k) => (edgeA[k] = edgeThere(e) ? 1 : 0));
    shownEdges = edgeA.reduce((a, b) => a + b, 0);
    settling = false;
  }

  function stepAppear(dt) {
    if (!settling) return;
    let moving = false;
    let shapes = false;
    // Returns true when it has just finished fading in.
    const step_ = (A, F, i, on) => {
      const a = A[i];
      if (on) {
        if (a >= 1 && F[i] >= FLASH) return false;
        moving = true;
        if (a < 1) {
          if (a === 0) shapes = true;
          A[i] = Math.min(1, a + dt / FADE_IN);
          if (A[i] < 1) return false;
          F[i] = 0; // faded in: now it flashes
          return true;
        }
        F[i] = Math.min(FLASH, F[i] + dt);
        return false;
      } else {
        if (a === 0) return false;
        A[i] = Math.max(0, a - dt / FADE_OUT);
        F[i] = FLASH;
        if (A[i] === 0) shapes = true;
        moving = true;
        return false;
      }
    };
    for (let i = 0; i < nodeA.length; i++) step_(nodeA, nodeF, i, isShown(i));
    graph.edges.forEach((e, k) => {
      if (!step_(edgeA, edgeF, k, edgeThere(e))) return;
      for (const end of [e.a, e.b]) if (nodeA[end] >= 1) nodeF[end] = 0;
    });
    if (moving || shapes) {
      placeNodes();
      if (shapes) placeEdges();
      recolour();
    }
    settling = moving;
  }

  // A thing grows from nothing as it fades in; while it flashes it swells a little.
  const matrix = new THREE.Matrix4();
  function placeNodes() {
    if (!nodeMesh) return;
    const alpha = nodeMesh.geometry.getAttribute("instanceAlpha");
    const hp = halo.geometry.getAttribute("position");
    const hs = halo.geometry.getAttribute("size");
    const ha = halo.geometry.getAttribute("alpha");
    for (const n of graph.nodes) {
      const a = nodeA[n.index] ?? 1;
      const f = pulse(nodeF[n.index] ?? FLASH);
      const r = radius(n) * grow(a) * (1 + 0.35 * f);
      matrix.makeScale(r, r, r).setPosition(pos[n.index * 3], pos[n.index * 3 + 1], pos[n.index * 3 + 2]);
      nodeMesh.setMatrixAt(n.index, matrix);
      alpha?.setX(n.index, ease(a));
      if (hp) {
        hp.setXYZ(n.index, pos[n.index * 3], pos[n.index * 3 + 1], pos[n.index * 3 + 2]);
        hs.setX(n.index, r * 7);
        ha.setX(n.index, ease(a));
      }
    }
    nodeMesh.instanceMatrix.needsUpdate = true;
    if (alpha) alpha.needsUpdate = true;
    if (hp) hp.needsUpdate = hs.needsUpdate = ha.needsUpdate = true;
  }

  // A link fully gone: both ends at one point, so it draws nothing.
  function placeEdges() {
    const attr = baseLines.geometry.getAttribute("position");
    if (!attr) return;
    const p = attr.array;
    graph.edges.forEach((e, k) => {
      const b = (edgeA[k] ?? 1) === 0 ? e.a : e.b;
      p.set([pos[e.a * 3], pos[e.a * 3 + 1], pos[e.a * 3 + 2], pos[b * 3], pos[b * 3 + 1], pos[b * 3 + 2]], k * 6);
    });
    attr.needsUpdate = true;
  }

  // A little flash on top of the colour a thing or link has anyway.
  const flashColour = new THREE.Color();
  function flashed(c, f, strength) {
    const p = pulse(f);
    if (p > 0) c.lerp(flashColour, p * strength);
    return c;
  }

  function drawWhen() {
    if (steps.length < 2) return;
    const span = steps[steps.length - 1] - steps[0];
    const fmt = { day: "numeric", month: "short", year: "numeric" };
    if (span < 3 * 86400000) Object.assign(fmt, { hour: "2-digit", minute: "2-digit" });
    const s = step();
    let things = 0;
    for (const n of graph.nodes) if (!(n.step > s)) things++;
    when.textContent = `${new Date(steps[s]).toLocaleString(undefined, fmt)} · ${things} of ${graph.nodes.length}`;
    if (!slider.matches(":active")) slider.value = String(at);
  }

  function setAt(v) {
    at = Math.max(0, Math.min(last_(), v));
    let count = 0;
    for (const e of graph.edges) if (edgeThere(e)) count++;
    if (count !== shownEdges) {
      shownEdges = count;
      // The links there changed: the highlight walks again, without blinking.
      if (lit.focus >= 0) {
        light(lit.focus);
        recolour();
      }
    }
    settling = true;
    drawWhen();
    labelsDirty = true;
    start();
  }

  function setPlaying(on) {
    playing = on && steps.length > 1;
    playBtn.replaceChildren(icon(playing ? "pause" : "play"));
    playBtn.setAttribute("aria-label", playing ? "Pause" : "Play");
    playBtn.title = playing ? "Pause (Space)" : "Play (Space)";
    if (!timebar.matches(":hover")) timebar.style.opacity = playing ? "0.7" : "0.45";
  }

  function togglePlay() {
    if (playing) {
      setPlaying(false);
      return;
    }
    setPlaying(true);
    if (at >= last_()) setAt(0);
    start();
  }

  function stepPlay(dt) {
    if (!playing) return;
    // The whole memory in 8 to 40 seconds, whatever its size.
    const seconds = Math.max(8, Math.min(40, steps.length * 0.08));
    const next = at + (dt * last_()) / seconds;
    if (next >= last_()) {
      setPlaying(false);
      setAt(last_());
    } else setAt(next);
  }

  // ---- the highlight -------------------------------------------------------------
  // The thing under the mouse wins over the chosen one; nothing chosen and nothing
  // under the mouse is the calm graph. The highlight is soft: it fades in and out,
  // tints rather than recolours, and the rest of the graph dims only a little.
  const SOFT = 0.55; // how far the brightest link moves from calm towards the accent
  const FADE_MS = 380;
  let lit = { dist: new Map(), edges: new Map(), focus: -1 };
  let glow = 0; // 0 calm … 1 fully lit
  let glowTarget = 0;
  let glowLast = 0;

  function paint() {
    if (!nodeMesh) return;
    const focus = hovered >= 0 ? hovered : selected;
    if (focus >= 0 && focus !== lit.focus) {
      light(focus);
      glow = Math.min(glow, 0.35); // a new thing: fade in again from soft
    }
    glowTarget = focus >= 0 ? 1 : 0;
    recolour();
    start();
  }

  // What the highlight from a thing reaches, over the links there now.
  function light(focus) {
    const levels = opts.fade_levels;
    const dist = distances(graph, focus, levels, atStep());
    lit = { dist, edges: edgeBrightness(graph, dist, levels, atStep()), focus };
    buildGlow();
  }

  function resetGlow() {
    lit = { dist: new Map(), edges: new Map(), focus: -1 };
    glow = 0;
    glowTarget = 0;
    buildGlow();
  }

  function buildGlow() {
    if (glowLines) {
      scene.remove(glowLines);
      glowLines.geometry.dispose();
      glowLines = null;
    }
    if (!lit.edges.size) return;
    const p = [];
    for (const k of lit.edges.keys()) {
      const e = graph.edges[k];
      p.push(pos[e.a * 3], pos[e.a * 3 + 1], pos[e.a * 3 + 2], pos[e.b * 3], pos[e.b * 3 + 1], pos[e.b * 3 + 2]);
    }
    const g = new LineSegmentsGeometry();
    g.setPositions(p);
    glowLines = new LineSegments2(g, glowMaterial);
    glowLines.renderOrder = 1;
    scene.add(glowLines);
  }

  const WHITE = new THREE.Color(1, 1, 1);
  const calmNode = new THREE.Color();
  const lonelyNode = new THREE.Color();
  const nodeColour = new THREE.Color();
  const glowColour = new THREE.Color();
  const calmEdge = new THREE.Color();
  function recolour() {
    if (!nodeMesh) return;
    const k = glow * glow * (3 - 2 * glow); // smoothstep
    calmNode.copy(mix(colours.bg, colours.fg, colours.dark ? 0.62 : 0.55));
    flashColour.copy(colours.hl).lerp(colours.dark ? WHITE : colours.hl, 0.6);
    lonelyNode.copy(colours.bg).lerp(calmNode, 0.7);
    const tint = halo.geometry.getAttribute("tint");
    for (const n of graph.nodes) {
      const steps = lit.dist.get(n.index);
      const base = nodeColour.copy(list[n.sector]?.lonely ? lonelyNode : calmNode);
      let c;
      if (steps !== undefined) c = base.lerp(colours.hl, Math.max(0.3, nodeBrightness(steps)) * 0.8 * k);
      else if (found.has(n.index)) c = base.lerp(colours.hl, 0.5);
      else c = base.lerp(colours.bg, 0.3 * k);
      nodeMesh.setColorAt(n.index, flashed(c, nodeF[n.index] ?? FLASH, 1));
      // The halo: the thing's colour, brighter for a lit one.
      if (tint) {
        const lift = steps !== undefined ? 0.6 * k : found.has(n.index) ? 0.5 : 0;
        glowColour.copy(c).lerp(colours.hl, colours.dark ? lift * 0.5 : 0.35 + lift * 0.4);
        tint.setXYZ(n.index, glowColour.r, glowColour.g, glowColour.b);
      }
    }
    if (nodeMesh.instanceColor) nodeMesh.instanceColor.needsUpdate = true;
    if (tint) tint.needsUpdate = true;

    const colour = baseLines.geometry.getAttribute("color");
    calmEdge.copy(mix(colours.bg, colours.fg, 0.26 - 0.07 * k));
    if (colour) {
      for (let k = 0; k < graph.edges.length; k++) {
        const f = edgeF[k] ?? FLASH;
        const a = ease(edgeA[k] ?? 1);
        const c = f >= FLASH ? calmEdge : flashed(tmp.copy(calmEdge), f, 0.6);
        colour.setXYZW(k * 2, c.r, c.g, c.b, a);
        colour.setXYZW(k * 2 + 1, c.r, c.g, c.b, a);
      }
      colour.needsUpdate = true;
    }
    if (glowLines) {
      const c = [];
      for (const b of lit.edges.values()) {
        const col = glowColour.copy(calmEdge).lerp(colours.hl, b * SOFT * k);
        c.push(col.r, col.g, col.b, col.r, col.g, col.b);
      }
      glowLines.geometry.setColors(c);
      glowLines.visible = k > 0.01;
    }
    labelsDirty = true;
  }

  function stepGlow(now) {
    const dt = glowLast ? now - glowLast : 16;
    glowLast = now;
    if (glow === glowTarget) return;
    const step = dt / FADE_MS;
    glow = glowTarget > glow ? Math.min(glowTarget, glow + step) : Math.max(glowTarget, glow - step);
    if (glow === 0 && glowTarget === 0) {
      lit = { dist: new Map(), edges: new Map(), focus: -1 };
      buildGlow();
    }
    recolour();
  }

  function setHover(i) {
    clearTimeout(hoverWait);
    hoverWait = null;
    aim = i;
    if (i === hovered) return;
    hovered = i;
    canvas.style.cursor = i >= 0 ? "pointer" : "grab";
    paint();
  }
  // The mouse passing over many things lights none of them: a thing is lit
  // once the mouse has stayed on it for HOVER_MS, and the light goes once the
  // mouse has been off things for LEAVE_MS (so the gaps between things on a
  // way across the graph do not blink).
  const HOVER_MS = 140;
  const LEAVE_MS = 220;
  let hoverWait = null;
  let aim = -1;
  function hoverSoon(i) {
    if (i === aim) return;
    aim = i;
    clearTimeout(hoverWait);
    hoverWait = i === hovered ? null : setTimeout(() => setHover(i), i >= 0 ? HOVER_MS : LEAVE_MS);
    canvas.style.cursor = i >= 0 ? "pointer" : "grab";
  }

  function select(i, fly = false) {
    selected = i;
    if (i >= 0) currentSector = graph.nodes[i].sector;
    paint();
    drawInfo();
    drawSectors();
    if (fly && i >= 0) flyToNode(i);
  }

  // ---- panels ----------------------------------------------------------------------
  function drawSectors() {
    sectorBox.replaceChildren(el("div", { class: "section-title", style: { fontSize: "12px", padding: "2px 6px 6px" } }, "Sectors"));
    if (!list.length) {
      sectorBox.style.display = "none";
      return;
    }
    sectorBox.style.display = "";
    list.forEach((s, i) => {
      const b = el(
        "button",
        { type: "button", class: `btn btn-sm ${i === currentSector ? "" : "btn-ghost"}`, title: s.name },
        el("span", { style: { opacity: "0.6", width: "1.4em", display: "inline-block" } }, i < 9 ? String(i + 1) : "·"),
        el("span", { style: { flex: "1", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", textAlign: "left" } }, s.name),
        el("span", { style: { opacity: "0.6" } }, String(s.members.length)),
      );
      Object.assign(b.style, { display: "flex", width: "100%", gap: "6px", justifyContent: "flex-start", marginBottom: "2px" });
      b.onclick = () => flyToSector(i);
      sectorBox.append(b);
    });
  }

  // ---- a thing's card ------------------------------------------------------------
  // Its names, every fact about it and every link it is in, read from the core
  // when it opens; each can be edited where it is shown. A change reads memory
  // again (things keep their places) and the card again.
  let card = null; // { id, data } of the thing shown
  let cardAsked = 0;

  async function call(path, options) {
    try {
      return await host.api(path, options ? { ...options, body: options.body && JSON.stringify(options.body) } : undefined);
    } catch (err) {
      if (String(err?.message) !== "login") alert(err?.message || err);
      throw err;
    }
  }
  // Changed: read the graph and the card again.
  async function changed() {
    try {
      await load(true);
      drawInfo(true);
    } catch (err) {
      console.error("Soul:", err);
      status.textContent = `Could not draw memory again: ${err?.message || err}`;
    }
  }

  const small = (label, onclick, title = "") => {
    const b = el("button", { type: "button", class: "btn btn-ghost btn-sm", title }, label);
    Object.assign(b.style, { padding: "0 6px", minHeight: "0", height: "1.5rem" });
    b.onclick = onclick;
    return b;
  };
  const row = (...kids) => el("div", { style: { display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap" } }, ...kids);
  const heading = (text, ...right) => el("div", { style: { display: "flex", alignItems: "center", justifyContent: "space-between", marginTop: "12px", marginBottom: "4px" } }, el("div", { class: "section-title", style: { fontSize: "12px" } }, text), ...right);
  const input = (value, attrs = {}) => {
    const i = el("input", { class: "input", ...attrs });
    i.value = value ?? "";
    Object.assign(i.style, { fontSize: "13px", padding: "3px 8px" });
    return i;
  };

  // A thing picked by name from the graph, or a new name (pick(null, name)).
  function thingPicker(exclude, pick) {
    const box = el("div", { style: { flex: "1", minWidth: "8rem" } });
    const field = input("", { placeholder: "Other thing…", "aria-label": "Other thing" });
    field.style.width = "100%";
    // In the flow, not over the buttons under it.
    const hits = el("div", { style: { marginTop: "2px", display: "none", maxHeight: "10rem", overflowY: "auto" } });
    let chosen = null;
    const draw = () => {
      const q = field.value.trim();
      chosen = null;
      pick(null, q);
      hits.replaceChildren();
      if (!q) return (hits.style.display = "none");
      const found_ = search(graph, q, 8).filter((n) => n.id !== exclude);
      const exact = found_.some((n) => n.name.toLowerCase() === q.toLowerCase());
      for (const n of found_) {
        const b = el("button", { type: "button", class: "btn btn-ghost btn-sm" }, el("span", { style: { flex: "1", textAlign: "left" } }, n.name), el("span", { class: "hint" }, n.label || ""));
        Object.assign(b.style, { display: "flex", width: "100%", gap: "8px" });
        b.onmousedown = (ev) => ev.preventDefault();
        b.onclick = () => {
          field.value = n.name;
          chosen = n;
          pick(n, n.name);
          hits.style.display = "none";
        };
        hits.append(b);
      }
      if (!exact) hits.append(el("div", { class: "hint", style: { padding: "4px 8px" } }, `Enter: a new thing “${q}”`));
      hits.style.display = "";
    };
    field.addEventListener("input", draw);
    field.addEventListener("blur", () => setTimeout(() => (hits.style.display = "none"), 150));
    box.append(field, hits);
    box.field = field;
    box.chosen = () => chosen;
    return box;
  }

  function drawInfo(again = false) {
    if (selected < 0) {
      card = null;
      info.style.display = "none";
      return;
    }
    const n = graph.nodes[selected];
    info.style.display = "";
    if (!again && card?.id === n.id && card.data) return paintCard(n, card.data);
    if (!again || card?.id !== n.id) {
      card = { id: n.id, data: null };
      paintCard(n, null);
    }
    const mine = ++cardAsked;
    host
      .api(`/api/entities/${n.id}`)
      .then((data) => {
        if (mine !== cardAsked || card?.id !== n.id) return;
        card.data = data;
        paintCard(n, data);
      })
      .catch((err) => {
        if (mine !== cardAsked) return;
        info.append(el("p", { class: "hint" }, `Could not read it: ${err?.message || err}`));
      });
  }

  function paintCard(n, data) {
    const close = el("button", { type: "button", class: "btn btn-ghost btn-sm", title: "Close (Esc)", style: { float: "right" } }, "×");
    close.onclick = () => select(-1);
    const t = data || { id: n.id, name: n.name, label: n.label, aliases: n.aliases, project: n.project, facts: n.facts, owner: n.owner };
    const title = el("div", { class: "section-title" }, t.name);
    const meta = [t.owner ? "you" : "", t.label, t.project || "everywhere", `facts: ${t.facts}`, `links: ${n.degree}`].filter(Boolean).join(" · ");
    const head = el("div", {}, title, el("p", { class: "hint", style: { marginTop: "2px" } }, meta));
    if (t.aliases?.length) head.append(el("p", { class: "hint", style: { marginTop: "2px" } }, `Other names: ${t.aliases.join(", ")}`));
    const actions = row(
      small("Fly to it", () => flyToNode(selected), "F"),
      small("Edit", () => editNames(t)),
      small("Merge into…", () => mergeInto(t)),
      small("Delete", () => {
        if (!confirm(`Forget ${t.name} and its links? The facts stay.`)) return;
        call(`/api/entities/${n.id}`, { method: "DELETE" }).then(() => {
          selected = -1;
          return changed();
        }).catch(() => {});
      }),
    );
    actions.style.marginTop = "6px";
    info.replaceChildren(close, head, actions);
    if (!data) {
      info.append(el("p", { class: "hint", style: { marginTop: "10px" } }, "Reading…"));
      return;
    }
    info.append(linksPart(n, data), factsPart(n, data));
  }

  function editNames(t) {
    const name = input(t.name, { "aria-label": "Name" });
    const label = input(t.label, { placeholder: "label, for example person", "aria-label": "Label" });
    const aliases = input((t.aliases || []).join(", "), { placeholder: "other names, comma-separated", "aria-label": "Other names" });
    for (const f of [name, label, aliases]) f.style.width = "100%";
    const save = el("button", { type: "button", class: "btn btn-sm btn-primary" }, "Save");
    save.onclick = () =>
      call(`/api/entities/${t.id}`, { method: "PUT", body: { name: name.value, label: label.value, aliases: aliases.value.split(",").map((a) => a.trim()).filter(Boolean) } })
        .then(changed)
        .catch(() => {});
    const cancel = el("button", { type: "button", class: "btn btn-sm" }, "Cancel");
    cancel.onclick = () => drawInfo();
    const form = el("div", { style: { display: "grid", gap: "6px", marginTop: "6px" } }, name, label, aliases, row(save, cancel));
    info.replaceChildren(form);
    name.focus();
  }

  function mergeInto(t) {
    let target = null;
    const picker = thingPicker(t.id, (node) => (target = node));
    const go = el("button", { type: "button", class: "btn btn-sm btn-primary" }, "Merge");
    go.onclick = () => {
      if (!target) return alert("Pick the thing to merge into from the list.");
      if (!confirm(`Merge ${t.name} into ${target.name}? Its names, facts and links move over.`)) return;
      const into = target.id;
      call(`/api/entities/${t.id}/merge`, { method: "POST", body: { into } })
        .then(async () => {
          await load(true);
          const i = graph.nodes.findIndex((x) => x.id === into);
          select(i);
        })
        .catch(() => {});
    };
    const cancel = el("button", { type: "button", class: "btn btn-sm" }, "Cancel");
    cancel.onclick = () => drawInfo();
    info.replaceChildren(el("div", { class: "section-title" }, `Merge ${t.name} into…`), el("div", { style: { display: "grid", gap: "6px", marginTop: "6px" } }, picker, row(go, cancel)));
    picker.field.focus();
  }

  // Links: "→ works at Acme" (this thing does it), "← owns" (the other one does).
  function linksPart(n, data) {
    const part = el("div", {});
    const add = small("+ Link", () => newLink(), "Link this thing to another one, or to a new one");
    part.append(heading(`Links (${data.links.length})`, add));
    const form = el("div", {});
    part.append(form);
    function newLink() {
      let other = null;
      let name = "";
      const relation = input("", { placeholder: "relation, for example works at", "aria-label": "Relation" });
      relation.style.flex = "1";
      const dir = el("button", { type: "button", class: "btn btn-sm", title: "Which way the link goes" }, "→");
      let out = true;
      dir.onclick = () => {
        out = !out;
        dir.textContent = out ? "→" : "←";
      };
      const picker = thingPicker(n.id, (node, text) => {
        other = node;
        name = text;
      });
      const save = el("button", { type: "button", class: "btn btn-sm btn-primary" }, "Add");
      const submit = () => {
        if (!relation.value.trim() || !(other || name)) return;
        // ← : the other thing (or the new one) does it to this one.
        const body = { subject_id: n.id, relation: relation.value, reverse: !out, ...(other ? { object_id: other.id } : { object_name: name }) };
        call("/api/links", { method: "POST", body }).then(changed).catch(() => {});
      };
      save.onclick = submit;
      for (const f of [relation, picker.field]) f.addEventListener("keydown", (ev) => ev.key === "Enter" && submit());
      const cancel = el("button", { type: "button", class: "btn btn-sm" }, "Cancel");
      cancel.onclick = () => form.replaceChildren();
      form.replaceChildren(el("div", { style: { display: "grid", gap: "6px", margin: "4px 0 8px" } }, row(dir, relation), row(picker), row(save, cancel), el("p", { class: "hint", style: { fontSize: "11px" } }, "Saved as your confirmed fact, “A relation B.”: search finds it, and deleting the link deletes that fact.")));
      relation.focus();
    }
    const ul = el("ul", { style: { display: "grid", gap: "2px" } });
    for (const lk of data.links) {
      const outward = lk.subject_id === n.id;
      const otherId = outward ? lk.object_id : lk.subject_id;
      const otherName = outward ? lk.object : lk.subject;
      const go = el("button", { type: "button", class: "btn btn-ghost btn-sm", style: { padding: "0 4px", minHeight: "0", height: "1.4rem" } }, otherName);
      go.onclick = () => {
        const i = graph.nodes.findIndex((x) => x.id === otherId);
        if (i >= 0) select(i, true);
      };
      go.onmouseenter = () => {
        const i = graph.nodes.findIndex((x) => x.id === otherId);
        if (i >= 0) setHover(i);
      };
      go.onmouseleave = () => setHover(-1);
      const rel = el("span", { class: "hint", title: lk.owner_link ? "You drew this link" : `From fact #${lk.fact_id}: ${lk.fact}` }, `${outward ? "→" : "←"} ${lk.relation}`);
      const li = el("li", {}, row(rel, go, el("span", { style: { flex: "1" } }), small("Edit", () => editLink(li, lk)), small("×", () => eraseLink(lk), "Delete this link")));
      ul.append(li);
    }
    if (!data.links.length) ul.append(el("li", { class: "hint" }, "No links yet."));
    part.append(ul);
    return part;
  }

  function editLink(li, lk) {
    const relation = input(lk.relation, { "aria-label": "Relation" });
    relation.style.flex = "1";
    const save = () => call(`/api/links/${lk.id}`, { method: "PUT", body: { relation: relation.value } }).then(changed).catch(() => {});
    relation.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") save();
      if (ev.key === "Escape") drawInfo();
    });
    li.replaceChildren(row(el("span", { class: "hint" }, `${lk.subject} —`), relation, el("span", { class: "hint" }, `— ${lk.object}`), small("Save", save), small("Cancel", () => drawInfo())));
    relation.focus();
  }

  function eraseLink(lk) {
    const text = `${lk.subject} — ${lk.relation} — ${lk.object}`;
    const ask = lk.owner_link ? `Delete the link “${text}”?` : `Delete the link “${text}”? Its fact #${lk.fact_id} stays (edit the fact to change what it says).`;
    if (confirm(ask)) call(`/api/links/${lk.id}`, { method: "DELETE" }).then(changed).catch(() => {});
  }

  function factsPart(n, data) {
    const part = el("div", {});
    const form = el("div", {});
    const add = small("+ Fact", () => {
      const box = el("textarea", { class: "input", rows: "2", placeholder: `A fact about ${data.name}`, "aria-label": "New fact" });
      Object.assign(box.style, { fontSize: "13px", width: "100%" });
      const save = el("button", { type: "button", class: "btn btn-sm btn-primary" }, "Add");
      save.onclick = () => box.value.trim() && call(`/api/entities/${n.id}/facts`, { method: "POST", body: { text: box.value, project_id: data.project_id } }).then(changed).catch(() => {});
      const cancel = el("button", { type: "button", class: "btn btn-sm" }, "Cancel");
      cancel.onclick = () => form.replaceChildren();
      form.replaceChildren(el("div", { style: { display: "grid", gap: "6px", margin: "4px 0 8px" } }, box, row(save, cancel)));
      box.focus();
    }, "Write a fact about this thing: confirmed at once");
    part.append(heading(`Facts (${data.facts_about.length})`, add), form);
    const ul = el("ul", { style: { display: "grid", gap: "8px" } });
    for (const f of data.facts_about) {
      const when = new Date(f.at).toLocaleDateString();
      const li = el("li", {});
      const show = () =>
        li.replaceChildren(
          el("div", { style: { lineHeight: "1.4" } }, f.text),
          row(
            el("span", { class: "hint", style: { fontSize: "11px" } }, [`#${f.id}`, f.status === "proposed" ? "proposed" : "", f.project || "everywhere", when, f.owner_link ? "your link" : ""].filter(Boolean).join(" · ")),
            el("span", { style: { flex: "1" } }),
            small("Edit", edit),
            small("×", () => {
              if (confirm(f.owner_link ? "Forget this fact? The link you drew goes with it." : "Forget this fact? Its links go with it.")) call(`/api/facts/${f.id}`, { method: "DELETE" }).then(changed).catch(() => {});
            }, "Delete this fact"),
          ),
        );
      const edit = () => {
        const box = el("textarea", { class: "input", rows: "3", "aria-label": `Fact ${f.id}` });
        box.value = f.text;
        Object.assign(box.style, { fontSize: "13px", width: "100%" });
        const save = el("button", { type: "button", class: "btn btn-sm btn-primary" }, "Save");
        // Its days stay as they are; the Memory page sets them.
        save.onclick = () =>
          call(`/api/facts/${f.id}`, { method: "PUT", body: { text: box.value, project_id: f.project_id, remind_on: f.remind_on, remind_time: f.remind_time, holds_until: f.holds_until } })
            .then(changed)
            .catch(() => {});
        const cancel = el("button", { type: "button", class: "btn btn-sm" }, "Cancel");
        cancel.onclick = show;
        li.replaceChildren(el("div", { style: { display: "grid", gap: "6px" } }, box, row(save, cancel)));
        box.focus();
      };
      show();
      ul.append(li);
    }
    if (!data.facts_about.length) ul.append(el("li", { class: "hint" }, "No facts yet."));
    part.append(ul);
    return part;
  }

  function drawResults() {
    const q = search_.value;
    const hits = search(graph, q, 10);
    found = new Set(q.trim() ? search(graph, q, 40).map((n) => n.index) : []);
    paint();
    results.replaceChildren();
    if (!q.trim()) {
      results.style.display = "none";
      return;
    }
    results.style.display = "";
    if (!hits.length) {
      results.append(el("div", { class: "hint", style: { padding: "6px 8px" } }, "Nothing found"));
      return;
    }
    for (const n of hits) {
      const b = el(
        "button",
        { type: "button", class: "btn btn-ghost btn-sm" },
        el("span", { style: { flex: "1", textAlign: "left" } }, n.name),
        el("span", { class: "hint" }, n.label || ""),
      );
      Object.assign(b.style, { display: "flex", width: "100%", gap: "8px" });
      b.onmousedown = (ev) => ev.preventDefault();
      b.onclick = () => pick(n.index);
      b.onmouseenter = () => setHover(n.index);
      b.onmouseleave = () => setHover(-1);
      results.append(b);
    }
  }

  function pick(i) {
    results.style.display = "none";
    setHover(-1);
    select(i, true);
    root.focus({ preventScroll: true });
  }

  // ---- flight ----------------------------------------------------------------------
  let fly = null;
  function flyTo(target, distance, instant = false) {
    const dir = camera.position.clone().sub(controls.target);
    if (dir.lengthSq() < 1e-6) dir.set(0, 0, 1);
    dir.normalize();
    const to = new THREE.Vector3(...target);
    const cam = to.clone().add(dir.multiplyScalar(distance));
    if (instant) {
      controls.target.copy(to);
      camera.position.copy(cam);
      fly = null;
      return;
    }
    fly = { t0: performance.now(), from: [camera.position.clone(), controls.target.clone()], to: [cam, to] };
    start();
  }
  function stepFly(now) {
    if (!fly) return;
    const k = Math.min(1, (now - fly.t0) / 750);
    const e = k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2;
    camera.position.lerpVectors(fly.from[0], fly.to[0], e);
    controls.target.lerpVectors(fly.from[1], fly.to[1], e);
    if (k >= 1) fly = null;
  }
  function flyToNode(i) {
    currentSector = graph.nodes[i].sector;
    drawSectors();
    // Close enough to read it, far enough to see its neighbours.
    let reach = SPACING * 2;
    for (const { other } of graph.nodes[i].links) {
      reach = Math.max(reach, Math.hypot(pos[other * 3] - pos[i * 3], pos[other * 3 + 1] - pos[i * 3 + 1], pos[other * 3 + 2] - pos[i * 3 + 2]));
    }
    flyTo([pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]], Math.min(reach, SPACING * 12) * 1.9);
  }
  function flyToSector(i) {
    const s = list[i];
    if (!s) return;
    currentSector = i;
    drawSectors();
    flyTo(s.centre, Math.max(SPACING * 3, s.radius * 2.4));
  }
  function flyOverview(instant = false) {
    currentSector = -1;
    drawSectors();
    let r = SPACING * 3;
    for (const s of list) r = Math.max(r, Math.hypot(...s.centre) + s.radius);
    flyTo([0, 0, 0], r * 2.1, instant);
  }

  // ---- free movement -------------------------------------------------------------------
  const keys = new Set();
  const typing = (t) => t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable);
  function onKeyDown(ev) {
    if (!running || typing(ev.target) || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    const k = ev.key.toLowerCase();
    if (MOVE_KEYS.includes(ev.code)) {
      keys.add(ev.code);
      ev.preventDefault();
      start();
    } else if (/^Digit[1-9]$/.test(ev.code)) {
      flyToSector(Number(ev.code.slice(5)) - 1);
    } else if (ev.code === "Digit0") {
      flyOverview();
    } else if (ev.code === "Space") {
      if (ev.target?.tagName === "BUTTON" || ev.target === slider) return;
      ev.preventDefault();
      togglePlay();
    } else if (ev.code === "KeyF") {
      if (selected >= 0) flyToNode(selected);
    } else if (k === "escape") {
      search_.value = "";
      drawResults();
      select(-1);
    } else if (k === "/") {
      ev.preventDefault();
      search_.focus();
    }
  }
  const onKeyUp = (ev) => keys.delete(ev.code);
  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("keyup", onKeyUp);
  window.addEventListener("blur", () => keys.clear());

  const fwd = new THREE.Vector3();
  const side = new THREE.Vector3();
  const move = new THREE.Vector3();
  function stepKeys(dt) {
    if (!keys.size) return;
    const has = (...k) => k.some((x) => keys.has(x));
    camera.getWorldDirection(fwd);
    side.crossVectors(fwd, camera.up).normalize();
    move.set(0, 0, 0);
    if (has("KeyW", "ArrowUp")) move.add(fwd);
    if (has("KeyS", "ArrowDown")) move.sub(fwd);
    if (has("KeyD", "ArrowRight")) move.add(side);
    if (has("KeyA", "ArrowLeft")) move.sub(side);
    if (has("KeyE")) move.add(camera.up);
    if (has("KeyQ")) move.sub(camera.up);
    if (!move.lengthSq()) return;
    const dist = camera.position.distanceTo(controls.target);
    const speed = Math.max(SPACING * 2, dist * 0.9) * opts.speed;
    move.normalize().multiplyScalar(speed * dt);
    fly = null;
    camera.position.add(move);
    controls.target.add(move);
  }

  // ---- labels and picking ---------------------------------------------------------------
  const measure = document.createElement("canvas").getContext("2d");
  measure.font = FONT;
  const labelWidths = new Map();
  const textOf = (n) => n.name;
  const widthOf = (n) => {
    if (!labelWidths.has(n.index)) labelWidths.set(n.index, Math.ceil(measure.measureText(textOf(n)).width) + 10);
    return labelWidths.get(n.index);
  };
  const pool = new Map(); // node index → its label
  let underMouse = null; // {node, x, y}: the label the mouse is on
  let labelsDirty = true;
  let lastCam = "";
  let moving = false;
  let sx = new Float32Array(0);
  let sy = new Float32Array(0);
  let sr = new Float32Array(0);
  let sd = new Float32Array(0);
  const v = new THREE.Vector3();

  function project(w, h) {
    const count = graph.nodes.length;
    if (sx.length !== count) {
      sx = new Float32Array(count);
      sy = new Float32Array(count);
      sr = new Float32Array(count);
      sd = new Float32Array(count);
    }
    const f = h / 2 / Math.tan((camera.fov * Math.PI) / 360);
    camera.updateMatrixWorld();
    const inv = camera.matrixWorldInverse;
    for (let i = 0; i < count; i++) {
      v.set(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]).applyMatrix4(inv);
      const d = -v.z;
      sd[i] = d;
      if (d <= camera.near || !isShown(i)) {
        sr[i] = -1;
        continue;
      }
      sx[i] = w / 2 + (v.x / d) * f;
      sy[i] = h / 2 - (v.y / d) * f;
      sr[i] = (radius(graph.nodes[i]) / d) * f;
    }
  }

  function drawLabels(w, h) {
    const count = graph.nodes.length;
    // Nearer than the point the camera looks at: labelled first; behind it: fading.
    const look = Math.max(SPACING * 2, camera.position.distanceTo(controls.target));
    const cand = [];
    const pts = [];
    for (let i = 0; i < count; i++) {
      if (sr[i] < 0 || sx[i] < -50 || sx[i] > w + 50 || sy[i] < -20 || sy[i] > h + 20) continue;
      const steps = lit.dist.get(i);
      const isLit = steps !== undefined;
      const isFound = found.has(i);
      // Far things fade and lose their labels first; lit and found ones keep them.
      const nearness = Math.max(0, Math.min(1, 1.6 - sd[i] / look));
      if (!isLit && !isFound && nearness <= 0.05) continue;
      const n = graph.nodes[i];
      let score = nearness * 4 + Math.log2(1 + n.degree) * 0.6 + sr[i] * 0.08;
      if (isFound) score += 50;
      // A hovered thing brings in only its own neighbours' labels; the rest stay put.
      // A chosen thing (clicked) may show labels further along its links.
      if (isLit && (hovered < 0 || steps <= 1)) score += 100 - steps * 10;
      if (i === selected) score += 200;
      if (i === hovered) score += 300;
      // A label already shown keeps its place before a new one takes it.
      const had = pool.get(i);
      if (had) score += 2.5;
      cand.push({ node: i, x: sx[i], y: sy[i], r: Math.max(sr[i], 2), w: widthOf(n), h: 18, score, isLit, nearness, prefer: had?._slot ?? -1 });
      if (isLit || i === selected) pts.push({ node: i, x: sx[i], y: sy[i], r: Math.max(sr[i], 3) });
    }
    if (underMouse) {
      const c = cand.find((x) => x.node === underMouse.node);
      if (c && !moving) {
        c.fixed = { x: underMouse.x, y: underMouse.y };
        c.score = Infinity;
      } else underMouse = null;
    }
    cand.sort((a, b) => b.score - a.score);
    for (const c of cand.slice(0, opts.labels)) if (!c.isLit) pts.push({ node: c.node, x: c.x, y: c.y, r: Math.max(c.r, 2) });
    let near = 0;
    if (hovered >= 0) for (const d of lit.dist.values()) if (d <= 1) near++;
    const most = hovered >= 0 ? opts.labels + Math.min(near, 12) : Math.max(opts.labels, Math.min(lit.dist.size, 60));
    const box = root.getBoundingClientRect();
    const blocked = [sectorBox, info, timebar, help, toolbar]
      .filter((b) => b.style.display !== "none" && root.contains(b))
      .map((b) => {
        const r = b.getBoundingClientRect();
        return { x: r.left - box.left, y: r.top - box.top, w: r.width, h: r.height };
      });
    const placed = placeLabels(cand, { width: w, height: h, most, points: pts, blocked });
    const byNode = new Map(cand.map((c) => [c.node, c]));
    const shown = new Set(placed.map((p) => p.node));
    // A label no longer placed fades out where it was; it is dropped once faded,
    // and comes back without blinking if it is placed again meanwhile.
    for (const [node, d] of pool) {
      if (shown.has(node) || d._gone) continue;
      d._gone = true;
      d.style.opacity = "0";
      d.style.pointerEvents = "none";
      setTimeout(() => {
        if (d._gone && pool.get(node) === d) {
          d.remove();
          pool.delete(node);
        }
      }, LABEL_FADE_MS + 40);
    }
    const gk = glow * glow * (3 - 2 * glow);
    const fg = `#${colours.fg.getHexString()}`;
    const soft = `#${colours.fg.clone().lerp(colours.hl, 0.75 * gk).getHexString()}`;
    const hl = `#${colours.hl.getHexString()}`;
    for (const p of placed) {
      const c = byNode.get(p.node);
      const n = graph.nodes[p.node];
      let d = pool.get(p.node);
      if (!d) {
        d = el("div", {
          style: { position: "absolute", left: "0", top: "0", font: FONT, lineHeight: "18px", height: "18px", padding: "0 5px", borderRadius: "5px", whiteSpace: "nowrap", pointerEvents: "auto", cursor: "pointer", userSelect: "none", opacity: "0", transition: `opacity ${LABEL_FADE_MS}ms ease` },
        });
        d.textContent = textOf(n);
        const node = p.node;
        d.onmouseenter = () => {
          underMouse = { node, x: d._x, y: d._y };
          hoverSoon(node);
        };
        d.onmouseleave = () => {
          underMouse = null;
          hoverSoon(-1);
        };
        d.onclick = () => select(node);
        d.ondblclick = () => select(node, true);
        labels.append(d);
        pool.set(p.node, d);
      }
      d.style.pointerEvents = "auto";
      d._x = p.x;
      d._slot = p.slot;
      d._y = p.y;
      d.style.transform = `translate(${Math.round(p.x)}px, ${Math.round(p.y)}px)`;
      d._gone = false;
      const strong = p.node === hovered || p.node === selected;
      // A name comes like its thing: fades in, then flashes and settles.
      const fl = pulse(nodeF[p.node] ?? FLASH);
      const colour = c.isLit ? soft : found.has(p.node) ? hl : fg;
      d.style.color = fl > 0 ? `#${new THREE.Color(colour).lerp(flashColour, fl * 0.5).getHexString()}` : colour;
      d.style.textShadow = fl > 0 ? `0 0 ${(6 * fl).toFixed(1)}px #${flashColour.getHexString()}` : labelHalo;
      d.style.fontWeight = strong ? "600" : "400";
      d.style.background = strong ? colours.labelBg : "transparent";
      const calm = 0.35 + c.nearness * 0.6;
      const lit_ = c.isLit ? Math.max(0.5, nodeBrightness(lit.dist.get(p.node))) : 0;
      const there = ease(nodeA[p.node] ?? 1);
      d.style.opacity = String(Math.min(1, there * (c.isLit ? calm + (lit_ - calm) * gk : found.has(p.node) ? 1 : calm * (1 - 0.35 * gk)) + fl * 0.25));
    }
  }

  let mouse = null;
  let down = null;
  canvas.addEventListener("pointermove", (ev) => {
    const r = canvas.getBoundingClientRect();
    mouse = { x: ev.clientX - r.left, y: ev.clientY - r.top };
    if (!down) hoverAt(mouse.x, mouse.y);
  });
  canvas.addEventListener("pointerleave", () => {
    mouse = null;
    hoverSoon(-1);
  });
  canvas.addEventListener("pointerdown", (ev) => {
    // No text selection starts here, by a drag or a double click.
    ev.preventDefault();
    down = { x: ev.clientX, y: ev.clientY };
    canvas.style.cursor = "grabbing";
    root.focus({ preventScroll: true });
  });
  canvas.addEventListener("pointerup", (ev) => {
    const click = down && Math.hypot(ev.clientX - down.x, ev.clientY - down.y) < 5;
    down = null;
    canvas.style.cursor = hovered >= 0 ? "pointer" : "grab";
    // A click picks what is under the mouse now, lit or not yet.
    if (click) select(aim);
  });
  canvas.addEventListener("dblclick", (ev) => {
    ev.preventDefault();
    if (aim >= 0) select(aim, true);
  });
  function hoverAt(x, y) {
    let best = -1;
    let bestD = Infinity;
    for (let i = 0; i < graph.nodes.length; i++) {
      if (sr[i] < 0) continue;
      const d = Math.hypot(sx[i] - x, sy[i] - y);
      if (d <= Math.max(sr[i] + 3, 8) && sd[i] < bestD) {
        best = i;
        bestD = sd[i];
      }
    }
    hoverSoon(best);
  }

  // ---- the loop ------------------------------------------------------------------------
  let w = 0;
  let h = 0;
  const size = () => {
    const nw = root.clientWidth;
    const nh = root.clientHeight;
    if (!nw || !nh || (nw === w && nh === h)) return;
    w = nw;
    h = nh;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    glowMaterial.resolution.set(w, h);
    halo.material.uniforms.scale.value = (h * renderer.getPixelRatio()) / (2 * Math.tan((camera.fov * Math.PI) / 360));
    halo.material.uniforms.least.value = 5 * renderer.getPixelRatio();
    labelsDirty = true;
  };
  new ResizeObserver(() => {
    size();
    start();
  }).observe(root);

  const visible = () => root.isConnected && (root.offsetParent !== null || document.fullscreenElement === root);
  let last = 0;
  function frame(now) {
    if (!visible()) {
      running = false;
      keys.clear();
      return;
    }
    const dt = Math.min(0.1, (now - (last || now)) / 1000);
    last = now;
    size();
    stepFly(now);
    stepGlow(now);
    stepKeys(dt);
    stepPlay(dt);
    stepAppear(dt);
    controls.autoRotate = opts.spin && !fly && !keys.size && hovered < 0;
    const turning = controls.update();
    renderer.render(scene, camera);
    const cam = `${camera.position.x.toFixed(2)},${camera.position.y.toFixed(2)},${camera.position.z.toFixed(2)},${controls.target.x.toFixed(2)},${w},${h}`;
    moving = cam !== lastCam;
    if (moving || labelsDirty) {
      lastCam = cam;
      labelsDirty = false;
      project(w, h);
      drawLabels(w, h);
    }
    // Drawn only while something moves: a still graph costs nothing. Anything
    // that changes the view (the mouse, a key, a panel, the data) calls start().
    if (fly || keys.size || playing || settling || glow !== glowTarget || controls.autoRotate || turning || moving || labelsDirty) {
      requestAnimationFrame(frame);
    } else running = false;
  }
  function start() {
    if (running || !visible()) return;
    running = true;
    last = 0;
    glowLast = 0;
    requestAnimationFrame(frame);
  }

  // ---- wiring ------------------------------------------------------------------------
  search_.addEventListener("input", drawResults);
  search_.addEventListener("focus", () => search_.value && drawResults());
  search_.addEventListener("blur", () => setTimeout(() => (results.style.display = "none"), 150));
  search_.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      const first = search(graph, search_.value, 1)[0];
      if (first) pick(first.index);
    } else if (ev.key === "Escape") {
      search_.value = "";
      drawResults();
      search_.blur();
    }
  });
  playBtn.onclick = togglePlay;
  slider.addEventListener("input", () => {
    if (playing) setPlaying(false);
    setAt(Number(slider.value));
  });
  slider.addEventListener("keydown", (ev) => {
    if (ev.code === "Space") {
      ev.preventDefault();
      togglePlay();
    }
  });
  projectSel.addEventListener("change", () => load());
  reload.onclick = () => load();
  overview.onclick = () => flyOverview();
  full.onclick = () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else root.requestFullscreen?.().catch(() => {});
  };
  document.addEventListener("fullscreenchange", () => {
    full.textContent = document.fullscreenElement === root ? "Exit full screen" : "Full screen";
    if (document.fullscreenElement === root) root.prepend(toolbar);
    else if (toolbar.parentElement === root) root.before(toolbar);
    Object.assign(toolbar.style, document.fullscreenElement === root
      ? { position: "absolute", zIndex: 6, left: "50%", transform: "translateX(-50%)", top: "10px", marginBottom: "0" }
      : { position: "", zIndex: "", left: "", transform: "", top: "", marginBottom: "10px" });
    sectorBox.style.top = info.style.top = document.fullscreenElement === root ? "56px" : "10px";
    start();
  });

  // Memory changed elsewhere (a chat, the Memory role, the Memory page): read it
  // again while the page is shown, things keeping their places. Not while the
  // owner is typing in the card; then once they are done.
  let events = null;
  let mark = null;
  let behind = false;
  const editing = () => info.contains(document.activeElement) && typing(document.activeElement);
  function follow(on) {
    if (!on) {
      events?.close();
      events = null;
      return;
    }
    if (events || typeof EventSource === "undefined") return;
    events = new EventSource("/api/entities/events");
    events.addEventListener("change", (ev) => {
      let now;
      try {
        now = JSON.parse(ev.data).mark;
      } catch {
        return;
      }
      const first = mark === null;
      if (now === mark) return;
      mark = now;
      if (first) return;
      if (editing()) behind = true;
      else load(true).then(() => drawInfo(true));
    });
  }
  info.addEventListener("focusout", () =>
    setTimeout(() => {
      if (behind && !editing()) {
        behind = false;
        load(true).then(() => drawInfo(true));
      }
    }, 200),
  );

  readTheme();
  loadProjects();
  load();
  follow(true);

  return {
    shown(on) {
      follow(on);
      if (on) start();
    },
    theme() {
      readTheme();
      paint();
      start();
    },
  };
}

// Any CSS colour (Omniscient's are oklch) as rgb(), read back from one pixel.
const pixel = typeof document !== "undefined" ? document.createElement("canvas").getContext("2d", { willReadFrequently: true }) : null;
function cssColour(value) {
  if (!pixel) return value;
  pixel.clearRect(0, 0, 1, 1);
  pixel.fillStyle = "#000";
  pixel.fillStyle = value;
  pixel.fillRect(0, 0, 1, 1);
  const [r, g, b, a] = pixel.getImageData(0, 0, 1, 1).data;
  return a === 0 ? null : `rgb(${r}, ${g}, ${b})`;
}

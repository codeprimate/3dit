// 3dit scene viewer: one SHARP scene, seen from near its source camera, beside the original.
// The page inlines everything (the code, the scene as SPZ, the original JPEG): it opens from a file.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

const $ = (id) => document.getElementById(id);
const app = $("app");
const stage = $("stage");
const canvas = $("view");
const original = $("original");
const status = $("status");
const show3d = $("show-3d");
const showOriginal = $("show-original");

const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.add(new SparkRenderer({ renderer }));
const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);
const controls = new OrbitControls(camera, canvas);
controls.enablePan = false;
controls.enableDamping = true;

const deg = (d) => (d * Math.PI) / 180;
let view = null; // the scene's camera: fov_deg, aspect, d_focus
let showingOriginal = false;

function render() {
  controls.update();
  renderer.render(scene, camera);
}

// Fit the source frame inside the stage, like the original image: in a stage narrower
// than the photo, widen the vertical view so the photo's full width still shows.
function resize() {
  const { clientWidth: w, clientHeight: h } = stage;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  if (view) {
    const fit = Math.max(1, view.aspect / camera.aspect);
    camera.fov = (2 * Math.atan(Math.tan(deg(view.fov_deg) / 2) * fit) * 180) / Math.PI;
  }
  camera.updateProjectionMatrix();
}

// The 3D view pauses while the original shows.
function setView(wantOriginal) {
  showingOriginal = wantOriginal;
  original.hidden = !showingOriginal;
  canvas.hidden = showingOriginal;
  show3d.setAttribute("aria-pressed", String(!showingOriginal));
  showOriginal.setAttribute("aria-pressed", String(showingOriginal));
  renderer.setAnimationLoop(showingOriginal ? null : render);
}

function setPanel(open) {
  app.classList.toggle("collapsed", !open);
  $("reopen").hidden = open;
}

// SHARP's frame is OpenCV's (x right, y down, z forward, camera at the origin).
// Turning the scene 180° about x puts it in three.js's frame (y up, camera looking down -z).
function frame(limits) {
  const d = view.d_focus;
  camera.position.set(0, 0, 0);
  controls.target.set(0, 0, -d);
  // Azimuth is measured around y from the target-to-camera direction (+z here): 0 is the source view.
  // 180° or more is a full turn (a character sheet): no stop, so it wraps.
  const full = limits.yaw_deg >= 180;
  controls.minAzimuthAngle = full ? -Infinity : -deg(limits.yaw_deg);
  controls.maxAzimuthAngle = full ? Infinity : deg(limits.yaw_deg);
  controls.minPolarAngle = Math.PI / 2 - deg(limits.pitch_deg);
  controls.maxPolarAngle = Math.PI / 2 + deg(limits.pitch_deg);
  controls.minDistance = d * limits.zoom_min;
  controls.maxDistance = d * limits.zoom_max;
  controls.update();
  controls.saveState();
  resize();
}

function inlineBytes(id) {
  const text = $(id).textContent.trim();
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(text);
  const bin = atob(text);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function main() {
  const { scene: s, limits } = JSON.parse($("scene").textContent);
  view = s;
  $("title").textContent = s.name;
  document.title = `${s.name} · 3dit`;
  original.src = s.original;
  if (window.innerWidth < 720) setPanel(false); // phones and small windows: the scene first

  new ResizeObserver(resize).observe(stage);
  show3d.addEventListener("click", () => setView(false));
  showOriginal.addEventListener("click", () => setView(true));
  $("collapse").addEventListener("click", () => setPanel(false));
  $("reopen").addEventListener("click", () => setPanel(true));
  window.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const key = e.key.toLowerCase();
    if (key === "r") controls.reset();
    else if (key === "o") setView(!showingOriginal);
    else if (key === "p") setPanel(app.classList.contains("collapsed"));
  });

  const mesh = new SplatMesh({ fileBytes: inlineBytes("splats"), fileType: "spz" });
  mesh.quaternion.setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);
  await mesh.initialized;
  scene.add(mesh);
  frame(limits);
  setView(false);
  status.hidden = true;
}

main().catch((err) => {
  status.textContent = `Could not show the scene: ${err.message ?? err}`;
  status.hidden = false;
});

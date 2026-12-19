// 3dit scene viewer: one SHARP scene, seen from near its source camera, beside the original.
// The page inlines everything (the code, the scene as SPZ, the original JPEG): it opens from a file.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh, SplatSkinning } from "@sparkjsdev/spark";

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
controls.enablePan = true; // right-drag, Shift-drag, or two fingers; kept near the subject
controls.zoomToCursor = true; // scroll toward what is under the pointer, such as a face
controls.enableDamping = true;

const deg = (d) => (d * Math.PI) / 180;
let view = null; // the scene's camera: fov_deg, aspect, d_focus
let showingOriginal = false;
let figure = null; // a rigged character sheet's bones, once the skin is attached
const timer = new THREE.Timer();

function render(time) {
  controls.update();
  timer.update(time);
  if (figure) animate(figure, timer.getDelta());
  renderer.render(scene, camera);
  if (figure?.overlay) {
    renderer.autoClear = false; // the skeleton draws over the splats
    renderer.render(figure.overlay, camera);
    renderer.autoClear = true;
  }
}

// --- Rigged character sheets: the figure breathes and turns toward the camera ---
// Joints and splats share the scene's frame (SHARP's: x right, y down, z forward). Motion
// is written in the figure's own frame (+Y up, +Z its front, +X its left) and turned
// into the scene's by a half turn about x.

const MOTION = {
  maxStep: 0.1, // s: the clock's largest step, so returning from the original never jumps
  breathPeriod: 4, // s
  breathDeg: { spine: 1.2, chest: 1.6 },
  swayPeriod: 7, // s: a slow weight shift
  swayDeg: 1.2,
  lookYawDeg: 30, // the turn toward the camera, at most
  lookPitchDeg: 15,
  lookAwayDeg: 100, // past this, the camera is behind: face forward again
  lookYawSplit: { chest: 0.2, neck: 0.3, head: 0.5 }, // spread down the spine: hair stays whole
  lookPitchSplit: { neck: 0.4, head: 0.6 },
  spring: 6, // 1/s, critically damped
  fade: 0.6, // s: the crossfade into and out of a pose or clip
};
const AXIS = {
  x: new THREE.Vector3(1, 0, 0),
  y: new THREE.Vector3(0, 1, 0),
  z: new THREE.Vector3(0, 0, 1),
};
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const motion = {
  mode: "idle", // "still", "idle", or a pose or clip's index in `library`
  look: true,
  time: 0,
  yaw: { x: 0, v: 0 },
  pitch: { x: 0, v: 0 },
  playing: null, // the pose or clip: { frames, fps, loop }
  playTime: 0,
  fade: 1, // 0 -> 1 from `from` to the playing motion (or to rest)
  from: [], // each joint's turn when the last change began, in the figure's frame
  base: [], // each joint's turn from the pose or clip this frame, in the figure's frame
};
let library = []; // poses, then clips: { name, kind, fps, loop, frames: [[quaternion per joint]] }

// A rotation in the figure's frame, as the scene's frame sees it.
function bodyTurn(axis, d) {
  const q = new THREE.Quaternion().setFromAxisAngle(AXIS[axis], deg(d));
  return q.set(q.x, -q.y, -q.z, q.w);
}

async function inflate(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// Spark's skinning turns splats about the scene's origin, not about a joint. So every rest
// pose is the identity, and each frame sends each bone's change from rest: x -> q x + t.
async function rigFigure(mesh, rig) {
  const bytes = await inflate(inlineBytes("skin"));
  const skin = new Uint16Array(bytes.buffer, 0, bytes.length / 2);
  if (skin.length !== mesh.numSplats * 4) {
    throw new Error(`the skin has ${skin.length / 4} splats; the scene has ${mesh.numSplats}`);
  }
  const n = rig.joints.length;
  const skinning = new SplatSkinning({ mesh, numBones: n, mode: "dual_quaternion" });
  skinning.skinData.set(skin);
  skinning.skinTexture.needsUpdate = true;
  const one = new THREE.Quaternion();
  const zero = new THREE.Vector3();
  for (let b = 0; b < n; b++) skinning.setRestQuatPos(b, one, zero);
  skinning.updateBones();
  mesh.skinning = skinning;
  mesh.updateGenerator();
  const fig = {
    mesh,
    skinning,
    n,
    names: rig.joints.map((j) => j.name),
    index: Object.fromEntries(rig.joints.map((j, i) => [j.name, i])),
    parent: rig.joints.map((j) => j.parent),
    child: rig.joints.map((_j, i) => rig.joints.findIndex((k) => k.parent === i)),
    rest: rig.joints.map((j) => new THREE.Vector3(...j.rest)),
    restBody: rig.joints.map((j) => new THREE.Vector3(j.rest[0], -j.rest[1], -j.rest[2])),
    local: rig.joints.map(() => new THREE.Quaternion()), // each joint's turn, about itself
    q: rig.joints.map(() => new THREE.Quaternion()),
    t: rig.joints.map(() => new THREE.Vector3()),
    overlay: null,
    lines: null,
  };
  if (location.hash === "#skeleton") skeletonLines(fig);
  return fig;
}

// Parents come before children, so one pass composes every bone's change from rest.
const scratch = new THREE.Vector3();
function pose(fig) {
  const { parent, rest, local, q, t, skinning } = fig;
  for (let j = 0; j < fig.n; j++) {
    const p = parent[j];
    q[j].copy(p < 0 ? q[j].identity() : q[p]).multiply(local[j]);
    scratch.copy(rest[j]).applyQuaternion(local[j]);
    t[j].copy(rest[j]).sub(scratch);
    if (p >= 0) t[j].applyQuaternion(q[p]).add(t[p]);
    skinning.setBoneQuatPos(j, q[j], t[j]);
  }
  skinning.updateBones();
}

function turn(fig, name, axis, d) {
  fig.local[fig.index[name]].multiply(bodyTurn(axis, d));
}

function spring(s, target, dt) {
  const w = MOTION.spring;
  s.v += (w * w * (target - s.x) - 2 * w * s.v) * dt;
  s.x += s.v * dt;
}

function idle(fig, time) {
  const breath = Math.sin((2 * Math.PI * time) / MOTION.breathPeriod);
  turn(fig, "spine", "x", -breath * MOTION.breathDeg.spine);
  turn(fig, "chest", "x", -breath * MOTION.breathDeg.chest);
  const sway = Math.sin((2 * Math.PI * time) / MOTION.swayPeriod) * MOTION.swayDeg;
  turn(fig, "pelvis", "z", sway);
  turn(fig, "spine", "z", -sway); // the torso stays upright
  turn(fig, "l_hip", "z", -sway); // and the legs stay planted
  turn(fig, "r_hip", "z", -sway);
}

const toCamera = new THREE.Vector3();
function look(fig, dt) {
  let yaw = 0;
  let pitch = 0;
  if (motion.look) {
    fig.mesh.worldToLocal(toCamera.copy(camera.position)).sub(fig.rest[fig.index.head]);
    const [x, y, z] = [toCamera.x, -toCamera.y, -toCamera.z]; // in the figure's frame
    const toward = (Math.atan2(x, z) * 180) / Math.PI;
    if (Math.abs(toward) <= MOTION.lookAwayDeg) {
      yaw = THREE.MathUtils.clamp(toward, -MOTION.lookYawDeg, MOTION.lookYawDeg);
      const up = (Math.atan2(y, Math.hypot(x, z)) * 180) / Math.PI;
      pitch = THREE.MathUtils.clamp(up, -MOTION.lookPitchDeg, MOTION.lookPitchDeg);
    }
  }
  spring(motion.yaw, yaw, dt);
  spring(motion.pitch, pitch, dt);
  const headOnly = motion.playing !== null; // a pose or clip keeps its body; the head still looks
  for (const [name, share] of Object.entries(MOTION.lookYawSplit)) {
    if (!headOnly || name === "head") turn(fig, name, "y", motion.yaw.x * share);
  }
  for (const [name, share] of Object.entries(MOTION.lookPitchSplit)) {
    if (!headOnly || name === "head") turn(fig, name, "x", -motion.pitch.x * share); // +x: face down
  }
}

// Poses and clips store limb directions in the body's frame (pelvis-relative: +Y up, +Z
// forward, +X the character's left) and torso turns from an upright rest. Each limb turns
// from its own rest direction to the stored one by the shortest arc, so one motion fits
// any figure, whatever angle its arms rest at. Returns each joint's turn, figure frame.
function retarget(fig, frame) {
  const { n, parent, index } = fig;
  const world = [];
  const out = [];
  const from = new THREE.Vector3();
  const to = new THREE.Vector3();
  const arc = new THREE.Quaternion();
  for (let j = 0; j < n; j++) {
    const up = parent[j] < 0 ? new THREE.Quaternion() : world[parent[j]];
    const local = new THREE.Quaternion();
    const name = fig.names[j];
    const limb = frame.limbs?.[name];
    if (frame.torso?.[name]) {
      local.fromArray(frame.torso[name]).normalize();
    } else if (limb && fig.child[j] >= 0) {
      from.copy(fig.restBody[fig.child[j]]).sub(fig.restBody[j]).normalize().applyQuaternion(up);
      to.fromArray(limb).normalize().applyQuaternion(world[index.pelvis]);
      arc.setFromUnitVectors(from, to);
      local.copy(up).invert().multiply(arc).multiply(up); // the arc, in the parent's frame
    }
    world[j] = up.clone().multiply(local);
    out[j] = local;
  }
  return out;
}

function loadLibrary(fig, data, hide) {
  const entries = [
    ...(data.poses ?? []).map((m) => ({ ...m, kind: "pose" })),
    ...(data.clips ?? []).map((m) => ({ ...m, kind: "clip" })),
  ].filter((m) => !hide.includes(m.id));
  return entries.map((m) => ({
    id: m.id,
    name: m.name,
    kind: m.kind,
    fps: m.fps ?? 1,
    loop: m.loop ?? false,
    frames: m.frames.map((f) => retarget(fig, f)),
  }));
}

// Start a pose or clip (an index in `library`), or go back to rest ("idle" or "still").
function play(mode) {
  if (!figure) return;
  motion.from = motion.base.map((q) => q.clone());
  motion.fade = 0;
  motion.mode = mode;
  motion.playing = typeof mode === "number" ? library[mode] : null;
  motion.playTime = 0;
  showMotion();
}

const blend = new THREE.Quaternion();
function sample(fig, step) {
  const m = motion.playing;
  motion.fade = Math.min(1, motion.fade + step / MOTION.fade);
  const ease = motion.fade * motion.fade * (3 - 2 * motion.fade);
  let a = null;
  let b = null;
  let t = 0;
  if (m) {
    motion.playTime += step;
    const at = motion.playTime * m.fps;
    const last = m.frames.length - 1;
    const i = m.loop ? Math.floor(at) % m.frames.length : Math.min(Math.floor(at), last);
    a = m.frames[i];
    b = m.frames[m.loop ? (i + 1) % m.frames.length : Math.min(i + 1, last)];
    t = at - Math.floor(at);
    if (m.kind === "pose") t = t * t * (3 - 2 * t); // a held pose swings smoothly between keys
  }
  for (let j = 0; j < fig.n; j++) {
    if (a) blend.slerpQuaternions(a[j], b[j], t);
    else blend.identity();
    const base = (motion.base[j] ??= new THREE.Quaternion());
    const from = motion.from[j] ?? new THREE.Quaternion();
    base.slerpQuaternions(from, blend, ease);
    fig.local[j].set(base.x, -base.y, -base.z, base.w); // into the scene's frame
  }
}

function animate(fig, dt) {
  const step = Math.min(dt, MOTION.maxStep);
  motion.time += step;
  sample(fig, step);
  if (motion.mode !== "still" && !reduceMotion.matches) idle(fig, motion.time);
  look(fig, step);
  pose(fig);
  if (fig.lines) drawSkeleton(fig);
}

// #skeleton in the URL: the bones over the figure, for checking a rig.
function skeletonLines(fig) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(fig.n * 6), 3));
  const material = new THREE.LineBasicMaterial({ color: 0x4f7cff, depthTest: false });
  fig.lines = new THREE.LineSegments(geometry, material);
  fig.lines.frustumCulled = false;
  fig.lines.quaternion.copy(fig.mesh.quaternion); // the splats' frame
  fig.overlay = new THREE.Scene();
  fig.overlay.add(fig.lines);
}

const posed = [new THREE.Vector3(), new THREE.Vector3()];
function drawSkeleton(fig) {
  const at = fig.lines.geometry.attributes.position;
  const place = (out, j) => {
    const p = fig.parent[j];
    const k = p < 0 ? j : p; // a joint moves with its parent's bone; the root with its own
    return out.copy(fig.rest[j]).applyQuaternion(fig.q[k]).add(fig.t[k]);
  };
  for (let j = 0; j < fig.n; j++) {
    const p = fig.parent[j];
    place(posed[0], j);
    place(posed[1], p < 0 ? j : p);
    at.setXYZ(2 * j, posed[0].x, posed[0].y, posed[0].z);
    at.setXYZ(2 * j + 1, posed[1].x, posed[1].y, posed[1].z);
  }
  at.needsUpdate = true;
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

// The Motion section: Still/Idle, a button per pose and clip, and Look at me.
function buildMotionPanel() {
  for (const [i, m] of library.entries()) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.textContent = m.name;
    button.dataset.mode = String(i);
    button.addEventListener("click", () => play(i));
    $(m.kind === "pose" ? "poses" : "clips").append(button);
  }
  for (const kind of ["poses", "clips"]) {
    const empty = !$(kind).children.length;
    $(kind).hidden = empty;
    $(`${kind}-label`).hidden = empty;
  }
  $("still").addEventListener("click", () => play("still"));
  $("idle").addEventListener("click", () => play("idle"));
  $("look").addEventListener("click", () => {
    motion.look = !motion.look;
    $("look").setAttribute("aria-checked", String(motion.look));
  });
  $("motion").hidden = false;
  app.classList.add("rigged");
  showMotion();
}

function showMotion() {
  $("still").setAttribute("aria-pressed", String(motion.mode === "still"));
  $("idle").setAttribute("aria-pressed", String(motion.mode === "idle"));
  for (const b of document.querySelectorAll(".chip")) {
    b.setAttribute("aria-pressed", String(b.dataset.mode === String(motion.mode)));
  }
}

// `m`: Idle, then each pose and clip in panel order, then Idle again.
function nextMotion() {
  const order = ["idle", ...library.keys()];
  play(order[(order.indexOf(motion.mode) + 1) % order.length]);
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
  // Panning and zooming toward the pointer move the center; it stays within reach of the
  // subject, so the view never drifts off into empty space (or behind a photo's front).
  const home = controls.target.clone();
  const reach = d * (limits.pan ?? 0);
  controls.addEventListener("change", () => {
    const off = controls.target.clone().sub(home);
    if (off.length() > reach) {
      const back = off.clone().setLength(reach).sub(off);
      controls.target.add(back);
      camera.position.add(back);
    }
  });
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
  const { scene: s, limits, rig } = JSON.parse($("scene").textContent);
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
    if (key === "r") {
      controls.reset();
      if (figure && motion.mode !== "idle") play("idle");
    } else if (key === "m" && figure) nextMotion();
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
  // The still figure shows first; Spark takes the skin only once it is drawing.
  if (rig?.format === 1 && $("skin")) {
    rigFigure(mesh, rig)
      .then((fig) => {
        figure = fig;
        const data = $("motions") ? JSON.parse($("motions").textContent) : {};
        library = loadLibrary(fig, data, rig.hide ?? []);
        buildMotionPanel();
      })
      .catch((err) => console.warn("3dit: showing the still figure;", err));
  }
}

main().catch((err) => {
  status.textContent = `Could not show the scene: ${err.message ?? err}`;
  status.hidden = false;
});

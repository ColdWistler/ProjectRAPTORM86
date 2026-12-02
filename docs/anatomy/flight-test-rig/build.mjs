import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import * as k from "/home/soggygenus/.agents/skills/anatomy/kit/iso-kit.mjs";
import { kitScript } from "/home/soggygenus/.agents/skills/anatomy/scripts/inline-kit.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const theme = process.argv.includes("--light") ? "light" : "dark";

const WIDTH = 700;
const HEIGHT = 420;

const BASE = { x: -160, y: -70, w: 320, d: 140, r: 10 };
const BASE_H = 14;
const FOOT_H = 6;

const POST = { x: -90, y: 0, w: 18, d: 18, r: 3 };
const POST_H = 140;
const POST_TOP = BASE_H + POST_H;

const ARM = { x: -81, y: -6, w: 110, d: 12, r: 3 };
const ARM_Z = POST_TOP - 18;
const ARM_TOP = ARM_Z + 8;

const DIAL = [22, 0];
const DIAL_R = 16;
const DIAL_Z = ARM_Z + 8;
const DIAL_H = 8;
const DIAL_TOP = DIAL_Z + DIAL_H;

const GAUGE = { x: 60, y: -28, w: 48, d: 32, r: 3 };
const GAUGE_Z = ARM_Z + 8;
const GAUGE_H = 28;

const PANEL = { x: -50, y: 40, w: 100, d: 28, r: 3 };
const PANEL_Z = BASE_H + 2;
const PANEL_H = 18;

const P = k.fitProjection(
  [
    ...k.boxCorners(BASE, -BASE_H - FOOT_H, 0),
    [POST.x + POST.w / 2, POST.y + POST.d / 2, POST_TOP + 8],
    [ARM.x + ARM.w, 0, ARM_TOP],
    [GAUGE.x + GAUGE.w, GAUGE.y, GAUGE_Z + GAUGE_H],
    [PANEL.x + PANEL.w, PANEL.y + PANEL.d, PANEL_Z + PANEL_H],
  ],
  WIDTH,
  HEIGHT,
  { pad: 35, azimuth: 42 },
);

const at = (point) => k.iso(point, P);
const S = (paths, style) => k.solidSvg(paths, style);
const L = (d, style) => k.lineSvg(d, style);
const D = (points, style) => k.dotsSvg(points, style);
const byDepth = (points) => [...points].sort((a, b) => k.depthOf([a[0], a[1], 0], P) - k.depthOf([b[0], b[1], 0], P));

function base() {
  const out = [`<path class="iso-halo" d="${k.haloOf(BASE, -BASE_H - FOOT_H, BASE_H, P)}"/>`];
  for (const [x, y] of byDepth(k.corners(BASE, 26))) {
    out.push(S(k.cylinder(x, y, 8, -BASE_H - FOOT_H, 2, P, 24), { tone: "lo" }));
    out.push(S(k.cylinder(x, y, 6, -BASE_H - FOOT_H + 2, FOOT_H - 2, P, 24), { tone: "mid" }));
  }
  out.push(S(k.slabOf(BASE, -BASE_H, BASE_H, P, 10, 2), { tone: "mid" }));
  out.push(L(k.planOutline(k.insetPlan(BASE, 8), 0, P), { tone: "lo" }));
  const screws = k.corners(BASE, 14);
  out.push(L(screws.map(([x, y]) => k.ring(x, y, 2.5, 0, P, 16)).join(""), { tone: "lo" }));
  out.push(D(screws.map(([x, y]) => at([x, y, 0])), { size: 0.5 }));
  return out.join("");
}

function post() {
  const out = [];
  const [px, py] = [POST.x + POST.w / 2, POST.y + POST.d / 2];
  out.push(S(k.cylinder(px, py, 9, BASE_H, POST_H - 2, P, 20), { tone: "mid" }));
  out.push(S(k.cylinder(px, py, 10, POST_TOP - 2, 4, P, 20), { tone: "mid" }));
  out.push(L(k.sideArc(px, py, 9, BASE_H + 20, P, 12), { tone: "lo" }));
  out.push(L(k.sideArc(px, py, 9, BASE_H + 60, P, 12), { tone: "lo" }));
  out.push(L(k.sideArc(px, py, 9, BASE_H + 100, P, 12), { tone: "lo" }));
  return out.join("");
}

function arm() {
  const out = [];
  out.push(S(k.slabOf(ARM, ARM_Z, ARM_TOP - ARM_Z, P, 5, 0.8), { tone: "mid" }));
  out.push(L(k.planOutline(k.insetPlan(ARM, 1.5), ARM_TOP, P, 3), { tone: "faint" }));
  const bolts = [-70, -30, 10, 25];
  for (const x of bolts) {
    out.push(S(k.cylinder(x, -6, 3.5, ARM_Z, 6, P, 16), { tone: "mid" }));
    out.push(L(k.knurl(x, -6, 3.5, ARM_Z, ARM_Z + 6, 12, P), { tone: "lo" }));
  }
  return out.join("");
}

function dial() {
  const [x, y] = DIAL;
  const out = [];
  out.push(S(k.cylinder(x, y, DIAL_R + 2, DIAL_Z, 2, P, 40), { tone: "mid" }));
  out.push(S(k.cylinder(x, y, DIAL_R, DIAL_Z, DIAL_H, P, 64), { tone: "hi", crease: "lo" }));
  out.push(L(k.knurl(x, y, DIAL_R, DIAL_TOP - 2.5, DIAL_TOP, 72, P, 0.35), { tone: "lo" }));
  out.push(L(k.sideArc(x, y, DIAL_R, DIAL_TOP - 2.5, P, 32), { tone: "faint" }));
  out.push(L(k.ring(x, y, DIAL_R - 2, DIAL_TOP, P, 64), { tone: "lo" }));
  const ticks = k.radialTicks(x, y, DIAL_R - 3.5, 60, 6, DIAL_TOP, [1.2, 2.5], P);
  out.push(L(ticks.minor, { tone: "lo" }), L(ticks.major, { tone: "mid" }));
  out.push(k.faceTextSvg(k.topMatrix([x, y + 8], DIAL_TOP, P, "x"), "v0.2.0", { size: 2, tone: "lo", anchor: "middle" }));
  const needleAngle = 0.35;
  out.push(L(k.lineOnTop(
    [x - Math.sin(needleAngle) * 3, y + Math.cos(needleAngle) * 3],
    [x + Math.sin(needleAngle) * (DIAL_R - 5), y - Math.cos(needleAngle) * (DIAL_R - 5)],
    DIAL_TOP + 0.3, P
  ), { tone: "lit", width: 1.2 }));
  return out.join("");
}

function gauge() {
  const out = [];
  out.push(S(k.slabOf(GAUGE, GAUGE_Z, GAUGE_H, P, 6, 1), { tone: "mid" }));
  out.push(L(k.planOutline(k.insetPlan(GAUGE, 2), GAUGE_Z + GAUGE_H, P, 3), { tone: "faint" }));
  const [gx, gy] = [GAUGE.x + GAUGE.w / 2, GAUGE.y + GAUGE.d / 2];
  out.push(S(k.cylinder(gx, gy, 10, GAUGE_Z + 4, GAUGE_H - 8, P, 40), { tone: "hi", crease: "lo" }));
  out.push(L(k.ring(gx, gy, 8, GAUGE_Z + GAUGE_H - 2, P, 48), { tone: "lo" }));
  const gticks = k.radialTicks(gx, gy, 7.5, 40, 5, GAUGE_Z + GAUGE_H - 2, [1, 2], P);
  out.push(L(gticks.minor, { tone: "lo" }), L(gticks.major, { tone: "mid" }));
  const needleAngle = -0.2;
  out.push(L(k.lineOnTop(
    [gx - Math.sin(needleAngle) * 2.5, gy + Math.cos(needleAngle) * 2.5],
    [gx + Math.sin(needleAngle) * 6.5, gy - Math.cos(needleAngle) * 6.5],
    GAUGE_Z + GAUGE_H - 1, P
  ), { tone: "lit", width: 1 }));
  out.push(k.faceTextSvg(k.topMatrix([gx, gy + 10], GAUGE_Z + GAUGE_H, P, "x"), "CL", { size: 1.8, tone: "lo", anchor: "middle" }));
  return out.join("");
}

function panel() {
  const out = [];
  out.push(S(k.slabOf(PANEL, PANEL_Z, PANEL_H, P, 5, 0.6), { tone: "mid" }));
  out.push(L(k.planOutline(k.insetPlan(PANEL, 2), PANEL_Z + PANEL_H, P, 3), { tone: "faint" }));
  const [px, py] = [PANEL.x + 10, PANEL.y + PANEL.d / 2];
  out.push(k.faceTextSvg(k.topMatrix([px, py], PANEL_Z + PANEL_H, P, "x"), "flight_core", { size: 2.2, tone: "hi", anchor: "middle" }));
  return out.join("");
}

const NEEDLE_R = DIAL_R - 5;
const live = `
const P = ${JSON.stringify(P)};
const DIAL = ${JSON.stringify(DIAL)};
const DIAL_R = ${DIAL_R}, DIAL_TOP = ${DIAL_TOP}, NEEDLE_R = ${NEEDLE_R};
const stage = document.querySelector(".iso-stage");
const svg = stage.querySelector("svg");
const still = matchMedia("(prefers-reduced-motion: reduce)");
let frame = 0, last = 0, visible = false;
function tick(now) {
  const dt = last ? Math.min((now - last) / 1000, 1 / 30) : 1 / 60;
  last = now;
  if (!still.matches) {
    const t = now / 1000;
    const angle = 0.35 + Math.sin(t * 0.6) * 0.15;
    const needle = svg.querySelector('[data-tone="lit"]');
    if (needle) {
      const x = DIAL[0], y = DIAL[1];
      const d = "M " + (x - Math.sin(angle) * 3) + " " + (y + Math.cos(angle) * 3) + " L " + (x + Math.sin(angle) * NEEDLE_R) + " " + (y - Math.cos(angle) * NEEDLE_R);
      needle.setAttribute("d", d);
    }
  }
  frame = visible ? requestAnimationFrame(tick) : 0;
}
const run = () => { if (!frame && visible) { last = 0; frame = requestAnimationFrame(tick); } };
new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; if (visible) run(); }, { rootMargin: "100px 0px" }).observe(stage);
`;

const svg = k.figureSvg({
  width: WIDTH,
  height: HEIGHT,
  label: "ProjectRAPTORM86 architecture as a flight test rig. A solid base carries a vertical post with a horizontal arm. On the arm, a version dial reads v0.2.0 and a lift-coefficient gauge reads CL. A panel on the base shows the flight_core engine. The rig represents four layers: the base (Godot visualization), the post (GDExtension bridge), the arm (flight_gd nodes), and the instruments (flight_core physics + RL stack).",
  body: [
    base(),
    post(),
    arm(),
    dial(),
    gauge(),
    panel(),
  ],
});

const body = k.plateHtml({
  fig: "Fig 1",
  title: "ProjectRAPTORM86 — Flight Test Rig",
  hint: "Subtle needle motion; hover to inspect",
  readout: "v0.2.0 · CL gauge · flight_core",
  keys: [
    { mark: "lit", label: "Needles: live readouts (CL, version)" },
    { mark: "raised", label: "Arm: flight_gd nodes (FlightSimNode, WindTunnelNode, WeatherSystem)" },
  ],
  caption: "A minimalist flight test rig representing the ProjectRAPTORM86 architecture. The base plate is the Godot visualization layer. The vertical post is the GDExtension bridge (flight_gd). The horizontal arm carries the flight_gd nodes (FlightSimNode, WindTunnelNode, WeatherSystem). The dial reads the version (v0.2.0); the gauge reads the lift coefficient from flight_core. The panel on the base names the physics engine.",
  body: `<div class="iso-stage" tabindex="0" role="img" aria-label="ProjectRAPTORM86 flight test rig: base plate, vertical post, horizontal arm with version dial and CL gauge, base panel labeled flight_core">${svg}</div>`,
});

writeFileSync(join(HERE, theme === "light" ? "flight-test-rig-light.html" : "flight-test-rig.html"), k.pageHtml({ title: "ProjectRAPTORM86 Flight Test Rig", theme, body, script: kitScript() + live }));
console.log("wrote", theme === "light" ? "flight-test-rig-light.html" : "flight-test-rig.html");
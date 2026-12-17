/**
 * Membangun 4 Figur Isometrik Interaktif Terpisah menggunakan kit resmi skill `anatomy`
 * (`kit/iso-kit.mjs` & `scripts/inline-kit.mjs`) untuk Eksperimen Terbaik `EXP_part96` (CatBoost FS2, log_Q):
 *   1. tahap1_data.html          — Meja Hidrometri DAS Citarum-Nanjung & Jam Terbit A/B
 *   2. tahap2_preprocessing.html — Meja Penyortir 45 Fitur FS2 & Gerbang Kausal Hari t
 *   3. tahap3_modeling.html      — Rak Pohon Oblivious CatBoost (Depth 4) & Tangga 4-Fold Bersarang
 *   4. tahap4_prediksi.html      — Meja Tiga Dial Multi-Horizon (h+1, h+2, h+3) & Ambang 0,90
 */

import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import * as k from "file:///C:/Users/LEGION/.gemini/config/skills/anatomy/kit/iso-kit.mjs";
import { kitScript } from "file:///C:/Users/LEGION/.gemini/config/skills/anatomy/scripts/inline-kit.mjs";

const OUT_DIR = "D:\\7. Machine Learning Hidrologi\\proyek_v2\\results\\naskah\\anatomi_isometrik";
mkdirSync(OUT_DIR, { recursive: true });

const theme = process.argv.includes("--light") ? "light" : "dark";
const suffix = theme === "light" ? "-light.html" : ".html";
const W = 640;
const H = 400;

const S = (paths, style) => k.solidSvg(paths, style);
const L = (d, style) => k.lineSvg(d, style);
const D = (pts, style) => k.dotsSvg(pts, style);
const byDepth = (pts, P) => [...pts].sort((a, b) => k.depthOf([a[0], a[1], 0], P) - k.depthOf([b[0], b[1], 0], P));

function basePlate(PLATE, PLATE_H, FOOT_H, P) {
  const at = (pt) => k.iso(pt, P);
  const out = [`<path class="iso-halo" d="${k.haloOf(PLATE, -PLATE_H - FOOT_H, PLATE_H, P)}"/>`];
  for (const [x, y] of byDepth(k.corners(PLATE, 22), P)) {
    out.push(S(k.cylinder(x, y, 7, -PLATE_H - FOOT_H, 1.8, P, 24), { tone: "lo" }));
    out.push(S(k.cylinder(x, y, 5.2, -PLATE_H - FOOT_H + 1.8, FOOT_H - 1.8, P, 24), { tone: "mid" }));
  }
  out.push(S(k.slabOf(PLATE, -PLATE_H, PLATE_H, P, 8, 1.6), { tone: "mid" }));
  out.push(L(k.planOutline(k.insetPlan(PLATE, 5), 0, P), { tone: "lo" }));
  const screws = k.corners(PLATE, 10);
  out.push(L(screws.map(([x, y]) => k.ring(x, y, 2.2, 0, P, 16)).join(""), { tone: "lo" }));
  out.push(D(screws.map(([x, y]) => at([x, y, 0])), { size: 0.5 }));
  const strip = { x: PLATE.x + 18, y: PLATE.y + PLATE.d - 14, w: PLATE.w - 36, d: 6.5, r: 1 };
  out.push(S(k.slabOf(strip, 0, 0.6, P, 3), { tone: "lo", crease: "none" }));
  const ticks = k.topTicks(strip.x + 4, strip.x + strip.w - 4, 4, 5, strip.y + 0.8, 0.6, [1.8, 3.4], P);
  out.push(L(ticks.minor, { tone: "lo" }), L(ticks.major, { tone: "mid" }));
  out.push(D([at([strip.x + 2, strip.y + 3.2, 0.6]), at([strip.x + strip.w - 2, strip.y + 3.2, 0.6])], { size: 0.45 }));
  return out.join("");
}

function twinRails(x0, x1, y1, y2, P) {
  const at = (pt) => k.iso(pt, P);
  const out = [];
  for (const y of [y1, y2]) {
    out.push(S(k.slabOf({ x: x0, y, w: x1 - x0, d: 4.5, r: 1 }, 0, 2.8, P, 3, 0.4), { tone: "mid" }));
    out.push(D([x0 + 6, x1 - 6].map((x) => at([x, y + 2.2, 2.8])), { size: 0.4 }));
  }
  for (const x of [x0 - 4.5, x1]) {
    out.push(S(k.slabOf({ x, y: y1 - 2.5, w: 4.5, d: y2 - y1 + 9.5, r: 1.2 }, 0, 6, P, 3, 0.5), { tone: "mid" }));
    out.push(D([at([x + 2.2, y1 + 1, 6]), at([x + 2.2, y2 + 3.5, 6])], { size: 0.45 }));
  }
  return out.join("");
}

// ============================================================================
// FIGUR 1: TAHAP DATA — Meja Hidrometri DAS Citarum-Nanjung & Jam Terbit A/B
// ============================================================================
function buildTahap1() {
  const PLATE = { x: -135, y: -68, w: 270, d: 136, r: 8 };
  const P = k.fitProjection(
    [...k.boxCorners(PLATE, -17, 0), [-120, -55, 86], [120, 55, 86]],
    W, H, { pad: 28, azimuth: 42 }
  );
  const at = (pt) => k.iso(pt, P);

  // Blok relief DAS bertingkat (hulu -> tengah -> hilir -> outlet Pos Nanjung)
  const dasLayers = () => {
    const out = [];
    const base = { x: -110, y: -48, w: 120, d: 84, r: 4 };
    out.push(S(k.slabOf(base, 0, 10, P, 5, 0.8), { tone: "mid" }));
    out.push(L(k.planOutline(k.insetPlan(base, 4), 10, P), { tone: "faint" }));
    // Hulu (elevasi tertinggi)
    out.push(S(k.slabOf({ x: -102, y: -40, w: 38, d: 68, r: 3 }, 10, 14, P, 4, 0.7), { tone: "hi" }));
    // Tengah
    out.push(S(k.slabOf({ x: -60, y: -36, w: 34, d: 60, r: 3 }, 10, 9, P, 4, 0.6), { tone: "mid" }));
    // Hilir + tiang Pos Duga Air Nanjung
    out.push(S(k.slabOf({ x: -22, y: -30, w: 26, d: 48, r: 3 }, 10, 5, P, 4, 0.5), { tone: "lo" }));
    // Tiang Pos Nanjung (07.00 / 12.00 / 18.00 WIB)
    const pos = [-6, -6];
    out.push(S(k.cylinder(pos[0], pos[1], 4.5, 15, 3, P, 24), { tone: "mid" }));
    out.push(S(k.cylinder(pos[0], pos[1], 2.2, 18, 42, P, 20), { tone: "hi", lit: true }));
    out.push(L([26, 38, 50].map((z) => k.sideArc(pos[0], pos[1], 2.2, z, P, 14)).join(""), { tone: "lo" }));
    out.push(S(k.cylinder(pos[0], pos[1], 3.2, 60, 2.5, P, 20), { tone: "hi", lit: true }));

    // 4 pilar penyangga baki grid IMERG 8x9 (melayang di atas DAS)
    for (const [px, py] of byDepth([[-106, -44], [6, -44], [-106, 32], [6, 32]], P)) {
      out.push(S(k.cylinder(px, py, 2.0, 10, 44, P, 16), { tone: "lo", crease: "none" }));
      out.push(S(k.cylinder(px, py, 3.0, 52, 2.2, P, 16), { tone: "mid" }));
    }
    // Baki Grid IMERG V07B (8x9 = 72 sel, 29 sel aktif)
    const tray = { x: -110, y: -48, w: 120, d: 84, r: 3 };
    out.push(S(k.slabOf(tray, 54, 4, P, 4, 0.5), { tone: "mid" }));
    for (let ix = 0; ix <= 8; ix++) {
      const gx = tray.x + 4 + ix * 14;
      out.push(L(k.lineOnTop([gx, tray.y + 4], [gx, tray.y + tray.d - 4], 58, P), { tone: "faint" }));
    }
    for (let iy = 0; iy <= 6; iy++) {
      const gy = tray.y + 4 + iy * 12.6;
      out.push(L(k.lineOnTop([tray.x + 4, gy], [tray.x + tray.w - 4, gy], 58, P), { tone: "faint" }));
    }
    // Sel aktif IMERG (blok timbul kecil di atas baki)
    for (const [cx, cy] of [[-90, -24], [-76, -24], [-62, -24], [-76, -11], [-62, -11], [-48, -11], [-62, 2], [-48, 2], [-34, 2]]) {
      out.push(S(k.slabOf({ x: cx, y: cy, w: 11, d: 9.5, r: 0.8 }, 58, 2.4, P, 2, 0.3), { tone: "hi" }));
    }
    return out.join("");
  };

  // Rel pemilih skenario waktu terbit A vs B (kanan meja)
  const carriageSvg = () => {
    const c = { x: -16, y: -20, w: 32, d: 40, r: 2.5 };
    const out = [
      S(k.slabOf(c, 3, 6, P, 4, 0.6), { tone: "hi", lit: true }),
      S(k.cylinder(0, 0, 6.5, 9, 5, P, 28), { tone: "hi", lit: true }),
      L(k.knurl(0, 0, 6.5, 9, 14, 28, P), { tone: "lo" }),
      D([at([0, 0, 14])], { size: 0.55, tone: "hi" }),
    ];
    return out.join("");
  };

  const stops = [44, 96];
  const svg = k.figureSvg({
    width: W, height: H,
    label: "Meja hidrometri isometrik DAS Citarum-Nanjung: blok relief DAS 1.746,10 km2 di bawah baki grid IMERG V07B 8x9 sel, tiang Pos Nanjung (07/12/18 WIB), dan kereta pemilih jam terbit Skenario A (18.00 WIB t) vs Skenario B (07.00 WIB t+1 NOWCAST).",
    body: [
      basePlate(PLATE, 12, 5, P),
      dasLayers(),
      twinRails(26, 118, -18, 14, P),
      // Penanda posisi A & B di ujung rel
      S(k.slabOf({ x: 38, y: -32, w: 14, d: 9, r: 1.5 }, 0, 4, P, 3, 0.4), { tone: "hi" }),
      S(k.slabOf({ x: 90, y: -32, w: 14, d: 9, r: 1.5 }, 0, 4, P, 3, 0.4), { tone: "mid" }),
      k.faceTextSvg(k.topMatrix([45, -27.5], 4, P, "x"), "A", { size: 3.4, tone: "hi", anchor: "middle" }),
      k.faceTextSvg(k.topMatrix([97, -27.5], 4, P, "x"), "B", { size: 3.4, tone: "hi", anchor: "middle" }),
      `<g data-part="carriage" transform="${k.translateAlong(P, [stops[0], 0, 0])}">${carriageSvg()}</g>`,
    ],
  });

  const live = `
const P = ${JSON.stringify(P)};
const stops = ${JSON.stringify(stops)};
const stage = document.querySelector(".iso-stage");
const car = stage.querySelector('[data-part="carriage"]');
const readout = document.querySelector("[data-readout]");
let idx = 0, x = stops[0], target = stops[0], frame = 0, last = 0, clock = 0, touring = true, visible = false, idle = 0;
const labels = [
  "Skenario A (18.00 WIB t) · Prakiraan Murni · DAS 1.746,10 km2 · 29/72 sel IMERG",
  "Skenario B (07.00 WIB t+1) · NOWCAST (1/3 target teramati) · 3.652 hari, 0 NaN"
];
function draw() {
  car.setAttribute("transform", translateAlong(P, [x, 0, 0]));
  const i = Math.abs(x - stops[0]) < Math.abs(x - stops[1]) ? 0 : 1;
  if (readout.textContent !== labels[i]) readout.textContent = labels[i];
}
function tick(now) {
  const dt = last ? Math.min((now - last)/1000, 1/30) : 1/60; last = now;
  if (touring) { clock += dt; target = stops[Math.floor(clock / 2.8) % 2]; }
  x += (target - x) * (1 - Math.exp(-dt / 0.24));
  if (Math.abs(target - x) < 0.05) x = target;
  draw();
  frame = (visible && (touring || x !== target)) ? requestAnimationFrame(tick) : 0;
}
const run = () => { if (!frame && visible) { last = 0; frame = requestAnimationFrame(tick); } };
const pick = (i) => { touring = false; idx = i; target = stops[i]; clearTimeout(idle); idle = setTimeout(() => { touring = true; clock = 0; run(); }, 4000); run(); };
new IntersectionObserver((es) => { visible = es[es.length-1].isIntersecting; if (visible) run(); }).observe(stage);
stage.addEventListener("pointermove", (e) => { const b = stage.getBoundingClientRect(); pick((e.clientX - b.left) / b.width > 0.55 ? 1 : 0); });
stage.addEventListener("keydown", (e) => { if (e.key === "ArrowRight") pick(1); if (e.key === "ArrowLeft") pick(0); });
draw();
`;

  const body = k.plateHtml({
    fig: "Tahap 1 — Data",
    title: "Meja Hidrometri DAS & Jam Terbit",
    hint: "Arahkan kursor / panah kiri-kanan untuk beralih Skenario A ↔ B",
    readout: "Skenario A (18.00 WIB t) · Prakiraan Murni · DAS 1.746,10 km2 · 29/72 sel IMERG",
    keys: [
      { mark: "lit", label: "Tiang Pos Nanjung (07/12/18 WIB) & kereta pemilih Skenario A / B" },
      { mark: "raised", label: "Relief DAS SRTM 30 m (1.746,10 km2) di bawah baki 8x9 sel IMERG (r = 0,9999)" },
    ],
    caption:
      "Anatomi sumber data untuk eksperimen terbaik EXP_part96 (CatBoost FS2). Baki grid IMERG V07B (8x9 = 72 sel, 29 sel aktif, 3.652 hari, 0 NaN) berada tepat di atas relief DAS hulu-tengah-hilir (1.746,10 km2, +1,64% dari 1.718 km2 resmi). Skenario A terbit pukul 18.00 WIB hari t (prakiraan murni); Skenario B terbit pukul 07.00 WIB hari t+1 (NOWCAST: sepertiga target sudah teramati). Hindcast (IMERG Final Run V07B), bukan operasional real-time.",
    body: `<div class="iso-stage" tabindex="0" role="slider" aria-label="Pemilih Skenario A dan B">${svg}</div>`,
  });
  writeFileSync(join(OUT_DIR, `tahap1_data${suffix}`), k.pageHtml({ title: "Tahap 1 — Anatomi Data (EXP_part96)", theme, body, script: kitScript() + live }));
}

// ============================================================================
// FIGUR 2: TAHAP PREPROCESSING — Penyortir 45 Fitur FS2 & Gerbang Hari t
// ============================================================================
function buildTahap2() {
  const PLATE = { x: -135, y: -64, w: 270, d: 128, r: 8 };
  const P = k.fitProjection(
    [...k.boxCorners(PLATE, -17, 0), [-120, -45, 76], [120, 45, 76]],
    W, H, { pad: 28, azimuth: 42 }
  );
  const at = (pt) => k.iso(pt, P);

  const assemblies = () => {
    const out = [];
    // 3 blok fitur FS2 di kiri gerbang hari t: F2 (32), h_musim (+3), j_spasial (+10)
    const blocks = [
      { x: -116, w: 74, h: 20, tone: "mid", lbl: "32" },
      { x: -38,  w: 22, h: 14, tone: "hi",  lbl: "+3" },
      { x: -12,  w: 44, h: 18, tone: "hi",  lbl: "+10" },
    ];
    for (const b of blocks) {
      const plan = { x: b.x, y: -36, w: b.w, d: 34, r: 2 };
      out.push(S(k.slabOf(plan, 0, b.h, P, 4, 0.6), { tone: b.tone }));
      out.push(L(k.planOutline(k.insetPlan(plan, 3), b.h, P), { tone: "faint" }));
      out.push(k.faceTextSvg(k.topMatrix([b.x + b.w / 2, -19], b.h, P, "x"), b.lbl, { size: 3.6, tone: "hi", anchor: "middle" }));
    }

    // GERBANG KAUSAL "GARIS HARI t" (dinding pembatas fisik + kenop kunci anti-kebocoran)
    const gate = { x: 38, y: -44, w: 8, d: 78, r: 1.5 };
    out.push(S(k.slabOf(gate, 0, 48, P, 4, 0.7), { tone: "hi", lit: true }));
    out.push(S(k.cylinder(42, -5, 5.5, 48, 5, P, 28), { tone: "hi", lit: true }));
    out.push(L(k.knurl(42, -5, 5.5, 48, 53, 28, P), { tone: "lo" }));
    out.push(D([at([42, -36, 48]), at([42, 26, 48])], { size: 0.5, tone: "hi" }));

    // 3 sumur target masa depan di kanan gerbang (TIDAK diimputasi, log_Q = ln(1+Q))
    const wells = [
      { x: 56, h: 24, lbl: "h+1" },
      { x: 80, h: 18, lbl: "h+2" },
      { x: 104, h: 13, lbl: "h+3" },
    ];
    for (const w of wells) {
      out.push(S(k.slabOf({ x: w.x, y: -34, w: 20, d: 30, r: 2 }, 0, w.h, P, 4, 0.5), { tone: "lo" }));
      out.push(k.faceTextSvg(k.topMatrix([w.x + 10, -19], w.h, P, "x"), w.lbl, { size: 3.0, tone: "hi", anchor: "middle" }));
    }
    return out.join("");
  };

  const probe = () => {
    const out = [
      S(k.slabOf({ x: -10, y: 12, w: 20, d: 28, r: 2 }, 3, 7, P, 4, 0.5), { tone: "hi", lit: true }),
      S(k.cylinder(0, 26, 4.5, 10, 4, P, 24), { tone: "hi", lit: true }),
      L(k.knurl(0, 26, 4.5, 10, 14, 24, P), { tone: "lo" }),
    ];
    return out.join("");
  };

  const stops = [-79, -27, 10];
  const svg = k.figureSvg({
    width: W, height: H,
    label: "Meja penyortir fitur kausal FS2 untuk EXP_part96 (CatBoost log_Q): 3 blok fitur (32 F2 + 3 h_musim + 10 j_spasial = 45 fitur) di kiri gerbang fisik Hari t, berhenti tepat sebelum 3 sumur target masa depan h+1, h+2, h+3.",
    body: [
      basePlate(PLATE, 12, 5, P),
      assemblies(),
      twinRails(-114, 34, 14, 34, P),
      `<g data-part="probe" transform="${k.translateAlong(P, [stops[0], 0, 0])}">${probe()}</g>`,
    ],
  });

  const live = `
const P = ${JSON.stringify(P)};
const stops = ${JSON.stringify(stops)};
const stage = document.querySelector(".iso-stage");
const pr = stage.querySelector('[data-part="probe"]');
const readout = document.querySelector("[data-readout]");
let x = stops[0], target = stops[0], frame = 0, last = 0, clock = 0, touring = true, visible = false, idle = 0;
const infos = [
  "Blok 1 · F2 Dasar (32 fitur) · ffill <= 2 hari · selisih uji kebocoran = 0",
  "Blok 2 · +h_musim (+3 -> FS1=35) · sin/cos DOY & musim hujan",
  "Blok 3 · +j_spasial (+10 -> FS2=45) · berhenti di Gerbang Hari t · target log_Q = ln(1+Q)"
];
function draw() {
  pr.setAttribute("transform", translateAlong(P, [x, 0, 0]));
  const i = stops.reduce((b, s, k) => Math.abs(s - x) < Math.abs(stops[b] - x) ? k : b, 0);
  if (readout.textContent !== infos[i]) readout.textContent = infos[i];
}
function tick(now) {
  const dt = last ? Math.min((now - last)/1000, 1/30) : 1/60; last = now;
  if (touring) { clock += dt; target = stops[Math.floor(clock / 2.4) % 3]; }
  x += (target - x) * (1 - Math.exp(-dt / 0.25));
  if (Math.abs(target - x) < 0.05) x = target;
  draw();
  frame = (visible && (touring || x !== target)) ? requestAnimationFrame(tick) : 0;
}
const run = () => { if (!frame && visible) { last = 0; frame = requestAnimationFrame(tick); } };
const pick = (i) => { touring = false; target = stops[i]; clearTimeout(idle); idle = setTimeout(() => { touring = true; clock = 0; run(); }, 3800); run(); };
new IntersectionObserver((es) => { visible = es[es.length-1].isIntersecting; if (visible) run(); }).observe(stage);
stage.addEventListener("pointermove", (e) => { const b = stage.getBoundingClientRect(); const f = (e.clientX - b.left) / b.width; pick(f < 0.36 ? 0 : f < 0.62 ? 1 : 2); });
stage.addEventListener("keydown", (e) => { const cur = stops.reduce((b,s,k)=>Math.abs(s-target)<Math.abs(stops[b]-target)?k:b,0); if (e.key==="ArrowRight") pick(Math.min(2,cur+1)); if (e.key==="ArrowLeft") pick(Math.max(0,cur-1)); });
draw();
`;

  const body = k.plateHtml({
    fig: "Tahap 2 — Preprocessing",
    title: "Penyortir 45 Fitur FS2 & Gerbang Hari t",
    hint: "Geser kursor / panah untuk memeriksa blok fitur kausal (berhenti di Gerbang Hari t)",
    readout: "Blok 1 · F2 Dasar (32 fitur) · ffill <= 2 hari · selisih uji kebocoran = 0",
    keys: [
      { mark: "lit", label: "Gerbang fisik Hari t & probe inspeksi: tidak pernah melintasi ke target masa depan" },
      { mark: "raised", label: "32 F2 + 3 h_musim + 10 j_spasial = 45 fitur FS2 (CatBoost tanpa scaler, target log_Q)" },
    ],
    caption:
      "Alur preprocessing kausal untuk EXP_part96 (CatBoost FS2, target log_Q = ln(1 + Q)). Data direindex penuh 2013–2022, target tidak pernah diimputasi, fitur hanya ffill maksimal 2 hari (celah >2 hari dibiarkan kosong), dan CatBoost tidak memerlukan StandardScaler. Uji kebocoran otomatis dengan mengacak data > t menghasilkan selisih 0.",
    body: `<div class="iso-stage" tabindex="0" role="slider" aria-label="Inspeksi blok fitur FS2">${svg}</div>`,
  });
  writeFileSync(join(OUT_DIR, `tahap2_preprocessing${suffix}`), k.pageHtml({ title: "Tahap 2 — Anatomi Preprocessing (EXP_part96)", theme, body, script: kitScript() + live }));
}

// ============================================================================
// FIGUR 3: TAHAP MODELING — Pohon Oblivious CatBoost & Tangga 4-Fold Bersarang
// ============================================================================
function buildTahap3() {
  const PLATE = { x: -136, y: -66, w: 272, d: 132, r: 8 };
  const P = k.fitProjection(
    [...k.boxCorners(PLATE, -17, 0), [-125, -50, 88], [125, 50, 88]],
    W, H, { pad: 28, azimuth: 42 }
  );

  const structure = () => {
    const out = [];
    // Kiri: Tangga 4-Fold Rolling-Origin (Fold 1..4 melebar ke kanan + celah gap 3 hari)
    const folds = [
      { y: -48, w: 68, h: 10, lbl: "F1" },
      { y: -28, w: 84, h: 14, lbl: "F2" },
      { y: -8,  w: 100, h: 18, lbl: "F3" },
      { y: 12,  w: 116, h: 22, lbl: "F4" },
    ];
    for (const f of folds) {
      // Bagian latih (82% inner-train + 18% inner-val)
      out.push(S(k.slabOf({ x: -120, y: f.y, w: f.w - 22, d: 15, r: 1.5 }, 0, f.h, P, 3, 0.5), { tone: "mid" }));
      // Bagian validasi luar (terpisah celah 3 hari)
      out.push(S(k.slabOf({ x: -120 + f.w - 17, y: f.y, w: 18, d: 15, r: 1.5 }, 0, f.h + 4, P, 3, 0.5), { tone: "hi" }));
      out.push(k.faceTextSvg(k.topMatrix([-120 + f.w - 8, f.y + 7.5], f.h + 4, P, "x"), f.lbl, { size: 2.8, tone: "hi", anchor: "middle" }));
    }

    // Kanan: Menara Pohon Simetris (Oblivious Tree) Depth 4 (4 tingkat bertumpuk) + 3 saluran Direct Multi-Output
    const tiers = [
      { z: 0,  w: 96, d: 78, h: 10, tone: "lo" },
      { z: 12, w: 78, d: 62, h: 10, tone: "mid" },
      { z: 24, w: 60, d: 46, h: 10, tone: "mid" },
      { z: 36, w: 42, d: 30, h: 10, tone: "hi" },
    ];
    for (const t of tiers) {
      out.push(S(k.slabOf({ x: 74 - t.w / 2, y: -14 - t.d / 2, w: t.w, d: t.d, r: 2.5 }, t.z, t.h, P, 4, 0.6), { tone: t.tone }));
    }
    // 3 saluran keluaran terpisah (Direct Multi-Output: h+1, h+2, h+3 — tidak merambat!)
    for (const [cx, lbl] of [[44, "h+1"], [74, "h+2"], [104, "h+3"]]) {
      out.push(S(k.cylinder(cx, 36, 7.5, 0, 16, P, 24), { tone: "hi" }));
      out.push(k.faceTextSvg(k.topMatrix([cx, 36], 16, P, "x"), lbl, { size: 2.8, tone: "hi", anchor: "middle" }));
    }
    return out.join("");
  };

  // Kaliper pemilih Fold 1..4 (bergerak sepanjang sumbu Y tangga fold)
  const caliper = () => {
    const out = [
      S(k.slabOf({ x: -128, y: -6, w: 12, d: 12, r: 2 }, 24, 14, P, 3, 0.5), { tone: "hi", lit: true }),
      S(k.cylinder(-122, 0, 3.8, 38, 6, P, 20), { tone: "hi", lit: true }),
      L(k.knurl(-122, 0, 3.8, 38, 44, 20, P), { tone: "lo" }),
    ];
    return out.join("");
  };

  const yStops = [-40.5, -20.5, -0.5, 19.5];
  const svg = k.figureSvg({
    width: W, height: H,
    label: "Meja kalibrasi CatBoost EXP_part96: tangga 4-fold rolling-origin (1.441 hari uji, gap 3 hari, seleksi bersarang 82/18) di sebelah menara pohon simetris oblivious depth 4 (300 iterasi, lr 0,04) dengan 3 saluran direct multi-output h+1, h+2, h+3.",
    body: [
      basePlate(PLATE, 12, 5, P),
      structure(),
      `<g data-part="caliper" transform="${k.translateAlong(P, [0, yStops[0], 0])}">${caliper()}</g>`,
    ],
  });

  const live = `
const P = ${JSON.stringify(P)};
const yStops = ${JSON.stringify(yStops)};
const stage = document.querySelector(".iso-stage");
const cal = stage.querySelector('[data-part="caliper"]');
const readout = document.querySelector("[data-readout]");
let y = yStops[0], target = yStops[0], frame = 0, last = 0, clock = 0, touring = true, visible = false, idle = 0;
const infos = [
  "Fold 1 (2017-10..2018-09 · 345 hari) · gap 3h · nested 82/18 · depth=4 iter=300 lr=0,04",
  "Fold 2 (2018-10..2019-09 · 365 hari) · gap 3h · nested 82/18 · 3 model terpisah h+1..3",
  "Fold 3 (2019-10..2020-09 · 366 hari) · gap 3h · nested 82/18 · 24 trial pencarian",
  "Fold 4 (2020-10..2021-09 · 365 hari) · total 1.441 hari uji · validasi luar tidak dilihat"
];
function draw() {
  cal.setAttribute("transform", translateAlong(P, [0, y, 0]));
  const i = yStops.reduce((b, s, k) => Math.abs(s - y) < Math.abs(yStops[b] - y) ? k : b, 0);
  if (readout.textContent !== infos[i]) readout.textContent = infos[i];
}
function tick(now) {
  const dt = last ? Math.min((now - last)/1000, 1/30) : 1/60; last = now;
  if (touring) { clock += dt; target = yStops[Math.floor(clock / 2.2) % 4]; }
  y += (target - y) * (1 - Math.exp(-dt / 0.24));
  if (Math.abs(target - y) < 0.05) y = target;
  draw();
  frame = (visible && (touring || y !== target)) ? requestAnimationFrame(tick) : 0;
}
const run = () => { if (!frame && visible) { last = 0; frame = requestAnimationFrame(tick); } };
const pick = (i) => { touring = false; target = yStops[i]; clearTimeout(idle); idle = setTimeout(() => { touring = true; clock = 0; run(); }, 3800); run(); };
new IntersectionObserver((es) => { visible = es[es.length-1].isIntersecting; if (visible) run(); }).observe(stage);
stage.addEventListener("pointermove", (e) => { const b = stage.getBoundingClientRect(); const f = (e.clientX - b.left) / b.width; pick(Math.min(3, Math.max(0, Math.floor(f * 4)))); });
stage.addEventListener("keydown", (e) => { const cur = yStops.reduce((b,s,k)=>Math.abs(s-target)<Math.abs(yStops[b]-target)?k:b,0); if (e.key==="ArrowRight"||e.key==="ArrowDown") pick(Math.min(3,cur+1)); if (e.key==="ArrowLeft"||e.key==="ArrowUp") pick(Math.max(0,cur-1)); });
draw();
`;

  const body = k.plateHtml({
    fig: "Tahap 3 — Modeling",
    title: "Pohon Oblivious CatBoost & 4-Fold Bersarang",
    hint: "Geser kursor / panah untuk menelusuri Fold 1 → Fold 4",
    readout: "Fold 1 (2017-10..2018-09 · 345 hari) · gap 3h · nested 82/18 · depth=4 iter=300 lr=0,04",
    keys: [
      { mark: "lit", label: "Kaliper pemilih fold (seleksi bersarang 82/18; validasi luar tidak pernah dipakai memilih)" },
      { mark: "raised", label: "Menara pohon simetris depth 4 (iterations=300, lr=0,04) & 3 saluran direct multi-output" },
    ],
    caption:
      "Arsitektur dan protokol validasi EXP_part96 (CatBoost FS2, target log_Q). Tiga model pohon simetris (oblivious) kedalaman 4 dibangun terpisah untuk Q(t+1), Q(t+2), dan Q(t+3) sehingga galat prediksi tidak merambat antar horizon. Hiperparameter dipilih strictly di inner-val 18% (gap 3 hari) pada masing-masing dari 4 fold rolling-origin (1.441 hari uji). Skor CV terseleksi dari >190 kandidat.",
    body: `<div class="iso-stage" tabindex="0" role="slider" aria-label="Pemilih Fold 1 hingga 4">${svg}</div>`,
  });
  writeFileSync(join(OUT_DIR, `tahap3_modeling${suffix}`), k.pageHtml({ title: "Tahap 3 — Anatomi Modeling (EXP_part96)", theme, body, script: kitScript() + live }));
}

// ============================================================================
// FIGUR 4: TAHAP PREDIKSI — Meja Tiga Dial Multi-Horizon (h+1, h+2, h+3)
// ============================================================================
function buildTahap4() {
  const PLATE = { x: -136, y: -64, w: 272, d: 128, r: 8 };
  const DIALS = [[-74, -8, "h+1"], [0, -8, "h+2"], [74, -8, "h+3"]];
  const DIAL_R = 23;
  const DIAL_Z = 34;
  const DIAL_H = 10;
  const DIAL_TOP = DIAL_Z + DIAL_H;

  const P = k.fitProjection(
    [...k.boxCorners(PLATE, -17, 0), [-100, -35, DIAL_TOP + 6], [100, 35, DIAL_TOP + 6]],
    W, H, { pad: 28, azimuth: 42 }
  );

  // Fungsi jarum dial: NSE 0.0..1.0 dipetakan ke sudut -135 deg .. +135 deg
  const needleAt = (cx, cy, nse) => {
    const angle = (-0.375 + nse * 0.75) * Math.PI * 2;
    return k.lineOnTop(
      [cx - Math.sin(angle) * 3.5, cy + Math.cos(angle) * 3.5],
      [cx + Math.sin(angle) * (DIAL_R - 4.5), cy - Math.cos(angle) * (DIAL_R - 4.5)],
      DIAL_TOP + 0.3, P
    );
  };

  const dialsSvg = () => {
    const out = [];
    for (const [cx, cy, lbl] of DIALS) {
      // Pilar penyangga dial
      out.push(S(k.cylinder(cx, cy, 8, 0, 5, P, 24), { tone: "mid" }));
      out.push(S(k.cylinder(cx, cy, 4.2, 5, DIAL_Z - 5, P, 24), { tone: "mid", crease: "none" }));
      // Badan dial + knurl bezel + radial ticks
      out.push(S(k.cylinder(cx, cy, DIAL_R, DIAL_Z, DIAL_H, P, 56, 0.8), { tone: "hi", crease: "lo" }));
      out.push(L(k.knurl(cx, cy, DIAL_R, DIAL_TOP - 3.2, DIAL_TOP, 72, P, 0.3), { tone: "lo" }));
      out.push(L(k.ring(cx, cy, DIAL_R - 2.4, DIAL_TOP, P, 56), { tone: "lo" }));
      const ticks = k.radialTicks(cx, cy, DIAL_R - 3.2, 40, 4, DIAL_TOP, [1.4, 2.8], P);
      out.push(L(ticks.minor, { tone: "lo" }), L(ticks.major, { tone: "mid" }));
      // Pin batas ambang NSE = 0,90 (tidak pernah tersentuh jarum!)
      const a90 = (-0.375 + 0.90 * 0.75) * Math.PI * 2;
      const px90 = cx + Math.sin(a90) * (DIAL_R - 5.5);
      const py90 = cy - Math.cos(a90) * (DIAL_R - 5.5);
      out.push(S(k.cylinder(px90, py90, 1.5, DIAL_TOP, 2.5, P, 14), { tone: "hi", lit: true }));
      out.push(k.faceTextSvg(k.topMatrix([cx, cy + 10], DIAL_TOP, P, "x"), lbl, { size: 3.4, tone: "lo", anchor: "middle" }));
    }
    return out.join("");
  };

  const lever = () => {
    return [
      S(k.slabOf({ x: -12, y: 24, w: 24, d: 22, r: 2 }, 3, 6, P, 4, 0.5), { tone: "hi", lit: true }),
      S(k.cylinder(0, 35, 5, 9, 5, P, 24), { tone: "hi", lit: true }),
      L(k.knurl(0, 35, 5, 9, 14, 24, P), { tone: "lo" }),
    ].join("");
  };

  const stops = [-48, 48];
  const svg = k.figureSvg({
    width: W, height: H,
    label: "Meja tiga dial multi-horizon EXP_part96 (CatBoost FS2): tiga dial NSE (h+1, h+2, h+3) dengan pin batas 0,90 dan tuas geser Skenario A (Prakiraan Murni) vs Skenario B (NOWCAST).",
    body: [
      basePlate(PLATE, 12, 5, P),
      twinRails(-68, 68, 26, 40, P),
      dialsSvg(),
      `<path data-part="n0" class="iso-line" data-tone="lit" data-free="start" d="${needleAt(DIALS[0][0], DIALS[0][1], 0.8060)}" style="stroke-width:1.4"/>`,
      `<path data-part="n1" class="iso-line" data-tone="lit" data-free="start" d="${needleAt(DIALS[1][0], DIALS[1][1], 0.6468)}" style="stroke-width:1.4"/>`,
      `<path data-part="n2" class="iso-line" data-tone="lit" data-free="start" d="${needleAt(DIALS[2][0], DIALS[2][1], 0.5245)}" style="stroke-width:1.4"/>`,
      `<g data-part="lever" transform="${k.translateAlong(P, [stops[0], 0, 0])}">${lever()}</g>`,
    ],
  });

  const live = `
const P = ${JSON.stringify(P)};
const DIALS = ${JSON.stringify(DIALS)};
const DIAL_R = ${DIAL_R}, DIAL_TOP = ${DIAL_TOP};
const stops = ${JSON.stringify(stops)};
const SCEN = [
  { vals: [0.8060, 0.6468, 0.5245], text: "Skenario A (Prakiraan) · 4-Fold (ddof=1): h+1 0,8060 | h+2 0,6468 | h+3 0,5245 · OOF h+1 0,8475 (< 0,90)" },
  { vals: [0.8480, 0.6773, 0.5474], text: "Skenario B (NOWCAST) · 4-Fold (ddof=1): h+1 0,8480 | h+2 0,6773 | h+3 0,5474 · OOF h+1 0,8798 (< 0,90)" }
];
const stage = document.querySelector(".iso-stage");
const lev = stage.querySelector('[data-part="lever"]');
const needles = [stage.querySelector('[data-part="n0"]'), stage.querySelector('[data-part="n1"]'), stage.querySelector('[data-part="n2"]')];
const readout = document.querySelector("[data-readout]");
const needleAt = (cx, cy, nse) => {
  const angle = (-0.375 + nse * 0.75) * Math.PI * 2;
  return lineOnTop([cx - Math.sin(angle) * 3.5, cy + Math.cos(angle) * 3.5], [cx + Math.sin(angle) * (DIAL_R - 4.5), cy - Math.cos(angle) * (DIAL_R - 4.5)], DIAL_TOP + 0.3, P);
};
let x = stops[0], targetX = stops[0], cur = [0.8060, 0.6468, 0.5245], tgt = [0.8060, 0.6468, 0.5245];
let frame = 0, last = 0, clock = 0, touring = true, visible = false, idle = 0;
function draw() {
  lev.setAttribute("transform", translateAlong(P, [x, 0, 0]));
  for (let i = 0; i < 3; i++) needles[i].setAttribute("d", needleAt(DIALS[i][0], DIALS[i][1], cur[i]));
  const si = Math.abs(x - stops[0]) < Math.abs(x - stops[1]) ? 0 : 1;
  if (readout.textContent !== SCEN[si].text) readout.textContent = SCEN[si].text;
}
function tick(now) {
  const dt = last ? Math.min((now - last)/1000, 1/30) : 1/60; last = now;
  if (touring) { clock += dt; const si = Math.floor(clock / 3.0) % 2; targetX = stops[si]; tgt = SCEN[si].vals; }
  const kE = 1 - Math.exp(-dt / 0.25);
  x += (targetX - x) * kE;
  for (let i = 0; i < 3; i++) cur[i] += (tgt[i] - cur[i]) * kE;
  draw();
  const done = !touring && Math.abs(x - targetX) < 0.05 && cur.every((v,i)=>Math.abs(v-tgt[i])<0.0005);
  frame = (visible && !done) ? requestAnimationFrame(tick) : 0;
}
const run = () => { if (!frame && visible) { last = 0; frame = requestAnimationFrame(tick); } };
const pick = (si) => { touring = false; targetX = stops[si]; tgt = SCEN[si].vals; clearTimeout(idle); idle = setTimeout(() => { touring = true; clock = 0; run(); }, 4000); run(); };
new IntersectionObserver((es) => { visible = es[es.length-1].isIntersecting; if (visible) run(); }).observe(stage);
stage.addEventListener("pointermove", (e) => { const b = stage.getBoundingClientRect(); pick((e.clientX - b.left) / b.width > 0.5 ? 1 : 0); });
stage.addEventListener("keydown", (e) => { if (e.key==="ArrowRight") pick(1); if (e.key==="ArrowLeft") pick(0); });
draw();
`;

  const body = k.plateHtml({
    fig: "Tahap 4 — Prediksi & Hasil",
    title: "Tiga Dial Multi-Horizon EXP_part96",
    hint: "Arahkan kursor / panah kiri-kanan untuk beralih Skenario A ↔ B (NOWCAST)",
    readout: "Skenario A (Prakiraan) · 4-Fold (ddof=1): h+1 0,8060 | h+2 0,6468 | h+3 0,5245 · OOF h+1 0,8475 (< 0,90)",
    keys: [
      { mark: "lit", label: "Jarum NSE (h+1, h+2, h+3), pin ambang 0,90 (tidak tercapai), & tuas A/B" },
      { mark: "raised", label: "Tiga dial multi-horizon CatBoost FS2 (ΔNSE OOF vs Persistence A: +0,0239 [+0,0065, +0,0478])" },
    ],
    caption:
      "Hasil prediksi multi-horizon EXP_part96 (CatBoost FS2, target log_Q, kembali ke m3/s sebelum metrik). Akurasi turun dari h+1 ke h+3 (diduga karena respons DAS cepat dan tanpa prakiraan hujan NWP). Pin batas 0,90 tidak tercapai baik di Skenario A maupun NOWCAST B. Hindcast (IMERG Final Run V07B), skor CV terseleksi dari >190 kandidat, tanpa holdout bersih 2023–2025.",
    body: `<div class="iso-stage" tabindex="0" role="slider" aria-label="Pemilih hasil Skenario A dan B">${svg}</div>`,
  });
  writeFileSync(join(OUT_DIR, `tahap4_prediksi${suffix}`), k.pageHtml({ title: "Tahap 4 — Anatomi Prediksi (EXP_part96)", theme, body, script: kitScript() + live }));
}

buildTahap1();
buildTahap2();
buildTahap3();
buildTahap4();
console.log(`=== 4 FIGUR ANATOMI ISOMETRIK (${theme}) SELESAI -> ${OUT_DIR} ===`);

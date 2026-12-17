"""
Pembuat 4 Slide Presentasi 16:9 Bergaya ANATOMI (HTML/SVG Mandiri, Mode Terang & Gelap)
======================================================================================
Mengikuti seluruh aturan BAGIAN 0 + PROMPT 1-4 di `perintah.md`:
- Rasio 16:9 (viewBox 1600x900), judul >= 32 px, label >= 18 px, tanpa emoji, Bahasa Indonesia.
- Kode warna: biru = data, hijau-kebiruan = preprocessing, oranye = model, ungu = hasil.
- Mode terang & gelap dengan kontras >= 4,5:1.
- Footer kejujuran ilmiah wajib pada setiap slide.
- Catatan pembicara (3-4 kalimat) & pesan utama di bawah kanvas.
"""

from __future__ import annotations

import base64
from pathlib import Path

OUT_DIR = Path(r"D:\7. Machine Learning Hidrologi\proyek_v2\results\naskah\presentasi_anatomi")
OUT_DIR.mkdir(parents=True, exist_ok=True)
G09_PNG = Path(r"D:\7. Machine Learning Hidrologi\proyek_v2\results\naskah\gambar\G09_peta_das_imerg_pos_nanjung.png")

FOOTER_TEXT = "Hindcast (IMERG Final Run V07B), bukan operasional real-time. Skor CV terseleksi dari >190 kandidat; tanpa holdout bersih 2023-2025."

COMMON_CSS = """
:root {
  --bg: #F6F8FB; --card: #FFFFFF; --ink: #132030; --muted: #4A5A6B;
  --border: #CBD5E1; --grid: #E2E8F0; --box: #EDF3F9;
  --blue: #1D5FA7; --blue-bg: #E3EFFB;
  --teal: #0F7E73; --teal-bg: #E0F4F1;
  --orange: #C85D11; --orange-bg: #FDF0E4;
  --purple: #6A3AB2; --purple-bg: #F0E8FB;
  --red: #B8292F; --red-bg: #FCEAEA;
}
[data-theme="dark"] {
  --bg: #0D1420; --card: #141E2E; --ink: #F1F5F9; --muted: #B0C0D4;
  --border: #2C3D55; --grid: #223044; --box: #1B293D;
  --blue: #60A5FA; --blue-bg: #172B45;
  --teal: #34D399; --teal-bg: #13312E;
  --orange: #FB923C; --orange-bg: #362213;
  --purple: #C084FC; --purple-bg: #291B3D;
  --red: #F87171; --red-bg: #3A181B;
}
* { box-sizing: border-box; }
body { margin: 0; padding: 20px; background: var(--bg); color: var(--ink); font-family: "Segoe UI", Arial, sans-serif; display: flex; flex-direction: column; align-items: center; gap: 16px; }
.topbar { width: 100%; max-width: 1440px; display: flex; justify-content: space-between; align-items: center; }
.btn { padding: 8px 16px; border: 1.5px solid var(--border); background: var(--card); color: var(--ink); border-radius: 6px; font-weight: 600; cursor: pointer; font-size: 14px; }
.btn:hover { border-color: var(--blue); }
.slide-wrap { width: 100%; max-width: 1440px; aspect-ratio: 16 / 9; background: var(--card); border: 1.5px solid var(--border); border-radius: 10px; overflow: hidden; box-shadow: 0 8px 24px rgba(0,0,0,0.08); }
svg { width: 100%; height: 100%; display: block; }
.notes { width: 100%; max-width: 1440px; background: var(--card); border: 1.5px solid var(--border); border-radius: 8px; padding: 16px 22px; line-height: 1.55; font-size: 15px; }
.notes h3 { margin: 0 0 6px 0; font-size: 16px; color: var(--blue); }
.notes p { margin: 4px 0; }
text { font-family: "Segoe UI", Arial, sans-serif; fill: var(--ink); }
.t-title { font-size: 34px; font-weight: 800; }
.t-sub { font-size: 20px; fill: var(--muted); }
.t-sec { font-size: 22px; font-weight: 700; }
.t-lbl { font-size: 18px; font-weight: 600; }
.t-lbl-sm { font-size: 18px; font-weight: 400; fill: var(--muted); }
.t-num { font-size: 26px; font-weight: 800; }
.t-badge { font-size: 18px; font-weight: 800; fill: #FFFFFF; text-anchor: middle; dominant-baseline: central; }
.t-foot { font-size: 15px; fill: var(--muted); }
"""

TOGGLE_JS = """
<script>
function toggleTheme() {
  const r = document.documentElement;
  const cur = r.getAttribute("data-theme") === "dark" ? "light" : "dark";
  r.setAttribute("data-theme", cur);
}
</script>
"""


def wrap_html(title: str, svg_body: str, pesan: str, catatan: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="id" data-theme="light">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{title}</title>
<style>{COMMON_CSS}</style>
</head>
<body>
<div class="topbar">
  <strong>{title}</strong>
  <button class="btn" onclick="toggleTheme()">Ganti Mode Terang / Gelap</button>
</div>
<div class="slide-wrap">
  <svg viewBox="0 0 1600 900" xmlns="http://www.w3.org/2000/svg">
    {svg_body}
  </svg>
</div>
<div class="notes">
  <h3>Pesan Utama</h3>
  <p><strong>{pesan}</strong></p>
  <h3>Catatan Pembicara (30–60 detik)</h3>
  <p>{catatan}</p>
</div>
{TOGGLE_JS}
</body>
</html>
"""


def badge(cx: int, cy: int, num: str, fill_var: str) -> str:
    return f'<circle cx="{cx}" cy="{cy}" r="18" fill="var({fill_var})"/><text x="{cx}" y="{cy}" class="t-badge">{num}</text>'


def build_slide1() -> str:
    b64 = base64.b64encode(G09_PNG.read_bytes()).decode("ascii") if G09_PNG.exists() else ""
    img_el = f'<image href="data:image/png;base64,{b64}" x="560" y="128" width="480" height="390" preserveAspectRatio="xMidYMid meet"/>' if b64 else '<rect x="560" y="130" width="480" height="380" fill="var(--blue-bg)" stroke="var(--blue)" stroke-width="2"/>'

    svg = f"""
    <rect x="0" y="0" width="1600" height="900" fill="var(--card)"/>
    <rect x="0" y="0" width="1600" height="10" fill="var(--blue)"/>
    <text x="48" y="60" class="t-title">TAHAP 1 — ANATOMI SUMBER DATA DAN SATU HARI</text>
    <text x="48" y="92" class="t-sub">Dua sumber data, satu DAS, dan jam terbit yang menentukan informasi kausal model</text>

    <!-- Objek Utama Tengah: Peta DAS G09 + Bingkai Lapisan Dibongkar -->
    <rect x="546" y="116" width="508" height="414" rx="12" fill="var(--box)" stroke="var(--blue)" stroke-width="2.5"/>
    {img_el}
    <!-- Indikator tumpukan 3 lapis miring di pojok kiri atas kotak tengah -->
    <polygon points="562,155 612,135 662,155 612,175" fill="var(--blue-bg)" stroke="var(--blue)" stroke-width="2"/>
    <polygon points="562,172 612,152 662,172 612,192" fill="var(--teal-bg)" stroke="var(--teal)" stroke-width="2" stroke-dasharray="5,3"/>
    <circle cx="612" cy="144" r="5" fill="var(--red)"/>
    <text x="670" y="152" font-size="14" font-weight="700" fill="var(--blue)">3 Lapis: Poligon DAS + Grid 8x9 + Pos</text>

    <!-- Label 1 (kiri atas) -->
    <rect x="44" y="120" width="450" height="112" rx="8" fill="var(--blue-bg)" stroke="var(--blue)" stroke-width="1.8"/>
    {badge(72, 152, "1", "--blue")}
    <text x="102" y="156" class="t-lbl">Pos Duga Air Citarum-Nanjung</text>
    <text x="102" y="184" class="t-lbl-sm">Kode 02-016-04-02; outlet DAS</text>
    <text x="102" y="212" class="t-lbl-sm">-6,9417125; 107,5361674</text>
    <line x1="494" y1="176" x2="546" y2="210" stroke="var(--blue)" stroke-width="2.2"/>
    <circle cx="546" cy="210" r="5" fill="var(--blue)"/>

    <!-- Label 6 (kiri tengah) -->
    <rect x="44" y="256" width="450" height="120" rx="8" fill="var(--blue-bg)" stroke="var(--blue)" stroke-width="1.8"/>
    {badge(72, 288, "6", "--blue")}
    <text x="102" y="292" class="t-lbl">Periode &amp; Kelengkapan Data</text>
    <text x="102" y="320" class="t-lbl-sm">Debit+hujan: 2013 &amp; 2015–2022</text>
    <text x="102" y="348" class="t-lbl-sm">2014 kosong; hujan 3.652 hari, 0 NaN</text>
    <line x1="494" y1="316" x2="546" y2="316" stroke="var(--blue)" stroke-width="2.2"/>
    <circle cx="546" cy="316" r="5" fill="var(--blue)"/>

    <!-- Label 5 (kiri bawah) -->
    <rect x="44" y="400" width="450" height="128" rx="8" fill="var(--blue-bg)" stroke="var(--blue)" stroke-width="1.8"/>
    {badge(72, 432, "5", "--blue")}
    <text x="102" y="436" class="t-lbl">Definisi Debit Harian BBWS</text>
    <text x="102" y="464" class="t-lbl-sm">Rata-rata 3 pembacaan muka air</text>
    <text x="102" y="492" class="t-lbl-sm">pukul 07.00, 12.00, 18.00 WIB hari t</text>
    <line x1="494" y1="464" x2="546" y2="430" stroke="var(--blue)" stroke-width="2.2"/>
    <circle cx="546" cy="430" r="5" fill="var(--blue)"/>

    <!-- Label 2 (kanan atas) -->
    <rect x="1106" y="120" width="450" height="112" rx="8" fill="var(--blue-bg)" stroke="var(--blue)" stroke-width="1.8"/>
    {badge(1134, 152, "2", "--blue")}
    <text x="1164" y="156" class="t-lbl">Poligon DAS (DEM SRTM 30 m)</text>
    <text x="1164" y="186" class="t-num" fill="var(--blue)">1.746,10 km2</text>
    <text x="1164" y="214" class="t-lbl-sm">+1,64% terhadap 1.718 km2 resmi</text>
    <line x1="1106" y1="176" x2="1054" y2="210" stroke="var(--blue)" stroke-width="2.2"/>
    <circle cx="1054" cy="210" r="5" fill="var(--blue)"/>

    <!-- Label 3 (kanan tengah) -->
    <rect x="1106" y="256" width="450" height="120" rx="8" fill="var(--blue-bg)" stroke="var(--blue)" stroke-width="1.8"/>
    {badge(1134, 288, "3", "--blue")}
    <text x="1164" y="292" class="t-lbl">Grid Hujan IMERG V07B (0,1 deg)</text>
    <text x="1164" y="320" class="t-lbl-sm">8x9 = 72 sel (~11 km), 29 sel aktif</text>
    <text x="1164" y="348" class="t-lbl-sm">Mencakup 100% poligon DAS</text>
    <line x1="1106" y1="316" x2="1054" y2="316" stroke="var(--blue)" stroke-width="2.2"/>
    <circle cx="1054" cy="316" r="5" fill="var(--blue)"/>

    <!-- Label 4 (kanan bawah) -->
    <rect x="1106" y="400" width="450" height="128" rx="8" fill="var(--blue-bg)" stroke="var(--blue)" stroke-width="1.8"/>
    {badge(1134, 432, "4", "--blue")}
    <text x="1164" y="436" class="t-lbl">Hujan DAS Berbobot Luas Irisan</text>
    <text x="1164" y="466" class="t-num" fill="var(--blue)">r = 0,9999</text>
    <text x="1164" y="494" class="t-lbl-sm">vs gpm_mm lama (n = 3.282 hari)</text>
    <line x1="1106" y1="464" x2="1054" y2="430" stroke="var(--blue)" stroke-width="2.2"/>
    <circle cx="1054" cy="430" r="5" fill="var(--blue)"/>

    <!-- Gambar 1B: Strip Anatomi Satu Hari (t-1 18:00 s.d. t+1 07:00 WIB) -->
    <rect x="44" y="554" width="1512" height="288" rx="10" fill="var(--box)" stroke="var(--border)" stroke-width="1.8"/>
    <text x="68" y="590" class="t-sec">Anatomi Satu Hari (18.00 WIB t-1 s.d. 07.00 WIB t+1): Dua Skenario Jam Terbit</text>

    <!-- Sumbu Waktu -->
    <line x1="210" y1="636" x2="1500" y2="636" stroke="var(--ink)" stroke-width="2.5"/>
    <!-- Tick: t-1 18:00 (210), t 07:00 (664), t 12:00 (839), t 18:00 (1048), t+1 07:00 (1500) -->
    <rect x="210" y="612" width="454" height="24" fill="var(--grid)" opacity="0.8"/>
    <text x="437" y="629" font-size="15" font-weight="600" text-anchor="middle" fill="var(--muted)">18.00–07.00: tidak ada pembacaan</text>
    <rect x="1048" y="612" width="452" height="24" fill="var(--grid)" opacity="0.8"/>
    <text x="1274" y="629" font-size="15" font-weight="600" text-anchor="middle" fill="var(--muted)">18.00–07.00: tidak ada pembacaan</text>

    <!-- Penanda pembacaan debit hari t -->
    <circle cx="664" cy="636" r="8" fill="var(--red)"/><text x="664" y="666" font-size="17" font-weight="700" text-anchor="middle">t 07.00</text>
    <circle cx="839" cy="636" r="8" fill="var(--red)"/><text x="839" y="666" font-size="17" font-weight="700" text-anchor="middle">t 12.00</text>
    <circle cx="1048" cy="636" r="8" fill="var(--red)"/><text x="1048" y="666" font-size="17" font-weight="700" text-anchor="middle">t 18.00</text>
    <circle cx="210" cy="636" r="6" fill="var(--ink)"/><text x="210" y="666" font-size="17" font-weight="600" text-anchor="middle">t-1 18.00</text>
    <circle cx="1500" cy="636" r="8" fill="var(--red)"/><text x="1500" y="666" font-size="17" font-weight="700" text-anchor="middle">t+1 07.00</text>

    <!-- Jalur Skenario A -->
    <text x="68" y="726" class="t-lbl" fill="var(--blue)">Skenario A</text>
    <rect x="210" y="694" width="838" height="46" rx="6" fill="var(--blue)" opacity="0.88"/>
    <text x="629" y="724" font-size="19" font-weight="700" fill="#FFFFFF" text-anchor="middle">Hujan A (18.00 t-1 s.d. 18.00 t) — PRAKIRAAN MURNI</text>
    <line x1="1048" y1="686" x2="1048" y2="750" stroke="var(--blue)" stroke-width="4"/>
    <text x="1064" y="724" class="t-lbl" fill="var(--blue)">Terbit 18.00 WIB hari t</text>

    <!-- Jalur Skenario B (NOWCAST, pola garis miring) -->
    <text x="68" y="800" class="t-lbl" fill="var(--red)">Skenario B</text>
    <rect x="664" y="768" width="836" height="46" rx="6" fill="var(--red-bg)" stroke="var(--red)" stroke-width="2.5" stroke-dasharray="10,5"/>
    <text x="1082" y="798" font-size="19" font-weight="800" fill="var(--red)" text-anchor="middle">Hujan B (07.00 t s.d. 07.00 t+1) — NOWCAST: sepertiga target sudah teramati</text>
    <line x1="1500" y1="760" x2="1500" y2="824" stroke="var(--red)" stroke-width="4"/>

    <!-- Footer kejujuran ilmiah -->
    <text x="48" y="878" class="t-foot">{FOOTER_TEXT}</text>
    """
    return wrap_html(
        "Tahap 1 — Anatomi Sumber Data dan Satu Hari",
        svg,
        "Dua sumber data, satu DAS, dan jam terbit yang menentukan apa yang boleh dipakai model.",
        "Slide ini membedah dua sumber data utama kita: debit harian BBWS di Pos Nanjung yang dirata-rata dari pembacaan pukul 07.00, 12.00, dan 18.00 WIB, serta hujan satelit IMERG V07B berbobot luas irisan pada poligon DAS 1.746,10 km persegi. Garis waktu di bagian bawah menegaskan perbedaan krusial jam terbit: Skenario A terbit pukul 18.00 WIB hari t sebagai prakiraan murni ke depan, sedangkan Skenario B terbit pukul 07.00 WIB hari t+1 sehingga berstatus nowcast karena sepertiga target hari t+1 sudah teramati. Seluruh periode hujan lengkap 3.652 hari tanpa nilai kosong, sedangkan tahun 2014 kosong pada berkas debit awal.",
    )


def build_slide2() -> str:
    svg = f"""
    <rect x="0" y="0" width="1600" height="900" fill="var(--card)"/>
    <rect x="0" y="0" width="1600" height="10" fill="var(--teal)"/>
    <text x="48" y="60" class="t-title">TAHAP 2 — ANATOMI SATU BARIS DATA DAN ALUR PEMBERSIHAN</text>
    <text x="48" y="92" class="t-sub">Satu hari = satu baris: 45 atau 52 fitur masuk, 3 prediksi debit keluar, tanpa menyentuh masa depan</text>

    <!-- Gambar 2A: Pita Horizontal Satu Baris Sampel -->
    <text x="48" y="142" class="t-sec">Anatomi Satu Baris Sampel: Matriks X (N, 45) CatBoost/MLP | (N, 52) Ridge  →  Y (N, 3)</text>

    <!-- 4 blok pita fitur di kiri garis hari t -->
    <rect x="48" y="168" width="420" height="118" rx="8" fill="var(--blue-bg)" stroke="var(--blue)" stroke-width="2.5"/>
    {badge(78, 198, "1", "--blue")}
    <text x="106" y="203" class="t-lbl">F2 Dasar: 32 fitur</text>
    <text x="68" y="234" class="t-lbl-sm">Q lag 0–6, dQ_1/2, roll 3/7/14</text>
    <text x="68" y="262" class="t-lbl-sm">Hujan lag 0–6 &amp; fitur lain (lihat lampiran)</text>

    <rect x="480" y="168" width="210" height="118" rx="8" fill="var(--teal-bg)" stroke="var(--teal)" stroke-width="2.5"/>
    {badge(510, 198, "2", "--teal")}
    <text x="536" y="203" class="t-lbl">h_musim: +3</text>
    <text x="496" y="234" class="t-lbl-sm">sin/cos_doy, musim</text>
    <text x="496" y="262" class="t-lbl" fill="var(--teal)">Total FS1 = 35</text>

    <rect x="702" y="168" width="246" height="118" rx="8" fill="var(--teal-bg)" stroke="var(--teal)" stroke-width="2.5"/>
    {badge(732, 198, "3", "--teal")}
    <text x="760" y="203" class="t-lbl">j_spasial: +10</text>
    <text x="718" y="234" class="t-lbl-sm">fraksi basah, hulu/tengah/hilir</text>
    <text x="718" y="262" class="t-lbl" fill="var(--teal)">Total FS2 = 45 (CatBoost/MLP)</text>

    <rect x="960" y="168" width="234" height="118" rx="8" fill="var(--orange-bg)" stroke="var(--orange)" stroke-width="2.5" stroke-dasharray="8,4"/>
    {badge(990, 198, "4", "--orange")}
    <text x="1018" y="203" class="t-lbl">g_antecedent: +7</text>
    <text x="976" y="234" class="t-lbl-sm">API 0,80/0,90/0,95, P_sum_5</text>
    <text x="976" y="262" class="t-lbl" fill="var(--orange)">Total FS3 = 52 (Ridge)</text>

    <!-- Garis Hari t (Batas Kausal) -->
    <line x1="1214" y1="148" x2="1214" y2="338" stroke="var(--red)" stroke-width="4" stroke-dasharray="10,6"/>
    <rect x="1136" y="302" width="156" height="32" rx="6" fill="var(--red)"/>
    <text x="1214" y="324" font-size="17" font-weight="800" fill="#FFFFFF" text-anchor="middle">GARIS HARI t</text>
    <text x="620" y="322" class="t-lbl" fill="var(--teal)" text-anchor="middle">← HANYA DATA SAMPAI HARI t (KAUSAL MURNI)</text>

    <!-- 3 Kolom Target Y di kanan garis hari t -->
    <rect x="1236" y="168" width="316" height="118" rx="8" fill="var(--purple-bg)" stroke="var(--purple)" stroke-width="2.5"/>
    <text x="1394" y="202" class="t-lbl" fill="var(--purple)" text-anchor="middle">Keluaran Target Y (N, 3)</text>
    <rect x="1254" y="220" width="86" height="48" rx="6" fill="var(--purple)"/><text x="1297" y="250" font-size="18" font-weight="800" fill="#FFFFFF" text-anchor="middle">Q(t+1)</text>
    <rect x="1351" y="220" width="86" height="48" rx="6" fill="var(--purple)"/><text x="1394" y="250" font-size="18" font-weight="800" fill="#FFFFFF" text-anchor="middle">Q(t+2)</text>
    <rect x="1448" y="220" width="86" height="48" rx="6" fill="var(--purple)"/><text x="1491" y="250" font-size="18" font-weight="800" fill="#FFFFFF" text-anchor="middle">Q(t+3)</text>
    <text x="1394" y="322" class="t-lbl" fill="var(--purple)" text-anchor="middle">TARGET MASA DEPAN →</text>

    <!-- Gambar 2B: Alur Pembersihan 5 Stasiun Bernomor -->
    <rect x="48" y="370" width="1504" height="466" rx="10" fill="var(--box)" stroke="var(--border)" stroke-width="1.8"/>
    <text x="72" y="410" class="t-sec">Alur Pembersihan &amp; Transformasi (5 Stasiun Anti-Kebocoran)</text>

    <!-- 5 Stasiun -->
    <rect x="72" y="438" width="272" height="240" rx="8" fill="var(--card)" stroke="var(--teal)" stroke-width="2"/>
    {badge(104, 470, "1", "--teal")}
    <text x="132" y="476" class="t-lbl">Reindex Kalender</text>
    <text x="90" y="514" class="t-lbl-sm">Kalender harian penuh</text>
    <text x="90" y="544" class="t-lbl-sm">2013-01-01 s.d.</text>
    <text x="90" y="574" class="t-lbl-sm">2022-12-31</text>
    <text x="90" y="614" class="t-lbl-sm">Celah terlihat eksplisit</text>
    <line x1="344" y1="558" x2="368" y2="558" stroke="var(--teal)" stroke-width="3"/>

    <rect x="368" y="438" width="272" height="240" rx="8" fill="var(--card)" stroke="var(--red)" stroke-width="2"/>
    {badge(400, 470, "2", "--red")}
    <text x="428" y="476" class="t-lbl">Target Asli</text>
    <text x="386" y="514" class="t-lbl" fill="var(--red)">Target TIDAK diimputasi</text>
    <text x="386" y="550" class="t-lbl-sm">Baris dengan target</text>
    <text x="386" y="580" class="t-lbl-sm">Q(t+1..3) kosong</text>
    <text x="386" y="610" class="t-lbl-sm">langsung dibuang</text>
    <line x1="640" y1="558" x2="664" y2="558" stroke="var(--teal)" stroke-width="3"/>

    <rect x="664" y="438" width="272" height="240" rx="8" fill="var(--card)" stroke="var(--teal)" stroke-width="2"/>
    {badge(696, 470, "3", "--teal")}
    <text x="724" y="476" class="t-lbl">Imputasi Kausal</text>
    <text x="682" y="514" class="t-lbl-sm">ffill maksimal 2 hari</text>
    <text x="682" y="546" class="t-lbl" fill="var(--red)">DILARANG bfill,</text>
    <text x="682" y="574" class="t-lbl-sm">interpolasi 2 arah, center</text>
    <text x="682" y="610" class="t-lbl-sm">Celah &gt;2 hari (2014;</text>
    <text x="682" y="638" class="t-lbl-sm">2017-12-30..31) kosong</text>
    <line x1="936" y1="558" x2="960" y2="558" stroke="var(--teal)" stroke-width="3"/>

    <rect x="960" y="438" width="272" height="240" rx="8" fill="var(--card)" stroke="var(--teal)" stroke-width="2"/>
    {badge(992, 470, "4", "--teal")}
    <text x="1020" y="476" class="t-lbl">Transformasi Target</text>
    <text x="978" y="512" class="t-lbl-sm">log_Q (CatBoost):</text>
    <text x="978" y="540" font-size="17" font-weight="700" fill="var(--teal)">y = ln(1 + Q(t+h))</text>
    <text x="978" y="578" class="t-lbl-sm">log_rasio (MLP, Ridge):</text>
    <text x="978" y="606" font-size="17" font-weight="700" fill="var(--teal)">y = ln(Q(t+h)/Q(t))</text>
    <text x="978" y="644" class="t-lbl-sm">Kembali ke m3/s sblm metrik</text>
    <line x1="1232" y1="558" x2="1256" y2="558" stroke="var(--teal)" stroke-width="3"/>

    <rect x="1256" y="438" width="272" height="240" rx="8" fill="var(--card)" stroke="var(--teal)" stroke-width="2"/>
    {badge(1288, 470, "5", "--teal")}
    <text x="1316" y="476" class="t-lbl">Scaler In-Fold</text>
    <text x="1274" y="514" class="t-lbl-sm">StandardScaler fit hanya</text>
    <text x="1274" y="544" class="t-lbl-sm">pada data latih fold</text>
    <text x="1274" y="574" class="t-lbl-sm">(Ridge dan MLP)</text>
    <text x="1274" y="614" class="t-lbl-sm">CatBoost tanpa scaler</text>

    <!-- Ikon Gembok Uji Kebocoran -->
    <rect x="72" y="706" width="1456" height="104" rx="8" fill="var(--teal-bg)" stroke="var(--teal)" stroke-width="2.2"/>
    <rect x="104" y="746" width="38" height="32" rx="4" fill="var(--teal)"/>
    <path d="M112,746 L112,734 A11,11 0 0,1 134,734 L134,746" fill="none" stroke="var(--teal)" stroke-width="4.5"/>
    <circle cx="123" cy="762" r="4" fill="#FFFFFF"/>
    <text x="164" y="752" class="t-sec" fill="var(--teal)">Verifikasi Anti-Kebocoran Otomatis (Selisih = 0)</text>
    <text x="164" y="786" class="t-lbl-sm">Uji kebocoran: acak seluruh data setelah t, prediksi sebelum t tidak berubah (selisih 0). Transformasi log_rasio mewarisi jangkar persistence.</text>

    <text x="48" y="878" class="t-foot">{FOOTER_TEXT}</text>
    """
    return wrap_html(
        "Tahap 2 — Anatomi Satu Baris Data dan Alur Pembersihan",
        svg,
        "Satu hari = satu baris: 45 atau 52 fitur masuk, 3 prediksi debit keluar, tanpa menyentuh masa depan.",
        "Slide ini memperlihatkan anatomi satu baris data pelatihan yang terpisah tegas oleh garis hari t: 45 fitur FS2 untuk CatBoost dan MLP atau 52 fitur FS3 untuk Ridge berada di sisi kiri garis kausal, sementara 3 target debit h+1 sampai h+3 berada di sisi kanan. Pembersihan melewati 5 stasiun ketat: reindex kalender penuh, target tidak pernah diimputasi, forward-fill fitur maksimal 2 hari, transformasi target log_Q dan log_rasio yang dikembalikan ke meter kubik per detik sebelum evaluasi, serta StandardScaler yang hanya di-fit pada data latih fold. Uji kebocoran otomatis dengan mengacak data masa depan menghasilkan selisih nol.",
    )


def build_slide3() -> str:
    svg = f"""
    <rect x="0" y="0" width="1600" height="900" fill="var(--card)"/>
    <rect x="0" y="0" width="1600" height="10" fill="var(--orange)"/>
    <text x="48" y="60" class="t-title">TAHAP 3 — ANATOMI TIGA MODEL DAN PROTOKOL VALIDASI</text>
    <text x="48" y="92" class="t-sub">Tiga keluarga model, satu protokol validasi bersarang yang tidak mengintip data uji</text>

    <!-- Panel 1: CatBoost (Bentuk Pohon Simetris) -->
    <rect x="48" y="122" width="484" height="398" rx="10" fill="var(--orange-bg)" stroke="var(--orange)" stroke-width="2.2"/>
    {badge(80, 156, "1", "--orange")}
    <text x="110" y="162" class="t-sec" fill="var(--orange)">CatBoost (EXP_part96)</text>
    <text x="68" y="194" class="t-lbl-sm">FS2 (45 fitur) | Target: log_Q | Tanpa scaler</text>
    <!-- Skema pohon oblivious kedalaman 4 -->
    <rect x="242" y="214" width="96" height="28" rx="4" fill="var(--orange)"/><text x="290" y="234" font-size="14" font-weight="700" fill="#FFFFFF" text-anchor="middle">Depth 1</text>
    <line x1="266" y1="242" x2="206" y2="264" stroke="var(--orange)" stroke-width="2"/>
    <line x1="314" y1="242" x2="374" y2="264" stroke="var(--orange)" stroke-width="2"/>
    <rect x="166" y="264" width="80" height="24" rx="4" fill="var(--card)" stroke="var(--orange)" stroke-width="1.8"/>
    <rect x="334" y="264" width="80" height="24" rx="4" fill="var(--card)" stroke="var(--orange)" stroke-width="1.8"/>
    <text x="290" y="314" font-size="16" font-weight="700" text-anchor="middle" fill="var(--orange)">Pohon Simetris (Oblivious) Depth = 4</text>
    <text x="68" y="352" class="t-lbl">• 3 model terpisah: Q(t+1), Q(t+2), Q(t+3)</text>
    <text x="82" y="380" class="t-lbl-sm">(direct multi-output, galat tidak merambat)</text>
    <text x="68" y="416" class="t-lbl">• iterations = 300 | lr = 0,04 | depth = 4</text>
    <text x="68" y="452" class="t-lbl">• Pencarian nested: 24 trial (A+B)</text>
    <text x="68" y="488" class="t-lbl-sm">Seed = 42 | Terseleksi dari &gt;190 kandidat</text>

    <!-- Panel 2: MLP 5-Seed (Bentuk Lapisan Neural) -->
    <rect x="558" y="122" width="484" height="398" rx="10" fill="var(--orange-bg)" stroke="var(--orange)" stroke-width="2.2"/>
    {badge(590, 156, "2", "--orange")}
    <text x="620" y="162" class="t-sec" fill="var(--orange)">MLP 5-Seed (EXP_part98)</text>
    <text x="578" y="194" class="t-lbl-sm">FS2 (45 fitur) | Target: log_rasio | Scaler in-fold</text>
    <!-- Skema 4 lapisan neural -->
    <rect x="590" y="220" width="76" height="86" rx="6" fill="var(--blue-bg)" stroke="var(--blue)" stroke-width="2"/><text x="628" y="268" font-size="16" font-weight="700" text-anchor="middle">In 45</text>
    <line x1="666" y1="263" x2="700" y2="263" stroke="var(--orange)" stroke-width="2.5"/>
    <rect x="700" y="220" width="84" height="86" rx="6" fill="var(--orange)"/><text x="742" y="256" font-size="15" font-weight="700" fill="#FFFFFF" text-anchor="middle">Lin(45,H)</text><text x="742" y="280" font-size="14" fill="#FFFFFF" text-anchor="middle">ReLU+Drop</text>
    <line x1="784" y1="263" x2="818" y2="263" stroke="var(--orange)" stroke-width="2.5"/>
    <rect x="818" y="220" width="84" height="86" rx="6" fill="var(--orange)"/><text x="860" y="256" font-size="15" font-weight="700" fill="#FFFFFF" text-anchor="middle">Lin(H,H)</text><text x="860" y="280" font-size="14" fill="#FFFFFF" text-anchor="middle">ReLU+Drop</text>
    <line x1="902" y1="263" x2="934" y2="263" stroke="var(--orange)" stroke-width="2.5"/>
    <rect x="934" y="220" width="78" height="86" rx="6" fill="var(--purple)"/><text x="973" y="258" font-size="16" font-weight="700" fill="#FFFFFF" text-anchor="middle">Out 3</text><text x="973" y="280" font-size="13" fill="#FFFFFF" text-anchor="middle">h+1..3</text>
    <text x="578" y="346" class="t-lbl">• Satu jaringan, 3 keluaran serentak</text>
    <text x="578" y="382" class="t-lbl">• A: H=32, lr 0,0015, dropout 0,15</text>
    <text x="578" y="418" class="t-lbl">• B: H=64, lr 0,0010, dropout 0,20</text>
    <text x="578" y="454" class="t-lbl-sm">AdamW, early stopping sabar 9</text>
    <text x="578" y="488" class="t-lbl-sm">Rata-rata 5 seed: 42, 123, 2024, 777, 999</text>

    <!-- Panel 3: Ridge Regression (Bentuk Garis Regresi) -->
    <rect x="1068" y="122" width="484" height="398" rx="10" fill="var(--orange-bg)" stroke="var(--orange)" stroke-width="2.2"/>
    {badge(1100, 156, "3", "--orange")}
    <text x="1130" y="162" class="t-sec" fill="var(--orange)">Ridge (EXP_part_FS3_01)</text>
    <text x="1088" y="194" class="t-lbl-sm">FS3 (52 fitur) | Target: log_rasio | Scaler in-fold</text>
    <!-- Skema garis regresi linear + penalti L2 -->
    <rect x="1116" y="218" width="388" height="88" rx="6" fill="var(--card)" stroke="var(--border)" stroke-width="1.5"/>
    <line x1="1146" y1="286" x2="1474" y2="234" stroke="var(--orange)" stroke-width="4"/>
    <circle cx="1180" cy="276" r="5" fill="var(--blue)"/><circle cx="1240" cy="278" r="5" fill="var(--blue)"/><circle cx="1310" cy="254" r="5" fill="var(--blue)"/><circle cx="1380" cy="258" r="5" fill="var(--blue)"/><circle cx="1445" cy="236" r="5" fill="var(--blue)"/>
    <text x="1310" y="298" font-size="15" font-weight="700" text-anchor="middle" fill="var(--orange)">min ||XW - Y||² + alpha ||W||²</text>
    <text x="1088" y="346" class="t-lbl">• 52 fitur terstandardisasi (FS3)</text>
    <text x="1088" y="382" class="t-lbl">• Penalti L2: alpha = 200</text>
    <text x="1088" y="418" class="t-lbl">• Solusi tertutup, deterministik</text>
    <text x="1088" y="454" class="t-lbl-sm">Waktu latih &lt; 1 detik; paling stabil</text>
    <text x="1088" y="488" class="t-lbl-sm">Pembanding linear resmi (32 trial A+B)</text>

    <!-- Gambar 3B: Protokol Validasi 4-Fold Rolling-Origin Tangga + Nested Split -->
    <rect x="48" y="544" width="1504" height="298" rx="10" fill="var(--box)" stroke="var(--border)" stroke-width="1.8"/>
    <text x="72" y="582" class="t-sec">Protokol 4-Fold Rolling-Origin CV (2013–2021, Total 1.441 Hari Uji) + Seleksi Bersarang</text>

    <!-- Tangga 4 Fold (kiri) -->
    <text x="72" y="622" class="t-lbl">Fold 1</text>
    <rect x="150" y="600" width="380" height="32" rx="4" fill="var(--blue)"/><text x="340" y="622" font-size="15" fill="#FFFFFF" font-weight="700" text-anchor="middle">Latih 2013-01-30..2017-09-27 (tanpa 2014)</text>
    <rect x="534" y="600" width="24" height="32" fill="var(--red)"/><text x="546" y="621" font-size="12" fill="#FFFFFF" font-weight="700" text-anchor="middle">3h</text>
    <rect x="562" y="600" width="142" height="32" rx="4" fill="var(--purple)"/><text x="633" y="622" font-size="15" fill="#FFFFFF" font-weight="700" text-anchor="middle">17/18 (345)</text>

    <text x="72" y="666" class="t-lbl">Fold 2</text>
    <rect x="150" y="644" width="460" height="32" rx="4" fill="var(--blue)"/>
    <rect x="614" y="644" width="24" height="32" fill="var(--red)"/>
    <rect x="642" y="644" width="146" height="32" rx="4" fill="var(--purple)"/><text x="715" y="666" font-size="15" fill="#FFFFFF" font-weight="700" text-anchor="middle">18/19 (365)</text>

    <text x="72" y="710" class="t-lbl">Fold 3</text>
    <rect x="150" y="688" width="540" height="32" rx="4" fill="var(--blue)"/>
    <rect x="694" y="688" width="24" height="32" fill="var(--red)"/>
    <rect x="722" y="688" width="146" height="32" rx="4" fill="var(--purple)"/><text x="795" y="710" font-size="15" fill="#FFFFFF" font-weight="700" text-anchor="middle">19/20 (366)</text>

    <text x="72" y="754" class="t-lbl">Fold 4</text>
    <rect x="150" y="732" width="620" height="32" rx="4" fill="var(--blue)"/>
    <rect x="774" y="732" width="24" height="32" fill="var(--red)"/>
    <rect x="802" y="732" width="146" height="32" rx="4" fill="var(--purple)"/><text x="875" y="754" font-size="15" fill="#FFFFFF" font-weight="700" text-anchor="middle">20/21 (365)</text>

    <text x="150" y="794" class="t-lbl-sm">Biru = Latih | Merah = Gap 3 hari | Ungu = Validasi Luar (tidak pernah dipakai memilih)</text>

    <!-- Pembongkaran 1 Fold Nested (kanan) -->
    <rect x="984" y="598" width="542" height="220" rx="8" fill="var(--card)" stroke="var(--teal)" stroke-width="2.2"/>
    <text x="1008" y="630" class="t-lbl" fill="var(--teal)">Pembongkaran 1 Fold (Seleksi Bersarang)</text>
    <rect x="1008" y="648" width="320" height="38" rx="5" fill="var(--teal)"/><text x="1168" y="673" font-size="17" font-weight="700" fill="#FFFFFF" text-anchor="middle">82% Inner-Train</text>
    <rect x="1334" y="648" width="32" height="38" fill="var(--red)"/><text x="1350" y="672" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">3h</text>
    <rect x="1372" y="648" width="130" height="38" rx="5" fill="var(--orange)"/><text x="1437" y="673" font-size="16" font-weight="700" fill="#FFFFFF" text-anchor="middle">18% Inner-Val</text>
    <text x="1008" y="718" class="t-lbl-sm">1. Pilih hiperparameter hanya di Inner-Val</text>
    <text x="1008" y="746" class="t-lbl-sm">2. Latih ulang pemenang → prediksi Validasi Luar</text>
    <!-- Ikon Perisai -->
    <path d="M1022,764 L1038,770 L1038,786 C1038,796 1022,804 1022,804 C1022,804 1006,796 1006,786 L1006,770 Z" fill="var(--teal)"/>
    <text x="1050" y="790" font-size="17" font-weight="700" fill="var(--teal)">Seleksi bersarang; validasi luar tidak pernah dipakai memilih</text>

    <text x="48" y="878" class="t-foot">{FOOTER_TEXT}</text>
    """
    return wrap_html(
        "Tahap 3 — Anatomi Tiga Model dan Protokol Validasi",
        svg,
        "Tiga keluarga model, satu protokol validasi yang tidak mengintip data uji.",
        "Tiga keluarga model diuji secara setara: CatBoost dengan pohon simetris kedalaman 4 yang membangun tiga model terpisah untuk h+1, h+2, dan h+3 agar galat tidak merambat; MLP lima seed yang memprediksi ketiga horizon serentak dalam satu jaringan saraf; serta Ridge Regression dengan 52 fitur FS3 dan penalti L2 alpha 200 yang paling stabil dan deterministik. Seluruh model dievaluasi pada tangga 4-fold rolling-origin CV sepanjang 1.441 hari uji dengan jeda 3 hari, dan pemilihan hiperparameter dikunci di dalam split bersarang 82 banding 18 sehingga validasi luar tidak pernah disentuh saat seleksi.",
    )


def build_slide4() -> str:
    # Helper plot coordinates for 4A left (x: 110..470, y: 185..455) and right (x: 560..920, y: 185..455)
    # y range: 0.35 -> 455, 0.95 -> 185 (scale = 270 / 0.60 = 450 px per 1.0 NSE)
    def py(nse: float) -> float:
        return 455.0 - (nse - 0.35) * 450.0

    def plot_panel(x0: float, series_dict: dict, pers_h1: float, title: str, is_b: bool) -> str:
        xs = [x0 + 60, x0 + 185, x0 + 310]
        parts = [f'<rect x="{x0}" y="138" width="380" height="352" rx="8" fill="var(--card)" stroke="{"var(--red)" if is_b else "var(--purple)"}" stroke-width="2"/>']
        parts.append(f'<text x="{x0+190}" y="168" font-size="19" font-weight="800" fill="{"var(--red)" if is_b else "var(--purple)"}" text-anchor="middle">{title}</text>')
        # Horizontal gridlines 0.4, 0.6, 0.8, 0.9
        for g in (0.4, 0.6, 0.8, 0.9):
            yg = py(g)
            dash = 'stroke-dasharray="6,4"' if g == 0.9 else ""
            col = "var(--red)" if g == 0.9 else "var(--grid)"
            parts.append(f'<line x1="{x0+42}" y1="{yg:.1f}" x2="{x0+358}" y2="{yg:.1f}" stroke="{col}" stroke-width="{"1.8" if g==0.9 else "1"}" {dash}/>')
            parts.append(f'<text x="{x0+36}" y="{yg+5:.1f}" font-size="14" text-anchor="end" fill="var(--muted)">{g:.1f}</text>')
        # X axis labels
        for xi, hl in zip(xs, ["h+1", "h+2", "h+3"]):
            parts.append(f'<text x="{xi}" y="478" font-size="17" font-weight="700" text-anchor="middle">{hl}</text>')
        # Persistence point ONLY at h+1
        yp = py(pers_h1)
        parts.append(f'<line x1="{xs[0]-22}" y1="{yp:.1f}" x2="{xs[0]+22}" y2="{yp:.1f}" stroke="var(--ink)" stroke-width="3" stroke-dasharray="5,3"/>')
        parts.append(f'<text x="{xs[0]+26}" y="{yp+5:.1f}" font-size="14" font-weight="700" fill="var(--muted)">Pers. 0,7636</text>')
        # 3 model lines with ddof=1 error bars
        offsets = {"CatBoost": (-10, "var(--orange)"), "MLP": (0, "var(--purple)"), "Ridge": (10, "var(--teal)")}
        for name, (vals, sds) in series_dict.items():
            dx, col = offsets[name]
            pts = " ".join(f"{xi+dx:.1f},{py(v):.1f}" for xi, v in zip(xs, vals))
            parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="3"/>')
            for xi, v, sd in zip(xs, vals, sds):
                yc, ylo, yhi = py(v), py(max(0.35, v - sd)), py(min(0.95, v + sd))
                parts.append(f'<line x1="{xi+dx}" y1="{yhi:.1f}" x2="{xi+dx}" y2="{ylo:.1f}" stroke="{col}" stroke-width="2" opacity="0.75"/>')
                parts.append(f'<circle cx="{xi+dx}" cy="{yc:.1f}" r="5.5" fill="{col}"/>')
        return "\n".join(parts)

    panel_a = plot_panel(48, {
        "CatBoost": ([0.8060, 0.6468, 0.5245], [0.0738, 0.1109, 0.1524]),
        "MLP": ([0.7979, 0.6397, 0.5269], [0.0848, 0.1188, 0.1410]),
        "Ridge": ([0.7941, 0.6301, 0.5138], [0.0843, 0.1267, 0.1526]),
    }, 0.7636, "Skenario A (Prakiraan Murni, 4-Fold)", False)

    panel_b = plot_panel(446, {
        "CatBoost": ([0.8480, 0.6773, 0.5474], [0.0527, 0.0924, 0.1403]),
        "MLP": ([0.8554, 0.6795, 0.5505], [0.0500, 0.1048, 0.1391]),
        "Ridge": ([0.8556, 0.6731, 0.5427], [0.0478, 0.1106, 0.1494]),
    }, 0.7636, "Skenario B (NOWCAST, 4-Fold)", True)

    svg = f"""
    <rect x="0" y="0" width="1600" height="900" fill="var(--card)"/>
    <rect x="0" y="0" width="1600" height="10" fill="var(--purple)"/>
    <text x="48" y="60" class="t-title">TAHAP 4 — ANATOMI HASIL: NSE PER HORIZON SAMPAI BATAS DATA</text>
    <text x="48" y="92" class="t-sub">Akurasi turun dengan horizon, tiga model nyaris setara, dan batasnya ada pada informasi data</text>

    <!-- Legenda kecil di atas grafik 4A -->
    <circle cx="64" cy="122" r="6" fill="var(--orange)"/><text x="78" y="128" font-size="16" font-weight="700">CatBoost</text>
    <circle cx="194" cy="122" r="6" fill="var(--purple)"/><text x="208" y="128" font-size="16" font-weight="700">MLP 5-Seed</text>
    <circle cx="348" cy="122" r="6" fill="var(--teal)"/><text x="362" y="128" font-size="16" font-weight="700">Ridge FS3</text>
    <text x="480" y="128" font-size="16" fill="var(--muted)">Batang = SD antar-fold (ddof=1) | Garis merah = ambang 0,90</text>

    {panel_a}
    {panel_b}

    <!-- 3 Label Bernomor untuk Gambar 4A (bawah kiri) -->
    <rect x="48" y="506" width="778" height="334" rx="10" fill="var(--purple-bg)" stroke="var(--purple)" stroke-width="2"/>
    <text x="72" y="540" class="t-sec" fill="var(--purple)">Anatomi Kurva NSE per Horizon (Rata-rata 4-Fold, ddof=1)</text>
    {badge(86, 582, "1", "--purple")}
    <text x="116" y="580" class="t-lbl">Penurunan konsisten terhadap horizon</text>
    <text x="116" y="606" class="t-lbl-sm">0,80–0,86 (h+1) → 0,63–0,68 (h+2) → 0,51–0,55 (h+3)</text>

    {badge(86, 660, "2", "--purple")}
    <text x="116" y="658" class="t-lbl">Batang kesalahan (SD) saling tumpang tindih</text>
    <text x="116" y="684" class="t-lbl-sm">Selisih antarmodel &lt; SD: tidak ada pemenang tunggal yang terbukti</text>

    {badge(86, 738, "3", "--purple")}
    <text x="116" y="736" class="t-lbl">Penyebab penurunan (hipotesis fisik)</text>
    <text x="116" y="762" class="t-lbl-sm">Diduga karena respons DAS cepat dan tanpa prakiraan hujan (NWP)</text>
    <text x="116" y="792" class="t-lbl-sm">Persistence hanya diplot di h+1 (0,7636 4-fold; OOF 0,8237)</text>

    <!-- Gambar 4B (kanan atas): Keunggulan h+1 OOF Gabungan vs Persistence -->
    <rect x="854" y="138" width="698" height="352" rx="10" fill="var(--box)" stroke="var(--purple)" stroke-width="2"/>
    <text x="878" y="172" class="t-sec" fill="var(--purple)">Anatomi Keunggulan vs Persistence (h+1, OOF Gabungan)</text>
    <text x="878" y="210" class="t-lbl" fill="var(--blue)">Skenario A (Prakiraan Murni) — Persistence OOF = 0,8237</text>
    <text x="894" y="240" class="t-lbl-sm">• CatBoost: 0,8475 (dNSE +0,0239 [+0,0065; +0,0478])</text>
    <text x="894" y="268" class="t-lbl-sm">• Ridge FS3: 0,8405 (dNSE +0,0169 [+0,0019; +0,0376])</text>
    <text x="894" y="296" class="t-lbl-sm">• MLP FS2: 0,8443 | Ensemble NNLS beku: 0,8491</text>

    <text x="878" y="340" class="t-lbl" fill="var(--red)">Skenario B (NOWCAST) — Persistence OOF = 0,8237</text>
    <text x="894" y="370" class="t-lbl-sm">• Ridge FS3: 0,8842 (dNSE +0,0606 [+0,0373; +0,0959])</text>
    <text x="894" y="398" class="t-lbl-sm">• MLP FS2: 0,8858 | CatBoost: 0,8798 | Ens. NNLS: 0,8856</text>

    <rect x="878" y="422" width="650" height="54" rx="6" fill="var(--card)" stroke="var(--purple)" stroke-width="1.5"/>
    <text x="894" y="446" font-size="16" font-weight="700" fill="var(--purple)">Ensemble NNLS: selisih terhadap MLP tidak nyata (CI melintasi nol)</text>
    <text x="894" y="468" font-size="16" fill="var(--muted)">Interval Conformal 90%: cakupan aktual 90,24% (A), 90,15% (B)</text>

    <!-- Gambar 4C (kanan bawah): Batas Informasi & 4 Data Belum Tersedia -->
    <rect x="854" y="506" width="698" height="334" rx="10" fill="var(--red-bg)" stroke="var(--red)" stroke-width="2.2"/>
    <text x="878" y="542" class="t-sec" fill="var(--red)">Batas Informasi: Target NSE 0,90 TIDAK Tercapai</text>

    <!-- Bar perbandingan visual ke 0.90 -->
    <text x="878" y="582" class="t-lbl">A (OOF maks)</text>
    <rect x="1030" y="560" width="380" height="30" rx="4" fill="var(--blue)"/><text x="1420" y="582" class="t-lbl" fill="var(--blue)">0,8491</text>
    <text x="878" y="624" class="t-lbl">B Nowcast</text>
    <rect x="1030" y="602" width="445" height="30" rx="4" fill="var(--purple)"/><text x="1484" y="624" class="t-lbl" fill="var(--purple)">0,8856</text>
    <line x1="1478" y1="552" x2="1478" y2="646" stroke="var(--red)" stroke-width="3.5" stroke-dasharray="7,4"/>
    <text x="1478" y="666" font-size="16" font-weight="800" fill="var(--red)" text-anchor="middle">Ambang 0,90</text>

    <text x="878" y="704" class="t-lbl" fill="var(--red)">4 Data Dibutuhkan untuk Melampaui Batas (data ini belum tersedia):</text>
    <text x="894" y="734" class="t-lbl-sm">1. Pembacaan sub-harian BWS 07/12/18 WIB</text>
    <text x="894" y="762" class="t-lbl-sm">2. Pos duga air (debit) hulu / anak sungai</text>
    <text x="894" y="790" class="t-lbl-sm">3. Pos hujan telemetri / radar cuaca resolusi tinggi</text>
    <text x="894" y="818" class="t-lbl-sm">4. Prakiraan hujan numerik (NWP) untuk horizon &gt; 1 hari</text>

    <text x="48" y="878" class="t-foot">{FOOTER_TEXT}</text>
    """
    return wrap_html(
        "Tahap 4 — Anatomi Hasil: Dari NSE per Horizon Sampai Batas Data",
        svg,
        "Akurasi turun dengan horizon, tiga model nyaris setara, dan batasnya ada pada informasi data.",
        "Grafik kiri memperlihatkan NSE rata-rata 4-fold turun dari sekitar 0,80 sampai 0,86 pada h+1 menjadi 0,51 sampai 0,55 pada h+3, dengan batang kesalahan SD antar-fold yang saling tumpang tindih sehingga tidak ada satu model tunggal yang terbukti paling unggul. Pada h+1 OOF gabungan, seluruh model melampaui persistence secara nyata dan interval Conformal 90 persen terkalibrasi tepat di sekitar 90 persen. Namun ambang 0,90 tidak tercapai baik di Skenario A maupun nowcast B; melampaui batas ini membutuhkan empat sumber data baru yang saat ini belum tersedia, termasuk pembacaan sub-harian 07/12/18 dan prakiraan hujan NWP.",
    )


def main() -> None:
    files = [
        ("tahap1_anatomi_data.html", build_slide1()),
        ("tahap2_anatomi_preprocessing.html", build_slide2()),
        ("tahap3_anatomi_modeling.html", build_slide3()),
        ("tahap4_anatomi_hasil.html", build_slide4()),
    ]
    for fn, content in files:
        p = OUT_DIR / fn
        p.write_text(content, encoding="utf-8")
        print(f"  [OK] {p} ({p.stat().st_size:,} B)")
    print(f"=== 4 SLIDE ANATOMI 16:9 SELESAI -> {OUT_DIR} ===")


if __name__ == "__main__":
    main()

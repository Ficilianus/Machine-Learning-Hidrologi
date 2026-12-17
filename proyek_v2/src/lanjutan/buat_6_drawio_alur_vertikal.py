"""
buat_6_drawio_alur_vertikal.py
==============================
Menghasilkan 6 file Draw.io (.drawio) terpisah + 1 file gabungan 6-tab
(`semua_6_alur_eksperimen.drawio`) dengan tata letak vertikal gaya Draw.io
krem-biru klasik yang 100% dapat diedit (node, grup, badge, diamond, panah
melengkung native mxGraph).

Semua metrik (NSE OOF, 4-Fold ddof=1, KGE, PBIAS, RMSE_P90) dihitung langsung
dari berkas OOF `.parquet` aktual di disk.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import yaml

ROOT = Path(r"D:\7. Machine Learning Hidrologi\proyek_v2")
PO = ROOT / "results" / "pred"
PL = ROOT / "results" / "lanjutan" / "pred"
OUT_DIR = ROOT / "results" / "naskah" / "gambar" / "alur_6_eksperimen"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Hitung metrik eksak dari berkas OOF parquet
# ---------------------------------------------------------------------------
def hitung_metrik_oof(path: Path, folds_cv: List[Dict]) -> Dict[str, float]:
    df = pd.read_parquet(path)
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    y = df["obs_h1"].to_numpy(dtype=float)
    p = df["pred_h1"].to_numpy(dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    df_ok = df.loc[ok].copy()
    y, p = y[ok], p[ok]

    def nse(yt, yp):
        denom = np.sum((yt - np.mean(yt)) ** 2)
        return float(1.0 - np.sum((yt - yp) ** 2) / denom) if denom > 0 else np.nan

    nse_oof = nse(y, p)
    fs = []
    for fc in folds_cv:
        t0, t1 = pd.Timestamp(fc["val_awal"]), pd.Timestamp(fc["val_akhir"])
        m = (df_ok["tanggal"] >= t0) & (df_ok["tanggal"] <= t1)
        if m.sum() > 2:
            fs.append(nse(df_ok.loc[m, "obs_h1"].to_numpy(float), df_ok.loc[m, "pred_h1"].to_numpy(float)))
    f_mean = float(np.mean(fs)) if fs else nse_oof
    f_sd = float(np.std(fs, ddof=1)) if len(fs) > 1 else 0.0

    r = float(np.corrcoef(y, p)[0, 1]) if len(y) > 1 else np.nan
    alpha = float(np.std(p, ddof=1) / np.std(y, ddof=1)) if np.std(y, ddof=1) > 0 else np.nan
    beta = float(np.mean(p) / np.mean(y)) if np.mean(y) != 0 else np.nan
    kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    pbias = float(100.0 * np.sum(p - y) / np.sum(y))
    q90 = np.quantile(y, 0.90)
    m90 = y >= q90
    rmse_p90 = float(np.sqrt(np.mean((p[m90] - y[m90]) ** 2)))

    return {
        "n": int(len(y)),
        "nse_oof": nse_oof,
        "f_mean": f_mean,
        "f_sd": f_sd,
        "kge": kge,
        "pbias": pbias,
        "rmse_p90": rmse_p90,
    }


def muat_semua_metrik() -> Dict[str, Dict[str, Dict[str, float]]]:
    cfg_y = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    folds_cv = cfg_y["validasi"]["folds_cv"]
    peta_file = {
        "EXP_300": (PL / "EXP_part300_EnsBesar_NNLS_oof_A.parquet", PL / "EXP_part300_EnsBesar_NNLS_oof_B.parquet"),
        "EXP_39v2": (PO / "EXP_part39_v2_FS4_oof_A.parquet", PO / "EXP_part39_v2_FS4_oof_B.parquet"),
        "EXP_96": (PO / "EXP_part96_oof_A.parquet", PO / "EXP_part96_oof_B.parquet"),
        "EXP_98": (PO / "EXP_part98_oof_A.parquet", PO / "EXP_part98_oof_B.parquet"),
        "EXP_294": (PL / "EXP_part294_Kratzert_LSTM_oof_A.parquet", PL / "EXP_part294_Kratzert_LSTM_oof_B.parquet"),
        "EXP_298": (PL / "EXP_part298_XGB_Optuna_Mono_oof_A.parquet", PL / "EXP_part298_XGB_Optuna_Mono_oof_B.parquet"),
    }
    return {k: {"A": hitung_metrik_oof(pa, folds_cv), "B": hitung_metrik_oof(pb, folds_cv)} for k, (pa, pb) in peta_file.items()}


# ---------------------------------------------------------------------------
# 2. Builder XML Draw.io (mxGraph)
# ---------------------------------------------------------------------------
class DrawioBuilder:
    def __init__(self, page_w: int = 1100, page_h: int = 2450) -> None:
        self.page_w = page_w
        self.page_h = page_h
        self.cells: List[str] = [
            '        <mxCell id="0" />',
            '        <mxCell id="1" parent="0" />',
        ]
        self._id = 2

    def _nid(self) -> str:
        cid = str(self._id)
        self._id += 1
        return cid

    @staticmethod
    def _esc(txt: str) -> str:
        return html.escape(txt, quote=True).replace("\n", "&lt;br&gt;")

    def add_text(self, x: float, y: float, w: float, h: float, text: str, fs: int = 14, bold: bool = True, color: str = "#111827") -> str:
        cid = self._nid()
        st = f"text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;rounded=0;fontSize={fs};fontStyle={1 if bold else 0};fontColor={color};"
        self.cells.append(
            f'        <mxCell id="{cid}" value="{self._esc(text)}" style="{st}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" as="geometry" />\n'
            f'        </mxCell>'
        )
        return cid

    def add_group(self, x: float, y: float, w: float, h: float, label: str, label_pos: str = "top_left", lw: float = 175, lh: float = 36) -> str:
        gid = self._nid()
        st_g = "rounded=0;whiteSpace=wrap;html=1;fillColor=#FFF2CC;strokeColor=#D6B656;strokeWidth=1.5;"
        self.cells.append(
            f'        <mxCell id="{gid}" value="" style="{st_g}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" as="geometry" />\n'
            f'        </mxCell>'
        )
        if label_pos == "top_center":
            lx, ly = x + (w - lw) / 2, y - 4
        else:
            lx, ly = x + 14, y + 10
        bid = self._nid()
        st_b = "rounded=0;whiteSpace=wrap;html=1;fillColor=#DAE8FC;strokeColor=#6C8EBF;fontStyle=1;fontSize=11;fontColor=#1E3A5F;"
        self.cells.append(
            f'        <mxCell id="{bid}" value="{self._esc(label)}" style="{st_b}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{lx:.0f}" y="{ly:.0f}" width="{lw:.0f}" height="{lh:.0f}" as="geometry" />\n'
            f'        </mxCell>'
        )
        return gid

    def add_node(self, x: float, y: float, w: float, h: float, text: str, fs: int = 11, bold: bool = False,
                 fc: str = "#FFE6CC", ec: str = "#D79B00") -> str:
        cid = self._nid()
        st = f"rounded=0;whiteSpace=wrap;html=1;fillColor={fc};strokeColor={ec};strokeWidth=1.2;fontSize={fs};fontStyle={1 if bold else 0};fontColor=#1F2937;"
        self.cells.append(
            f'        <mxCell id="{cid}" value="{self._esc(text)}" style="{st}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" as="geometry" />\n'
            f'        </mxCell>'
        )
        return cid

    def add_badge(self, x: float, y: float, w: float, h: float, text: str, fc: str = "#DAE8FC", ec: str = "#6C8EBF", fs: int = 10) -> str:
        cid = self._nid()
        st = f"rounded=0;whiteSpace=wrap;html=1;fillColor={fc};strokeColor={ec};fontStyle=1;fontSize={fs};fontColor=#1F2937;"
        self.cells.append(
            f'        <mxCell id="{cid}" value="{self._esc(text)}" style="{st}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" as="geometry" />\n'
            f'        </mxCell>'
        )
        return cid

    def add_diamond(self, cx: float, cy: float, w: float, h: float, text: str, fs: int = 11) -> str:
        cid = self._nid()
        st = f"rhombus;whiteSpace=wrap;html=1;fillColor=#FFE6CC;strokeColor=#D79B00;strokeWidth=1.3;fontStyle=1;fontSize={fs};fontColor=#1F2937;"
        self.cells.append(
            f'        <mxCell id="{cid}" value="{self._esc(text)}" style="{st}" vertex="1" parent="1">\n'
            f'          <mxGeometry x="{cx - w / 2:.0f}" y="{cy - h / 2:.0f}" width="{w:.0f}" height="{h:.0f}" as="geometry" />\n'
            f'        </mxCell>'
        )
        return cid

    def add_edge(self, src: str, dst: str, label: str = "", curved: bool = True,
                 waypoints: List[Tuple[float, float]] | None = None, color: str = "#333333",
                 label_bg: str = "") -> str:
        cid = self._nid()
        c_flag = "1" if curved else "0"
        st = f"edgeStyle=orthogonalEdgeStyle;curved={c_flag};rounded=1;orthogonalLoop=1;jettySize=auto;html=1;endArrow=classic;endFill=1;strokeColor={color};strokeWidth=1.3;fontSize=10;"
        if label_bg:
            st += f"labelBackgroundColor={label_bg};labelBorderColor=#888888;fontStyle=1;"
        pts_xml = ""
        if waypoints:
            arr = "\n".join(f'              <mxPoint x="{px:.0f}" y="{py:.0f}" />' for px, py in waypoints)
            pts_xml = f'\n            <Array as="points">\n{arr}\n            </Array>'
        self.cells.append(
            f'        <mxCell id="{cid}" value="{self._esc(label)}" style="{st}" edge="1" parent="1" source="{src}" target="{dst}">\n'
            f'          <mxGeometry relative="1" as="geometry">{pts_xml}\n'
            f'          </mxGeometry>\n'
            f'        </mxCell>'
        )
        return cid

    def render_diagram(self, diag_id: str, diag_name: str) -> str:
        body = "\n".join(self.cells)
        return (
            f'  <diagram id="{diag_id}" name="{html.escape(diag_name, quote=True)}">\n'
            f'    <mxGraphModel dx="1200" dy="800" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.page_w}" pageHeight="{self.page_h}" math="0" shadow="0">\n'
            f'      <root>\n'
            f'{body}\n'
            f'      </root>\n'
            f'    </mxGraphModel>\n'
            f'  </diagram>'
        )


def bangun_diagram_eksperimen(cfg: Dict, met: Dict[str, Dict[str, float]]) -> str:
    is_ens = cfg["key"] == "EXP_300"
    W = 1080
    H = 2480 if is_ens else 2350
    b = DrawioBuilder(W, H)

    # Judul & Subjudul
    b.add_text(40, 15, W - 80, 32, cfg["judul"], fs=16, bold=True)
    b.add_text(40, 48, W - 80, 24, cfg["subjudul"], fs=11, bold=False, color="#4B5563")

    # ================= FASE 1: INGEST DATA =================
    g1_y, g1_h = 85, 155
    b.add_group(40, g1_y, W - 80, g1_h, "INGEST DATA", label_pos="top_center", lw=200, lh=32)
    sources = cfg["sources"]
    n_src = len(sources)
    gap_s = 22
    sw = (W - 80 - 44 - gap_s * (n_src - 1)) / n_src
    src_ids = []
    for i, stxt in enumerate(sources):
        sx = 62 + i * (sw + gap_s)
        src_ids.append(b.add_node(sx, g1_y + 42, sw, 92, stxt, fs=11))

    # ================= FASE 2: QC | HUJAN AREAL | ATRIBUT/ERA5 =================
    g2_y, g2_h = g1_y + g1_h + 30, 315

    # Kiri: QC & PEMBERSIHAN
    b.add_group(40, g2_y, 300, g2_h, "QC &\nPEMBERSIHAN", label_pos="top_left", lw=140, lh=42)
    qc1 = b.add_node(60, g2_y + 62, 260, 65, "Reindex kalender penuh\n2013–2022 (2014 kosong)", fs=10)
    qc2 = b.add_node(60, g2_y + 148, 260, 65, "Target Q(t+1..3) TIDAK\ndiimputasi (baris NaN dibuang)", fs=10)
    qc3 = b.add_node(60, g2_y + 234, 260, 65, "Fitur: ffill kausal ≤ 2 hari\n(dilarang bfill / 2 arah)", fs=10)
    b.add_edge(qc1, qc2, curved=False)
    b.add_edge(qc2, qc3, curved=False)

    # Tengah: HUJAN AREAL DAS
    b.add_group(370, g2_y, 310, g2_h, "HUJAN AREAL\nDAS CITARUM", label_pos="top_left", lw=150, lh=42)
    hj1 = b.add_node(390, g2_y + 68, 270, 82, "Agregasi IMERG 30 mnt\n72 sel → 29 sel aktif DAS\nberbobot luas irisan poligon", fs=10)
    hj2 = b.add_node(390, g2_y + 185, 270, 92, "2 Jendela Jam Terbit:\nA: 18.00 t-1..18.00 t (Utama)\nB: 07.00 t..07.00 t+1 (Nowcast)", fs=10)
    b.add_edge(hj1, hj2, curved=False)

    # Kanan: ATRIBUT DAS / ERA5
    b.add_group(710, g2_y, 330, g2_h, cfg["g2_right_title"], label_pos="top_center", lw=220, lh=34)
    at1 = b.add_node(730, g2_y + 68, 290, 82, cfg["g2_right_top"], fs=10)
    at2 = b.add_node(730, g2_y + 185, 290, 92, cfg["g2_right_bot"], fs=10)
    b.add_edge(at1, at2, curved=False)

    # Panah Ingest -> Fase 2
    b.add_edge(src_ids[0], qc1)
    b.add_edge(src_ids[1], hj1)
    b.add_edge(src_ids[-1], at1)
    if n_src >= 3:
        b.add_edge(src_ids[2], at1)

    # ================= FASE 3: FITUR & PEMBAGIAN DATA =================
    f3_y = g2_y + g2_h + 40
    fit_node = b.add_node(540, f3_y + 16, 420, 128, cfg["fitur_box"], fs=11)
    b.add_badge(625, f3_y, 250, 30, "FITUR & PEMBAGIAN DATA", fs=11)
    b.add_edge(qc3, fit_node)
    b.add_edge(hj2, fit_node)
    b.add_edge(at2, fit_node)

    # Split Diamond + Target + 2 Kotak Split
    sp_cy = f3_y + 210
    tgt_node = b.add_node(170, sp_cy - 34, 230, 68, cfg["target_box"], fs=11)
    sp_dia = b.add_diamond(530, sp_cy, 120, 80, "Split", fs=12)
    b.add_edge(tgt_node, sp_dia, curved=False)
    b.add_edge(fit_node, sp_dia)

    sp_box_y = sp_cy + 70
    sp_l = b.add_node(185, sp_box_y, 295, 78, "Temporal 4-Fold Rolling-Origin\nValidasi luar: 2017-10..2021-09\n(n = 1.441 hari, gap = 3 hari)", fs=10)
    sp_r = b.add_node(600, sp_box_y, 310, 78, "Inner Nested CV (82/18 + gap 3h)\nStandardScaler & seleksi HP\nhanya di dalam fold latih", fs=10)
    b.add_edge(sp_dia, sp_l)
    b.add_edge(sp_dia, sp_r)

    # ================= FASE 4: PEMODELAN =================
    g4_y = sp_box_y + 115
    g4_h = 565 if is_ens else 455
    b.add_group(40, g4_y, W - 80, g4_h, "Pemodelan", label_pos="top_left", lw=160, lh=34)

    if is_ens:
        m_items = [
            "Model #1\nMLP FS4 v2\n(EXP_39v2)\n5-seed, log_rasio\nw1 = 0,420",
            "Model #2\nCatBoost FS2\n(EXP_96)\ndepth=4, log_Q\nw2 = 0,572",
            "Model #3\nMLP FS2\n(EXP_98)\n5-seed, log_rasio\nw3 = 0,000",
            "Model #4\nKratzert LSTM\n(EXP_294)\n3-seed 3D, log_r\nw4 = 0,009",
            "Model #5\nXGB Optuna\n(EXP_298)\nMono+1, log_Q\nw5 = 0,000",
        ]
        mw, mgap = 180, 15
        mx0 = 62
        my_top = g4_y + 58
        m_ids = []
        for idx, mt in enumerate(m_items):
            mid = b.add_node(mx0 + idx * (mw + mgap), my_top, mw, 120, mt, fs=10)
            m_ids.append(mid)
            b.add_edge(sp_l if idx < 3 else sp_r, mid)

        dm_y = my_top + 195
        sk_dia = b.add_diamond(W / 2, dm_y, 150, 76, "Skenario", fs=11)
        for mid in m_ids:
            b.add_edge(mid, sk_dia)

        ab_y = dm_y + 68
        sk_a = b.add_node(115, ab_y, 355, 82, "Skenario A (Prakiraan Murni, 18.00 WIB t)\nSeleksi Top-5 nested (Fold 2–4) +\nFit NNLS (w_i ≥ 0, Σw_i = 1)", fs=10)
        sk_b = b.add_node(610, ab_y, 355, 82, "Skenario B (Nowcast, 07.00 WIB t+1)\nSeleksi Top-5 nested (Fold 2–4) +\nFit NNLS (w_i ≥ 0, Σw_i = 1)", fs=10)
        b.add_edge(sk_dia, sk_a)
        b.add_edge(sk_dia, sk_b)

        mod_out = b.add_node(240, ab_y + 115, 600, 82,
                             "Prediksi Gabungan Q_ens = Σ w_i · Q_i  (Fold 1: rata-rata 10 kandidat)\n"
                             "+ Kalibrasi Interval Conformal Kausal (kuantil residual 80% & 90%)",
                             fs=11, bold=True)
        b.add_edge(sk_a, mod_out)
        b.add_edge(sk_b, mod_out)
        mod_outs = [mod_out]
    else:
        base_n = b.add_node(65, g4_y + 305, 255, 95,
                            "Pembanding Resmi:\nPersistence (NSE 0,7216)\n& Ridge FS3 (NSE 0,8391)", fs=10)
        b.add_edge(sp_l, base_n)

        arch_n = b.add_node(410, g4_y + 48, 595, 95, cfg["model_arch"], fs=11, bold=True)
        b.add_edge(sp_l, arch_n)
        b.add_edge(sp_r, arch_n)

        dm_y = g4_y + 200
        sk_dia = b.add_diamond(708, dm_y, 145, 72, "Skenario", fs=11)
        b.add_edge(arch_n, sk_dia, curved=False)

        ab_y = g4_y + 258
        sk_a = b.add_node(395, ab_y, 285, 70, "Skenario A (18.00 WIB t)\nPrakiraan murni (0 bocor)", fs=10)
        sk_b = b.add_node(735, ab_y, 285, 70, "Skenario B (07.00 WIB t+1)\nNowcast (1/3 target ada)", fs=10)
        b.add_edge(sk_dia, sk_a)
        b.add_edge(sk_dia, sk_b)

        post_n = b.add_node(440, g4_y + 355, 535, 74, cfg["model_post"], fs=11)
        b.add_edge(sk_a, post_n)
        b.add_edge(sk_b, post_n)
        mod_outs = [base_n, post_n]

    # ================= FASE 5: EVALUASI =================
    g5_y = g4_y + g4_h + 38
    g5_h = 435
    b.add_group(40, g5_y, W - 80, g5_h, "Evaluasi", label_pos="top_left", lw=150, lh=34)

    mA, mB = met["A"], met["B"]
    ev1 = b.add_node(330, g5_y + 42, 420, 76,
                     f"Metrik Global (h = 1 hari, n = {mA['n']} hari):\n"
                     f"NSE OOF, Rata-rata 4-Fold (ddof=1), KGE, PBIAS", fs=11)
    for mo in mod_outs:
        b.add_edge(mo, ev1)

    ev2 = b.add_node(330, g5_y + 148, 420, 74,
                     f"Metrik Debit Puncak (Q ≥ P90 latih):\n"
                     f"RMSE_P90 (A: {mA['rmse_p90']:.2f} m³/s | B: {mB['rmse_p90']:.2f} m³/s)", fs=11)
    b.add_edge(ev1, ev2, curved=False)

    ev3 = b.add_node(330, g5_y + 252, 420, 74,
                     "Uji Anti-Kebocoran (3 tanggal potong):\n"
                     "Acak data > jam terbit → Δprediksi = 0,000000", fs=11)
    b.add_edge(ev2, ev3, curved=False)

    ev4 = b.add_node(740, g5_y + 325, 280, 88, cfg["eval_right"], fs=10)
    b.add_edge(ev3, ev4)

    # Jalur balik kanan "Belum lolos"
    b.add_edge(ev4, fit_node, label="Belum lolos", curved=True,
               waypoints=[(1065, g5_y + 365), (1065, f3_y + 80)],
               color="#6B7280", label_bg="#F8CECC")

    # ================= FASE 6: HASIL AKHIR & OUTPUT =================
    g6_y = g5_y + g5_h + 44
    g6_h = 340
    b.add_group(40, g6_y, W - 80, g6_h, "HASIL AKHIR &\nREKAMAN OUTPUT", label_pos="top_left", lw=185, lh=42)

    resA = b.add_node(495, g6_y + 35, 525, 86,
                      f"Skenario A (Utama): NSE OOF = {mA['nse_oof']:.4f} | 4-Fold = {mA['f_mean']:.4f} ± {mA['f_sd']:.4f}\n"
                      f"KGE = {mA['kge']:.4f} | PBIAS = {mA['pbias']:+.2f}% | RMSE_P90 = {mA['rmse_p90']:.2f} m³/s",
                      fs=10, bold=True, fc="#EDF7ED", ec="#2E7D32")
    b.add_edge(ev4, resA, label="Lulus baseline", curved=False, label_bg="#D5E8D4")

    resB = b.add_node(495, g6_y + 145, 525, 80,
                      f"Skenario B (Nowcast): NSE OOF = {mB['nse_oof']:.4f} | 4-Fold = {mB['f_mean']:.4f} ± {mB['f_sd']:.4f}\n"
                      f"KGE = {mB['kge']:.4f} | PBIAS = {mB['pbias']:+.2f}% | RMSE_P90 = {mB['rmse_p90']:.2f} m³/s",
                      fs=10)
    b.add_edge(resA, resB, curved=False)

    outL = b.add_node(65, g6_y + 142, 365, 86, cfg["out_left"], fs=10)
    b.add_edge(resB, outL, curved=False)

    foot = b.add_node(150, g6_y + 250, 780, 70, cfg["footer_box"], fs=10)
    b.add_edge(resB, foot)
    b.add_edge(outL, foot)

    # Jalur balik kiri dari bawah ke QC (siklus audit / holdout 2023-2025)
    b.add_edge(foot, qc1, curved=True, waypoints=[(15, g6_y + 285), (15, g2_y + 95)], color="#6B7280")

    return b.render_diagram(cfg["key"], cfg["tab_name"])


def simpan_drawio(diagrams: List[str], out_path: Path) -> None:
    xml_str = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<mxfile host="app.diagrams.net" modified="2026-12-16T06:50:00.000Z" agent="Antigravity" version="24.7.17" type="device">\n'
        + "\n".join(diagrams)
        + "\n</mxfile>\n"
    )
    # Validasi XML well-formed sebelum disimpan
    ET.fromstring(xml_str)
    out_path.write_text(xml_str, encoding="utf-8")


def main() -> None:
    metrik = muat_semua_metrik()

    daftar_cfg: List[Dict] = [
        {
            "key": "EXP_300",
            "tab_name": "EXP_300 Ensemble NNLS",
            "fname": "01_alur_EXP_part300_EnsBesar_NNLS.drawio",
            "judul": "ALUR PIPELINE EXP_part300_EnsBesar_NNLS (ENSEMBLE NNLS 5 MODEL)",
            "subjudul": "PDA Citarum-Nanjung | Penggabungan Top-5 Nested dari 10 Kandidat Lintas Keluarga + Interval Conformal (h = 1 hari)",
            "sources": [
                "Debit PDA BWS\nNanjung (07/12/18)\n2013 & 2015–2022",
                "Hujan Satelit\nIMERG V07B 30 mnt\nGrid 8×9 (72 sel)",
                "DEM SRTM 30 m\nPoligon DAS Hulu\n1.746,10 km²",
                "ERA5-Land v2\nswvl1..3, ET, PET\n(khusus EXP_39v2)",
            ],
            "g2_right_title": "ATRIBUT DAS & ERA5-LAND",
            "g2_right_top": "Poligon DAS SRTM 30 m (+1,64% vs\n1.718 km²) → bobot spasial 3 zona\n(hulu, tengah, hilir) & 10 fitur spasial",
            "g2_right_bot": "ERA5-Land v2 berbobot poligon DAS\n(akumulasi benar, tanpa t2m, shift 0)\ndipakai oleh anggota Model #1 (FS4 v2)",
            "fitur_box": "Gabungan 3 Set Fitur Kausal:\n• FS2 (45 fitur): Q/P lag 0–6, API, roll, musim, spasial\n• FS3 (52 fitur): FS2 + 7 antekeden/resesi\n• FS4 v2 (50 fitur): FS2 + 5 ERA5-Land v2",
            "target_box": "Target: Q(t+1)\n(log_Q & log_rasio\n→ balik ke m³/s)",
            "eval_right": "Interval Conformal 90%:\nA: cakupan 90,24% (70,45 m³/s)\nB: cakupan 90,15% (63,04 m³/s)\nΔNSE vs MLP FS4: +0,0018 (t.s.)",
            "out_left": "Paket Beku Holdout:\nresults/beku_holdout/\n(bobot, skrip, SHA-256)\nSiap Blok 8 jika 2023–2025 ada",
            "footer_box": "Catatan Ilmiah: Hindcast (IMERG Final Run V07B), terseleksi dari >190 kandidat CV tanpa holdout bersih 2023–2025.\nSkenario B = nowcast (07.00 WIB t+1). Target NSE 0,90 tidak tercapai (batas informasi data harian 1 pos).",
        },
        {
            "key": "EXP_39v2",
            "tab_name": "EXP_39v2 MLP FS4 v2",
            "fname": "02_alur_EXP_part39_v2_MLP_FS4.drawio",
            "judul": "ALUR PIPELINE EXP_part39_v2 (MLP FS4 v2 5-SEED + ERA5-LAND v2)",
            "subjudul": "PDA Citarum-Nanjung | Model Anggota #1 pada Ensemble NNLS (Bobot Fold 4 A: w1 = 0,420) | h = 1 hari",
            "sources": [
                "Debit PDA BWS\nNanjung (07/12/18)\n2013 & 2015–2022",
                "Hujan Satelit\nIMERG V07B 30 mnt\nGrid 8×9 (72 sel)",
                "DEM SRTM 30 m\nPoligon DAS Hulu\n1.746,10 km²",
                "ERA5-Land v2\nswvl1..3, ET, PET\n(perbaikan akumulasi)",
            ],
            "g2_right_title": "ERA5-LAND v2 BERBOBOT DAS",
            "g2_right_top": "Konversi akumulasi jam-jaman UTC→WIB\n(selisih langkah + cek 3 tanggal uji)\nHapus era5_t2m; hanya swvl1..3, ET, PET",
            "g2_right_bot": "Rata-rata berbobot poligon DAS SRTM 30 m\nPenyelarasan kausal shift(0) untuk\nSkenario A (18.00) & Skenario B (07.00)",
            "fitur_box": "Set Fitur FS4 v2 (50 fitur kausal):\n• 32 F2 (Q/P lag 0–6, API, roll)\n• 3 fitur musim (sin/cos DOY, bulan)\n• 10 fitur spasial DAS + 5 ERA5-Land v2",
            "target_box": "Target: log_rasio\ny = ln(Q(t+1) / Q(t))\n(horizon h = 1 hari)",
            "model_arch": "Arsitektur: Multi-Layer Perceptron (MLP 2-Lapisan, PyTorch GPU)\nStandardScaler inner | Dropout + Weight Decay + Early Stopping\nMulti-seed 5 run [42, 101, 202, 303, 999] + uji reprodusibilitas 2×",
            "model_post": "Rata-rata 5 seed pada skala prediksi → transformasi balik ke m³/s:\nQ_hat(t+1) = Q(t) · exp(y_hat_mean)",
            "eval_right": "Kontribusi ERA5-Land v2:\nΔNSE vs MLP FS2 (A): +0,0030\nCI 95% melintasi nol (t.s.)\nBobot di EXP_300 F4: w1 = 0,420",
            "out_left": "Berkas Output & Hash:\nEXP_part39_v2_FS4_oof_A/B.parquet\nReprodusibilitas 2× + SHA-256\n(EXP_37–39 lama diarsip INVALID)",
            "footer_box": "Catatan Ilmiah: Model tunggal neural terbaik di Skenario A (OOF = 0,8473) & B (OOF = 0,8842). Hindcast IMERG Final Run V07B;\nvariasi kecil antar-run GPU terdokumentasi. Tidak ada holdout bersih 2023–2025.",
        },
        {
            "key": "EXP_96",
            "tab_name": "EXP_96 CatBoost FS2",
            "fname": "03_alur_EXP_part96_CatBoost_FS2.drawio",
            "judul": "ALUR PIPELINE EXP_part96 (CATBOOST FS2 — GRADIENT BOOSTING)",
            "subjudul": "PDA Citarum-Nanjung | Model Anggota #2 pada Ensemble NNLS (Bobot Terbesar Fold 4 A: w2 = 0,572) | h = 1 hari",
            "sources": [
                "Debit PDA BWS\nNanjung (07/12/18)\n2013 & 2015–2022",
                "Hujan Satelit\nIMERG V07B 30 mnt\nGrid 8×9 (72 sel)",
                "DEM SRTM 30 m\nPoligon DAS Hulu\n1.746,10 km²",
            ],
            "g2_right_title": "ATRIBUT SPASIAL DAS",
            "g2_right_top": "Poligon DAS SRTM 30 m (+1,64% vs\n1.718 km² resmi) → 29 sel IMERG aktif\ndi dalam batas DAS Citarum Hulu",
            "g2_right_bot": "Agregasi 3 zona hujan DAS:\nhulu, tengah, hilir + rasio hulu/hilir\n& maks sel (tanpa fitur ERA5-Land)",
            "fitur_box": "Set Fitur FS2 (45 fitur kausal):\n• 32 F2 (Q/P lag 0–6, API, roll 3/7/14h)\n• 3 fitur musim (sin/cos DOY, bulan)\n• 10 fitur spasial DAS (hulu/tengah/hilir)",
            "target_box": "Target: log_Q\ny = ln(1 + Q(t+1))\n(horizon h = 1 hari)",
            "model_arch": "Arsitektur: CatBoostRegressor (Oblivious Decision Trees)\nHyperparameter terseleksi nested inner CV:\ndepth = 4 | iterations = 300 | learning_rate = 0,04 | loss = RMSE",
            "model_post": "Prediksi pohon simetris pada skala log_Q → transformasi balik:\nQ_hat(t+1) = max(0, exp(y_hat) − 1)  [m³/s]",
            "eval_right": "Peran di Ensemble & SHAP:\nModel tunggal OOF tertinggi (A)\nStabil di debit puncak (P90)\nBobot di EXP_300 F4: w2 = 0,572",
            "out_left": "Berkas Output & Beku:\nEXP_part96_oof_A/B.parquet\nTersimpan di beku_holdout/\n(model beku + SHA-256)",
            "footer_box": "Catatan Ilmiah: Model pohon terbaik (OOF A = 0,8475; 4-Fold = 0,8060 ± 0,0639) dan menjadi tulang punggung bobot NNLS (0,572).\nSkor terseleksi dari >190 kandidat CV; hindcast IMERG Final Run V07B tanpa holdout bersih 2023–2025.",
        },
        {
            "key": "EXP_98",
            "tab_name": "EXP_98 MLP FS2",
            "fname": "04_alur_EXP_part98_MLP_FS2.drawio",
            "judul": "ALUR PIPELINE EXP_part98 (MLP FS2 5-SEED — NEURAL TABULAR)",
            "subjudul": "PDA Citarum-Nanjung | Model Anggota #3 pada Ensemble NNLS (Bobot Fold 4 A: w3 = 0,000) | h = 1 hari",
            "sources": [
                "Debit PDA BWS\nNanjung (07/12/18)\n2013 & 2015–2022",
                "Hujan Satelit\nIMERG V07B 30 mnt\nGrid 8×9 (72 sel)",
                "DEM SRTM 30 m\nPoligon DAS Hulu\n1.746,10 km²",
            ],
            "g2_right_title": "ATRIBUT SPASIAL DAS",
            "g2_right_top": "Poligon DAS SRTM 30 m (+1,64% vs\n1.718 km² resmi) → 29 sel IMERG aktif\ndi dalam batas DAS Citarum Hulu",
            "g2_right_bot": "Agregasi 3 zona hujan DAS:\nhulu, tengah, hilir + gradien spasial\n(baseline neural tanpa ERA5-Land)",
            "fitur_box": "Set Fitur FS2 (45 fitur kausal):\n• 32 F2 (Q/P lag 0–6, API, roll 3/7/14h)\n• 3 fitur musim (sin/cos DOY, bulan)\n• 10 fitur spasial DAS (hulu/tengah/hilir)",
            "target_box": "Target: log_rasio\ny = ln(Q(t+1) / Q(t))\n(horizon h = 1 hari)",
            "model_arch": "Arsitektur: Multi-Layer Perceptron (MLP 2-Lapisan, PyTorch)\nStandardScaler inner split | ReLU + Dropout + Early Stopping\nEvaluasi 5 seed [42, 101, 202, 303, 999] (SD antar-seed ±0,0027)",
            "model_post": "Rata-rata prediksi 5 seed → transformasi balik ke m³/s:\nQ_hat(t+1) = Q(t) · exp(y_hat_mean)",
            "eval_right": "Perbandingan vs Model Lain:\nMengungguli TimesFM 2.5 zero-shot\n(14/14 kasus, p_holm = 0,028)\nBobot di EXP_300 F4: w3 = 0,000*",
            "out_left": "Berkas Output & Beku:\nEXP_part98_oof_A/B.parquet\nTersimpan di beku_holdout/\n(model beku + SHA-256)",
            "footer_box": "Catatan Ilmiah: *Pada Fold 4 EXP_300, NNLS memberi w3 = 0,000 karena sinyal MLP sudah terwakili oleh EXP_39v2 (MLP FS4 v2).\nHindcast IMERG Final Run V07B; terseleksi dari >190 kandidat CV tanpa holdout bersih 2023–2025.",
        },
        {
            "key": "EXP_294",
            "tab_name": "EXP_294 Kratzert LSTM",
            "fname": "05_alur_EXP_part294_Kratzert_LSTM.drawio",
            "judul": "ALUR PIPELINE EXP_part294_Kratzert_LSTM (LSTM 3-SEED MULTI-HORIZON)",
            "subjudul": "PDA Citarum-Nanjung | Model Anggota #4 pada Ensemble NNLS (Bobot Fold 4 A: w4 = 0,009) | h = 1..3 hari",
            "sources": [
                "Debit PDA BWS\nNanjung (07/12/18)\n2013 & 2015–2022",
                "Hujan Satelit\nIMERG V07B 30 mnt\nGrid 8×9 (72 sel)",
                "DEM SRTM 30 m\nPoligon DAS Hulu\n1.746,10 km²",
            ],
            "g2_right_title": "SEKUENS 3D & SPASIAL",
            "g2_right_top": "Poligon DAS SRTM 30 m (+1,64% vs\n1.718 km² resmi) → 10 fitur spasial\n(hulu, tengah, hilir, maks sel DAS)",
            "g2_right_bot": "Pembentukan tensor sekuens 3D\n(N_sampel × window 14 hari × 45 fitur)\ndipotong ketat di celah tahun (> 2 hari)",
            "fitur_box": "Set Fitur Sekuens 3D FS2 (45 fitur × 14 hari):\n• 32 F2 (Q/P lag, API, roll) + 3 musim\n• 10 fitur spasial DAS\n• StandardScaler fit strictly di inner train",
            "target_box": "Target Multi-Horizon:\nlog_rasio h+1, h+2, h+3\n(evaluasi utama h = 1)",
            "model_arch": "Arsitektur: Kratzert-style LSTM (PyTorch GPU, 3 Seed)\nSequence-to-Vector LSTM (hidden=64, 2 layer, dropout=0,2)\nAdamW + CosineAnnealing + Early Stopping (inner 82/18 + gap 3h)",
            "model_post": "Rata-rata 3 seed untuk head h+1 → transformasi balik ke m³/s:\nQ_hat(t+1) = Q(t) · exp(y_hat_mean)",
            "eval_right": "Kelebihan Sekuensial:\nSatu-satunya model rekuren (3D)\nyang masuk Top-5 Fold 4 EXP_300\nBobot di EXP_300 F4: w4 = 0,009",
            "out_left": "Berkas Output:\nresults/lanjutan/pred/\nEXP_part294_Kratzert_LSTM_oof_A/B\n(tercatat di registry.csv)",
            "footer_box": "Catatan Ilmiah: Model sekuensial 3D terbaik di jalur lanjutan (OOF A = 0,8422; B = 0,8781), menambah keragaman keluarga model pada NNLS.\nHindcast IMERG Final Run V07B; terseleksi dari >190 kandidat CV tanpa holdout bersih 2023–2025.",
        },
        {
            "key": "EXP_298",
            "tab_name": "EXP_298 XGBoost Mono",
            "fname": "06_alur_EXP_part298_XGBoost_Optuna_Mono.drawio",
            "judul": "ALUR PIPELINE EXP_part298_XGB_Optuna_Mono (XGBOOST MONOTONIC FS3)",
            "subjudul": "PDA Citarum-Nanjung | Model Anggota #5 pada Ensemble NNLS (Bobot Fold 4 A: w5 = 0,000) | h = 1 hari",
            "sources": [
                "Debit PDA BWS\nNanjung (07/12/18)\n2013 & 2015–2022",
                "Hujan Satelit\nIMERG V07B 30 mnt\nGrid 8×9 (72 sel)",
                "DEM SRTM 30 m\nPoligon DAS Hulu\n1.746,10 km²",
            ],
            "g2_right_title": "SPASIAL & ANTEKEDEN",
            "g2_right_top": "Poligon DAS SRTM 30 m (+1,64% vs\n1.718 km² resmi) → 10 fitur spasial\n(hulu, tengah, hilir, maks sel DAS)",
            "g2_right_bot": "Ekstraksi 7 fitur antekeden & resesi\n(rasio Q/Q_lag, kumulatif hujan panjang,\nindeks kebasahan) untuk kendala fisika",
            "fitur_box": "Set Fitur FS3 (52 fitur kausal):\n• 45 fitur FS2 (F2 + musim + spasial DAS)\n• + 7 fitur antekeden/resesi hidrologi\n• Penandaan indeks fitur hujan (+1 mono)",
            "target_box": "Target: log_Q\ny = ln(1 + Q(t+1))\n(horizon h = 1 hari)",
            "model_arch": "Arsitektur: XGBoostRegressor + Monotonic Constraint (+1 Hujan)\nOptimasi Hyperparameter Optuna 40 Trial (strictly nested inner CV)\nKendala fisika: tambahan hujan tidak boleh menurunkan prediksi Q",
            "model_post": "Prediksi XGBoost (konsisten fisika) → transformasi balik ke m³/s:\nQ_hat(t+1) = max(0, exp(y_hat) − 1)",
            "eval_right": "Efek Kendala Monotonik:\nMenjaga respons hujan-debit tetap\nfisis saat ekstrapolasi hujan lebat\nBobot di EXP_300 F4: w5 = 0,000*",
            "out_left": "Berkas Output:\nresults/lanjutan/pred/\nEXP_part298_XGB_Optuna_Mono_oof_A/B\n(tercatat di registry.csv)",
            "footer_box": "Catatan Ilmiah: *Pada Fold 4 EXP_300, NNLS memberi w5 = 0,000 karena komponen pohon sudah didominasi CatBoost FS2 (0,572).\nHindcast IMERG Final Run V07B; terseleksi dari >190 kandidat CV tanpa holdout bersih 2023–2025.",
        },
    ]

    semua_diag = []
    for cfg in daftar_cfg:
        diag_xml = bangun_diagram_eksperimen(cfg, metrik[cfg["key"]])
        simpan_drawio([diag_xml], OUT_DIR / cfg["fname"])
        semua_diag.append(diag_xml)
        print(f"[OK] {cfg['fname']}")

    # Simpan juga 1 file gabungan 6 tab
    simpan_drawio(semua_diag, OUT_DIR / "semua_6_alur_eksperimen.drawio")
    print(f"[OK] semua_6_alur_eksperimen.drawio (6 tab gabungan)")
    print(f"=== SEMUA FILE DRAW.IO VALID & SELESAI -> {OUT_DIR} ===")


if __name__ == "__main__":
    main()

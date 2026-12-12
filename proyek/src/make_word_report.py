"""
Pembuat & pengisi otomatis dokumen Word (docs/Catatan_Model_dan_Eksperimen.docx).

Penggunaan:
- Membuat dokumen awal dengan kolom hasil kosong:
    python -m src.make_word_report
- Mengisi kolom hasil otomatis dari results/hasil_eksperimen.csv setelah eksperimen dijalankan:
    python -m src.make_word_report --update-results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

PROYEK_ROOT = Path(__file__).resolve().parent.parent
if str(PROYEK_ROOT) not in sys.path:
    sys.path.insert(0, str(PROYEK_ROOT))

import pandas as pd
from docx import Document
from docx.shared import Pt

from src.data_loader import muat_eksperimen, muat_konfigurasi


def _tambah_tabel(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.style = "Table Grid"
    hdr_cells = tbl.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = str(h)
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9)
    for row_data in rows:
        cells = tbl.add_row().cells
        for i, val in enumerate(row_data):
            cells[i].text = str(val)
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8.5)


def buat_dokumen_word(
    config_path: str = str(PROYEK_ROOT / "config.yaml"),
    exp_path: str = str(PROYEK_ROOT / "experiments.yaml"),
    update_results: bool = False,
) -> Path:
    cfg = muat_konfigurasi(config_path)
    daftar_exp = muat_eksperimen(exp_path)

    df_hasil: Optional[pd.DataFrame] = None
    if update_results:
        p_res = PROYEK_ROOT / cfg["paths"]["file_hasil_eksperimen"]
        if not p_res.exists():
            raise FileNotFoundError(f"File hasil eksperimen belum ditemukan: {p_res}")
        df_hasil = pd.read_csv(p_res).set_index("id")

    doc = Document()
    doc.add_heading("Catatan Model dan Eksperimen: Prediksi Debit Harian Citarum–Nanjung", level=0)

    # 1. Tujuan
    doc.add_heading("1. Tujuan Proyek", level=1)
    doc.add_paragraph(
        "Membangun model machine learning hidrologi untuk memprediksi debit rata-rata harian "
        "Sungai Citarum di Pos Duga Air Nanjung pada horizon +1, +2, dan +3 hari ke depan, guna menjawab:\n"
        "(a) Jika terjadi hujan sebesar X mm, berapa perkiraan debit besok dan lusa?\n"
        "(b) Apakah debit akan naik (> ambang relatif 5%) atau tidak naik dibanding hari ini?"
    )

    # 2. Deskripsi Data (Hasil Tahap 0)
    doc.add_heading("2. Deskripsi Data (Hasil Pemeriksaan Tahap 0)", level=1)
    doc.add_paragraph(
        "Pemeriksaan dilakukan pada folder dataset tanpa pelatihan model:\n"
        "• Jalur A (merged_MA_PUBDEB_GPM_clean.csv): 3.282 baris harian (2013-01-01 s.d. 2022-12-31, format M/D/YYYY). "
        "Kolom: date, year, water_level_m (0,71–5,37 m), discharge_m3s (4,08–396,92 m3/s), gpm_mm (0,0–103,383 mm), "
        "gpm_max_cell_mm (0,0–183,92 mm), gpm_n_steps (konstan 1). Terdapat 370 hari hilang: seluruh tahun 2014 (365 hari), "
        "2016-12-31 (1 hari), dan 2017-12-28 s.d. 2017-12-31 (4 hari).\n"
        "• Jalur B (debit_citarum_nanjung.csv): 23.658 baris harian (1918-09-01 s.d. 2022-12-31, format YYYY-MM-DD), "
        "debit 1,03–469,29 m3/s tanpa data hujan. Digunakan khusus untuk baseline autoregresif jangka panjang.\n"
        "• Validasi Stasiun: Pada periode tumpang tindih (2013–2022, n=3.282), korelasi Pearson Jalur A dan B = 1,000000 "
        "dengan rasio rata-rata = 1,000000 (100% cocok eksak).\n"
        "• Kolinearitas Muka Air: Korelasi Pearson water_level_m vs discharge_m3s = 0,9249 (Spearman 0,9125); "
        "fitur muka air dijadikan opsional (Set Fitur F3/F5).\n"
        "• Batas Hari Hujan GPM: Korelasi tertinggi terhadap Q(t) dan dQ(t) terjadi pada gpm(t-1) (r=0,5072 dan r=0,3504), "
        "selaras dengan waktu konsentrasi DAS (~1 hari) dan pergeseran batas hari UTC–WIB."
    )

    # 3. Praproses & Pembagian Data
    doc.add_heading("3. Praproses dan Pembagian Data", level=1)
    doc.add_paragraph(
        f"• Deret waktu harian lengkap disusun dari tanggal awal hingga akhir.\n"
        f"• Celah pendek (<= {cfg['praproses']['maks_celah_interpolasi_hari']} hari, misal 2016-12-31) diisi interpolasi linear; "
        "celah panjang (>= 3 hari, misal tahun 2014 dan akhir 2017) tidak diinterpolasi dan sampelnya dibuang.\n"
        f"• Pembagian data wajib kronologis (tanpa acak): Latih {int(cfg['pembagian_data']['rasio_latih']*100)}%, "
        f"Validasi {int(cfg['pembagian_data']['rasio_validasi']*100)}%, Uji {int(cfg['pembagian_data']['rasio_uji']*100)}%, "
        f"dengan celah pemisah (gap) {cfg['pembagian_data']['gap_hari']} hari antar himpunan agar fitur lag tidak bocor.\n"
        "• Statistik normalisasi (StandardScaler) dan persentil debit tinggi (P90, P95) dihitung hanya dari data latih."
    )

    # 4. Definisi Fitur & Target
    doc.add_heading("4. Definisi Fitur dan Target", level=1)
    doc.add_paragraph(
        "• F0 (Debit saja): lag debit Q(t..t-N+1), perubahan debit (dQ_1, dQ_2), rata-rata bergulir (3, 7, 14 hari).\n"
        "• F1 (+Hujan): F0 + lag hujan GPM rata-rata & maksimum sel (lag 0..N-1).\n"
        "• F2 (+API & Kumulatif): F1 + Antecedent Precipitation Index (API dengan peluruhan k) + akumulasi hujan 2, 3, 7, 14, 30 hari.\n"
        "• F3 (+Muka Air): F2 + lag tinggi muka air (waspada kolinearitas).\n"
        "• F4 (+Musim): F2 + sin(doy) dan cos(doy) tanpa muka air.\n"
        "• F5 (Lengkap): F2 + muka air + musim.\n"
        "• F6 (Hidrologi Lanjutan): F2 + log1p(hujan), lag hujan 0 & 1, interaksi API*hujan(t), dQ(t) & dQ(t-1), rasio Q/mean30, min Q 7 hari.\n"
        "• F7 (Hibrida Jalur B): F2 + prediksi model Q-only yang dilatih pada Jalur B (tanpa bocor ke periode uji A).\n"
        "• F8 (Anomali & Ekstrem): F6 + anomali musiman z(t), persentil musim (dari P3), hujan lag 0..3 (dengan pergeseran P2), hari hujan >=1 mm (7h), hari sejak >=10 mm, indikator >=20 mm, dlogQ, maks/min Q 7 & 30 hari.\n"
        "• F9 (F8 + Muka Air): F8 + tinggi muka air lag 1-2 hari (hanya tahun tersedia, dengan penanda hilang).\n"
        "• Mode Oracle (E74–E76, BUKAN OPERASIONAL): menambahkan hujan GPM t+1..t+h (beserta varian derau sigma={0.3, 0.6, 1.0}) sebagai uji batas atas.\n"
        f"• Target Regresi: Q(t+1), Q(t+2), Q(t+3) dalam opsi asli, log, selisih dQ, log-rasio ln(Q(t+h)/Q(t)), atau z_selisih = z(t+h) - z(t).\n"
        f"• Target Klasifikasi Naik: 'naik' bila Q(t+h) - Q(t) > {cfg['target']['ambang_naik_relatif']*100:.0f}% * Q(t)."
    )

    # 5. Penjelasan Model
    doc.add_heading("5. Penjelasan Tiap Model", level=1)
    model_desc = [
        ("Persistence", "Pembanding sederhana dengan asumsi Q(t+h) = Q(t)."),
        ("Klimatologi", "Pembanding berbasis rata-rata debit bulanan dari data latih."),
        ("Ridge (AR / ARX)", "Regresi linear terregularisasi L2; AR (tanpa hujan) vs ARX (dengan hujan)."),
        ("Random Forest", "Ensemble pohon keputusan paralel (bagging) yang tahan non-linearitas."),
        ("XGBoost", "Gradient boosted decision trees dengan regularisasi kuat; mendukung loss MSE & Huber."),
        ("LightGBM", "Gradient boosting berbasis daun (leaf-wise) yang cepat; mendukung loss MSE, Huber, & Kuantil (0.1/0.5/0.9)."),
        ("MLP", "Jaringan saraf feedforward multi-lapis dengan early stopping dan multi-seed."),
        ("GRU & LSTM", "Jaringan saraf rekuren (gated recurrent) untuk menangkap memori deret waktu debit–hujan."),
        ("TCN", "Temporal Convolutional Network dengan konvolusi kausal terdilatasi 1D."),
    ]
    for nama, ket in model_desc:
        doc.add_paragraph(f"• {nama}: {ket}")

    # 6. Tabel Parameter Konfigurasi
    doc.add_heading("6. Tabel Parameter Utama (config.yaml)", level=1)
    param_rows = [
        ["seed_utama", str(cfg["seed_utama"]), "Seed global reprodusibilitas"],
        ["seeds_neural", str(cfg["seeds_neural"]), "Daftar seed model neural (rata-rata & sebaran)"],
        ["maks_celah_interpolasi_hari", str(cfg["praproses"]["maks_celah_interpolasi_hari"]), "[ASUMSI] Batas celah pendek interpolasi"],
        ["api_decay_k", str(cfg["fitur"]["api_decay_k"]), "[ASUMSI] Koefisien peluruhan API default"],
        ["ambang_hari_hujan_mm", str(cfg["fitur"]["ambang_hari_hujan_mm"]), "[ASUMSI] Batas hari berhujan vs kering"],
        ["ambang_naik_relatif", str(cfg["target"]["ambang_naik_relatif"]), "[ASUMSI] Ambang kenaikan debit (+5%)"],
        ["rasio_latih / val / uji", f"{cfg['pembagian_data']['rasio_latih']} / {cfg['pembagian_data']['rasio_validasi']} / {cfg['pembagian_data']['rasio_uji']}", "Pembagian kronologis"],
        ["gap_hari", str(cfg["pembagian_data"]["gap_hari"]), "Celah pemisah antar split"],
        ["hujan_skenario_mm", str(cfg["skenario"]["hujan_skenario_mm"]), "Skenario simulasi 'Jika Hujan'"],
    ]
    _tambah_tabel(doc, ["Parameter", "Nilai", "Keterangan"], param_rows)

    # 7. Tabel Eksperimen
    doc.add_heading("7. Daftar Eksperimen dan Hasil", level=1)
    exp_headers = ["ID", "Jalur", "Model", "Fitur", "Jendela", "Hiperparameter / Loss", "Split", "NSE (+1)", "RMSE (+1)", "KGE (+1)", "F1 Naik (+1)"]
    exp_rows = []
    split_str = f"{int(cfg['pembagian_data']['rasio_latih']*100)}/{int(cfg['pembagian_data']['rasio_validasi']*100)}/{int(cfg['pembagian_data']['rasio_uji']*100)}"
    for e in daftar_exp:
        eid = e["id"]
        hp = f"tf={e.get('target_transform','asli')}, loss={e.get('loss','mse')}"
        if e.get("prioritas"):
            hp = f"P{e['prioritas']}, " + hp
        if e.get("oracle_sigma") is not None or e.get("oracle_sigmas") is not None:
            hp += " [BUKAN OPERASIONAL]"
        if e.get("params"):
            hp += f", {e['params']}"
        nse = rmse = kge = f1 = ""
        if df_hasil is not None and eid in df_hasil.index:
            r = df_hasil.loc[eid]
            nse = f"{r['NSE_h1']:.4f}" if pd.notna(r.get("NSE_h1")) else ""
            rmse = f"{r['RMSE_h1']:.2f}" if pd.notna(r.get("RMSE_h1")) else ""
            kge = f"{r['KGE_h1']:.4f}" if pd.notna(r.get("KGE_h1")) else ""
            f1 = f"{r['F1_naik_h1']:.4f}" if pd.notna(r.get("F1_naik_h1")) else ""
        exp_rows.append([eid, e["jalur"], e["model"], e["set_fitur"], str(e["jendela"]), hp, split_str, nse, rmse, kge, f1])

    _tambah_tabel(doc, exp_headers, exp_rows)

    out_path = PROYEK_ROOT / cfg["paths"]["file_laporan_word"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Buat atau perbarui laporan Word proyek.")
    parser.add_argument("--config", default=str(PROYEK_ROOT / "config.yaml"))
    parser.add_argument("--experiments", default=str(PROYEK_ROOT / "experiments.yaml"))
    parser.add_argument("--update-results", action="store_true", help="Isi kolom hasil dari results/hasil_eksperimen.csv")
    args = parser.parse_args()

    out = buat_dokumen_word(args.config, args.experiments, update_results=args.update_results)
    print(f"Dokumen Word berhasil dibuat: {out}")


if __name__ == "__main__":
    main()

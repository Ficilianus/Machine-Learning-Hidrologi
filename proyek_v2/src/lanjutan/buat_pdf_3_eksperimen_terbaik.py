"""
Pembuat PDF Lengkap (Tanpa Gambar): 3 Eksperimen Terbaik Multi-Horizon (h+1, h+2, h+3)
======================================================================================
Menghasilkan `proyek_v2/results/naskah/3_Eksperimen_Terbaik_MultiHorizon_h1_h2_h3.pdf`
menggunakan ReportLab, memuat penjelasan lengkap dari tahap 0 (data mentah, preprocessing,
pembentukan fitur, pembagian fold, arsitektur, struktur data, hiperparameter, sampai hasil
h+1, h+2, h+3 pada Skenario A & B dengan SD seragam ddof=1).
"""

from __future__ import annotations

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT_PDF = Path(r"D:\7. Machine Learning Hidrologi\proyek_v2\results\naskah\3_Eksperimen_Terbaik_MultiHorizon_h1_h2_h3.pdf")
OUT_PDF.parent.mkdir(parents=True, exist_ok=True)


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(2.0 * cm, 1.3 * cm, "Panduan Lengkap 3 Eksperimen Terbaik Multi-Horizon (h+1, h+2, h+3) — PDA Citarum-Nanjung")
    canvas.drawRightString(A4[0] - 2.0 * cm, 1.3 * cm, f"Halaman {doc.page}")
    canvas.restoreState()


def make_table(data, col_widths=None, font_size=8.3):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FA")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def build_pdf() -> None:
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title="3 Eksperimen Terbaik Multi-Horizon (h+1, h+2, h+3) — PDA Citarum-Nanjung",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=colors.HexColor("#1F4E78"), alignment=TA_CENTER, spaceAfter=6)
    s_sub = ParagraphStyle("SubCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=colors.HexColor("#444444"), alignment=TA_CENTER, spaceAfter=14)
    s_h1 = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=colors.HexColor("#1F4E78"), spaceBefore=12, spaceAfter=5)
    s_h2 = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=colors.HexColor("#2B5B84"), spaceBefore=8, spaceAfter=4)
    s_body = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=9.3, leading=13.5, alignment=TA_JUSTIFY, spaceAfter=5)
    s_bullet = ParagraphStyle("BulletCustom", parent=s_body, leftIndent=14, bulletIndent=6, spaceAfter=3)
    s_box = ParagraphStyle("BoxCustom", parent=s_body, backColor=colors.HexColor("#EEF4FA"), borderColor=colors.HexColor("#1F4E78"), borderWidth=0.6, borderPadding=6, leftIndent=4, rightIndent=4, spaceBefore=4, spaceAfter=8)
    s_code = ParagraphStyle("CodeCustom", parent=styles["Normal"], fontName="Courier", fontSize=8.3, leading=11.5, backColor=colors.HexColor("#F5F5F5"), borderPadding=5, leftIndent=6, rightIndent=6, spaceAfter=6)

    story = []

    # === JUDUL ===
    story.append(Paragraph("PENJELASAN LENGKAP DARI TAHAP 0:<br/>3 EKSPERIMEN TERBAIK PREDIKSI DEBIT MULTI-HORIZON (h+1, h+2, h+3)", s_title))
    story.append(Paragraph("Pos Duga Air (PDA) Citarum-Nanjung | Protokol 4-Fold Rolling-Origin CV (2017–2021) | Tanpa Gambar", s_sub))
    story.append(Paragraph(
        "<b>Catatan Ilmiah Wajib:</b> Seluruh hasil berbasis GPM IMERG Final Run V07B (latensi publikasi ~3,5 bulan) "
        "merupakan <b>hindcast</b> (evaluasi retrospektif), bukan kinerja operasional real-time. Seluruh skor CV "
        "berlabel <b>\"terseleksi dari &gt;190 kandidat\"</b> tanpa holdout bersih 2023–2025. <b>Skenario A</b> "
        "(terbit 18:00 WIB hari t) adalah prakiraan murni ke depan; <b>Skenario B</b> (terbit 07:00 WIB hari t+1) "
        "adalah <b>nowcast</b> karena sepertiga target harian (Q_07 hari t+1) sudah teramati saat jam terbit. "
        "Seluruh simpangan baku (SD) antar-fold pada dokumen ini diseragamkan memakai <b>ddof = 1</b>.",
        s_box,
    ))

    # === BAB 1: RINGKASAN 3 EKSPERIMEN TERBAIK ===
    story.append(Paragraph("1. Mengapa 3 Eksperimen Ini Dipilih sebagai yang Terbaik?", s_h1))
    story.append(Paragraph(
        "Dari lebih dari 190 kandidat eksperimen lintas 22 keluarga model (linear, pohon keputusan, boosting, neural "
        "sekuens, hibrida fisika-ML, hingga model fondasi TimesFM 2.5/3.0), ketiga eksperimen berikut dipilih karena "
        "secara konsisten memberikan akurasi tertinggi pada prediksi multi-horizon <b>1 hari (h+1), 2 hari (h+2), "
        "dan 3 hari (h+3)</b> sekaligus mewakili tiga keluarga algoritma yang saling melengkapi (pohon gradien, "
        "jaringan saraf tiruan, dan regresi linear teregularisasi):",
        s_body,
    ))
    story.append(make_table([
        ["Peringkat", "ID & Model", "Fitur & Target", "Skenario A (4-Fold, ddof=1)\nh+1 | h+2 | h+3", "Skenario B Nowcast (4-Fold, ddof=1)\nh+1 | h+2 | h+3"],
        ["1", "EXP_part96\nCatBoost", "FS2 (45 fitur)\nlog_Q", "0.8060 ± 0.0738\n0.6468 ± 0.1109\n0.5245 ± 0.1524", "0.8480 ± 0.0527\n0.6773 ± 0.0924\n0.5474 ± 0.1403"],
        ["2", "EXP_part98\nMLP (5-Seed)", "FS2 (45 fitur)\nlog_rasio", "0.7979 ± 0.0848\n0.6397 ± 0.1188\n0.5269 ± 0.1410", "0.8554 ± 0.0500\n0.6795 ± 0.1048\n0.5505 ± 0.1391"],
        ["3", "EXP_part_FS3_01\nRidge Regression", "FS3 (52 fitur)\nlog_rasio", "0.7941 ± 0.0843\n0.6301 ± 0.1267\n0.5138 ± 0.1526", "0.8556 ± 0.0478\n0.6731 ± 0.1106\n0.5427 ± 0.1494"],
    ], col_widths=[1.6*cm, 3.2*cm, 2.7*cm, 4.7*cm, 4.8*cm], font_size=8.2))
    story.append(Spacer(1, 5))
    story.append(Paragraph(
        "• <b>CatBoost FS2 (EXP_part96):</b> Tertinggi di Skenario A pada h+1 (OOF = 0,8475; satu-satunya model tunggal "
        "dengan CI 95% di atas Ridge FS3 pada A) dan tertinggi di h+2 (0,6468).<br/>"
        "• <b>MLP FS2 5-Seed (EXP_part98):</b> Tertinggi di Skenario A pada horizon terjauh h+3 (0,5269), tertinggi OOF "
        "di Skenario B pada h+1 (OOF = 0,8858) serta 4-fold h+2 (0,6795) dan h+3 (0,5505) — sedangkan pada 4-fold h+1 "
        "Skenario B setara dengan Ridge (0,8554 vs 0,8556, selisih jauh di bawah SD).<br/>"
        "• <b>Ridge FS3 (EXP_part_FS3_01):</b> Pembanding linear resmi yang paling stabil, cepat (&lt;1 detik), dan "
        "setara dengan MLP pada rata-rata 4-fold h+1 Skenario B (0,8556 ± 0,0478; OOF = 0,8842).",
        s_body,
    ))

    # === BAB 2: TAHAP 0 - DATA MENTAH & DEFINISI WAKTU ===
    story.append(Paragraph("2. Tahap 0: Data Mentah, Poligon DAS, & Definisi Waktu Terbit", s_h1))
    story.append(Paragraph("2.1 Sumber Data Mentah", s_h2))
    story.append(Paragraph(
        "1. <b>Debit Harian PDA Citarum-Nanjung (BBWS Citarum):</b> Lokasi resmi lintang -6,9417125°, bujur 107,5361674° "
        "(luas DAS resmi 1.718 km²). Konfirmasi BWS menyatakan debit harian tanggal t adalah <b>rata-rata tiga pembacaan "
        "muka air pukul 07:00, 12:00, dan 18:00 WIB pada hari t</b> (bukan 07:00–07:00). Seri lengkap bersama hujan "
        "mencakup 9 tahun (2013 dan 2015–2022; tahun 2014 kosong pada berkas gabungan awal).<br/>"
        "2. <b>Curah Hujan Satelit GPM IMERG Final Run V07B (NASA GES DISC):</b> Resolusi spasial 0,1° (~11 km) dan "
        "temporal 30 menit (48 granule/hari) untuk periode penuh 2013–2022 (3.652 hari, 0 NaN, 0 duplikat).<br/>"
        "3. <b>Poligon DAS Citarum Hulu di atas Nanjung:</b> Diturunkan dari DEM SRTM 30 m (snap outlet 152,63 m ke alur "
        "utama Citarum), menghasilkan luas <b>1.746,10 km²</b> (+1,64% terhadap 1.718 km²; IoU = 0,8894 terhadap HydroBASINS "
        "Level 12). Kotak unduhan 8×9 = 72 sel IMERG mencakup 100% poligon DAS (29 sel aktif). Curah hujan DAS dihitung "
        "sebagai rata-rata berbobot luas irisan tiap sel terhadap poligon DAS (tervalidasi r = 0,9999 terhadap gpm_mm lama).",
        s_body,
    ))

    story.append(Paragraph("2.2 Definisi Dua Skenario Waktu Terbit (Anti-Kebocoran)", s_h2))
    story.append(Paragraph(
        "Agar model tidak pernah memakai hujan yang baru turun setelah prediksi diterbitkan, data 30-menitan IMERG "
        "diagregasi menjadi dua jendela harian yang tegas:",
        s_body,
    ))
    story.append(Paragraph(
        "• <b>Skenario A (Utama — Prakiraan Murni):</b> Hujan bertanggal t adalah akumulasi pukul <b>18:00 WIB hari t-1 "
        "s.d. 18:00 WIB hari t</b> (11:00 UTC t-1 s.d. 11:00 UTC t). Prediksi untuk Q(t+1), Q(t+2), Q(t+3) diterbitkan "
        "tepat pukul <b>18:00 WIB hari t</b>. Nol kebocoran karena seluruh pembacaan hari t+1 terjadi setelah jam terbit.<br/>"
        "• <b>Skenario B (Pembanding — Mode Nowcast):</b> Hujan bertanggal t adalah akumulasi pukul <b>07:00 WIB hari t "
        "s.d. 07:00 WIB hari t+1</b> (identik 00:00–24:00 UTC hari t). Prediksi diterbitkan pukul <b>07:00 WIB hari t+1</b>. "
        "Skenario ini berlabel <b>nowcast</b> karena jendela hujan berakhir tepat saat pembacaan pertama hari t+1 (07:00 WIB).",
        s_bullet,
    ))

    # === BAB 3: PREPROCESSING & FEATURE ENGINEERING ===
    story.append(Paragraph("3. Tahap Preprocessing & Rekayasa Fitur (FS2 dan FS3)", s_h1))
    story.append(Paragraph("3.1 Pembersihan Data & Aturan Anti-Kebocoran", s_h2))
    story.append(Paragraph(
        "1. <b>Reindex Kalender Penuh:</b> Data diindeks ulang ke kalender harian kontinyu 2013-01-01 s.d. 2022-12-31 "
        "sehingga celah tanggal terlihat eksplisit dan operasi lag/rolling tidak pernah melompati celah waktu.<br/>"
        "2. <b>Target TIDAK Diimputasi:</b> Kolom <i>debit_target</i> dipertahankan apa adanya. Baris dengan target "
        "Q(t+1), Q(t+2), atau Q(t+3) bernilai NaN tidak pernah diimputasi dan dibuang dari himpunan latih/evaluasi.<br/>"
        "3. <b>Imputasi Fitur Kausal Maksimal 2 Hari:</b> Untuk fitur masukan (<i>debit, hujan, hujan_max_sel</i>), "
        "kekosongan ≤ 2 hari diisi dengan <i>forward-fill</i> kausal (<i>ffill(limit=2)</i>). Dilarang keras memakai "
        "<i>bfill</i>, interpolasi dua arah, atau rata-rata jendela terpusat (<i>center=True</i>). Celah &gt; 2 hari "
        "(tahun 2014 dan 2017-12-30..31) dibiarkan NaN sehingga jendela fitur yang menyentuh celah otomatis terbuang.<br/>"
        "4. <b>Penskalaan (Scaler) Strictly In-Fold:</b> <i>StandardScaler</i> (pada Ridge &amp; MLP) hanya di-fit pada "
        "data latih dalam fold, lalu diterapkan (<i>transform</i>) ke validasi dalam &amp; validasi luar.",
        s_body,
    ))

    story.append(Paragraph("3.2 Daftar Lengkap Fitur Masukan (F2 → FS1 → FS2 → FS3)", s_h2))
    story.append(make_table([
        ["Paket", "Jml", "Rincian Fitur & Definisi Kausal (Hanya Memakai Data ≤ Hari t)"],
        ["F2 Dasar", "32", "Q_lag_0..6 (debit hari t s.d. t-6); dQ_1 = Q(t)-Q(t-1); dQ_2 = Q(t)-Q(t-2); Q_roll_mean_{3,7,14}; P_lag_0..6 (hujan DAS hari t..t-6); Pmax_lag_0..6 (sel hujan maks); API_085 (Antecedent Precipitation Index, k=0,85); P_sum_{2,3,7,14,30} (akumulasi hujan 2–30 hari)."],
        ["+ h_musim\n(→ FS1)", "+3\n(35)", "sin_doy = sin(2π·DOY/365,25); cos_doy = cos(2π·DOY/365,25); ind_musim_hujan = 1 jika bulan ∈ {Nov, Des, Jan, Feb, Mar, Apr}, selain itu 0."],
        ["+ j_spasial\n(→ FS2)", "+10\n(45)", "Fitur spasial & sub-harian poligon DAS: sp_frac_wet_0 (fraksi sel basah ≥1 mm); sp_hulu_0, sp_tengah_0, sp_hilir_0 (hujan per zona DAS hari t); sp_hulu_1 (hujan hulu t-1); sp_max_1h_0, sp_max_3h_0, sp_max_6h_0 (intensitas puncak 1/3/6 jam); sp_durasi_jam_0 (jam hujan); sp_rasio_puncak3h = sp_max_3h_0 / max(P_t, 1)."],
        ["+ g_antecedent\n(→ FS3)", "+7\n(52)", "Fitur memori kebasahan & resesi tambahan (khusus linear/boosting): API_080, API_090, API_095; P_sum_5; Q_min_7, Q_max_7; Q_resesi = Q(t) / max(Q(t-1), 1e-6)."],
    ], col_widths=[2.4*cm, 1.3*cm, 13.3*cm], font_size=8.2))
    story.append(Spacer(1, 5))

    story.append(Paragraph("3.3 Transformasi Target & Pengembalian ke m³/s", s_h2))
    story.append(Paragraph(
        "Karena distribusi debit sungai menceng kanan (<i>right-skewed</i>) dengan puncak banjir hingga ~397 m³/s dan "
        "aliran dasar kemarau ~10–25 m³/s, melatih model langsung pada skala m³/s mentah cenderung tidak stabil. "
        "Ketiga model terbaik memakai dua transformasi target yang selalu dikembalikan ke m³/s sebelum menghitung metrik:",
        s_body,
    ))
    story.append(Paragraph(
        "1. <b>log_Q (dipakai CatBoost FS2):</b><br/>"
        "   • Encode: y_t = ln(1 + Q_{t+h})   untuk h ∈ {1, 2, 3}<br/>"
        "   • Decode: Q_pred_{t+h} = max(exp(clip(y_pred, -2, 10)) - 1, 0)<br/>"
        "2. <b>log_rasio (dipakai MLP FS2 &amp; Ridge FS3):</b><br/>"
        "   • Encode: y_t = ln(max(Q_{t+h}, 1e-6) / max(Q_t, 1e-6))   untuk h ∈ {1, 2, 3}<br/>"
        "   • Decode: Q_pred_{t+h} = max(Q_t * exp(clip(y_pred, -5, 5)), 0)<br/>"
        "   Keunggulan <i>log_rasio</i>: model memprediksi laju perubahan relatif terhadap debit hari ini Q_t, sehingga "
        "secara alami mewarisi jangkar <i>persistence</i> dan menjaga kestabilan di rezim debit rendah maupun banjir.",
        s_code,
    ))

    # === BAB 4: STRUKTUR DATA & PROTOKOL VALIDASI ===
    story.append(Paragraph("4. Struktur Matriks Data & Protokol Validasi 4-Fold Nested CV", s_h1))
    story.append(Paragraph(
        "<b>Bentuk Data Masukan &amp; Keluaran:</b> Setiap baris sampel mewakili satu hari terbit t. Matriks masukan "
        "berbentuk tabel 2D berukuran <b>(N, 45)</b> untuk FS2 (CatBoost &amp; MLP) atau <b>(N, 52)</b> untuk FS3 (Ridge), "
        "berpasangan dengan matriks target 3-horizon <b>Y berukuran (N, 3) = [Q_{t+1}, Q_{t+2}, Q_{t+3}]</b>. "
        "Total sampel bersih 2013 &amp; 2015–2022 berjumlah 3.215 hari, dan tepat <b>1.441 hari uji</b> tercakup pada "
        "4 fold validasi (2017-10-01 s.d. 2021-09-30).",
        s_body,
    ))
    story.append(make_table([
        ["Fold", "Periode Latih Luar (tr_end = val_awal − 4 hari)", "Gap", "Periode Validasi Luar", "n Uji"],
        ["Fold 1", "2013-01-30 s.d. 2017-09-27 (tanpa 2014)", "3 hari", "2017-10-01 s.d. 2018-09-30", "345"],
        ["Fold 2", "2013-01-30 s.d. 2018-09-27 (tanpa 2014)", "3 hari", "2018-10-01 s.d. 2019-09-30", "365"],
        ["Fold 3", "2013-01-30 s.d. 2019-09-27 (tanpa 2014)", "3 hari", "2019-10-01 s.d. 2020-09-30", "366"],
        ["Fold 4", "2013-01-30 s.d. 2020-09-27 (tanpa 2014)", "3 hari", "2020-10-01 s.d. 2021-09-30", "365"],
    ], col_widths=[1.6*cm, 6.7*cm, 1.5*cm, 5.2*cm, 1.6*cm], font_size=8.3))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<b>Pemilihan Hiperparameter Strictly Nested:</b> Di dalam setiap fold luar, data latih dipecah lagi secara "
        "kronologis menjadi <b>82% inner-train</b> dan <b>18% inner-val</b> dengan <b>gap = 3 hari</b> di antaranya. "
        "Semua kandidat hiperparameter diuji pada inner-val (dipilih berdasarkan NSE h+1 terbaik), lalu model pemenang "
        "dilatih ulang (<i>refit</i>) pada data latih fold penuh (atau dengan early stopping pada inner-val untuk MLP) "
        "untuk memprediksi validasi luar. Data validasi luar tidak pernah dilihat selama pemilihan hiperparameter.",
        s_body,
    ))

    story.append(PageBreak())

    # === BAB 5: DETAIL 3 EKSPERIMEN TERBAIK ===
    story.append(Paragraph("5. Penjelasan Rinci Masing-Masing 3 Eksperimen Terbaik", s_h1))

    # --- EKSPERIMEN 1: CATBOOST ---
    story.append(Paragraph("5.1 Eksperimen #1 — EXP_part96: CatBoost Regressor (FS2, Target log_Q)", s_h2))
    story.append(Paragraph(
        "<b>Arsitektur &amp; Cara Kerja Multi-Horizon:</b> CatBoost adalah algoritma <i>Gradient Boosted Decision Trees</i> "
        "yang membangun pohon simetris (<i>oblivious trees</i>) di mana seluruh node pada kedalaman yang sama memakai "
        "kondisi pemisahan fitur yang identik. Struktur simetris ini bertindak sebagai regularisasi alami yang sangat "
        "tahan terhadap overfitting pada dataset tabular hidrologi (~1.500–2.500 baris). Karena target memiliki 3 horizon "
        "(h+1, h+2, h+3), CatBoost dijalankan memakai <b>strategi Direct Multi-Output</b> (3 model CatBoost independen: "
        "satu model khusus untuk Q_{t+1}, satu untuk Q_{t+2}, dan satu untuk Q_{t+3}), sehingga kesalahan prediksi hari "
        "ke-1 tidak merambat (<i>no recursive error accumulation</i>) ke hari ke-2 dan ke-3.",
        s_body,
    ))
    story.append(Paragraph(
        "• <b>Input &amp; Preprocessing Khusus:</b> 45 fitur FS2 mentah (tanpa perlu <i>StandardScaler</i> karena pohon "
        "keputusan invarian terhadap skala monoton). Target ditransformasi ke <i>log_Q = ln(1 + Q_{t+h})</i>.<br/>"
        "• <b>Ruang Pencarian Nested (24 trial A+B):</b> kombinasi <i>iterations ∈ {250, 300, 350}</i>, <i>depth ∈ {4, 6}</i>, "
        "<i>learning_rate ∈ {0,03, 0,04, 0,05}</i>, <i>loss_function = RMSE</i>, <i>random_seed = 42</i>.<br/>"
        "• <b>Hiperparameter Terbaik Terpilih (Skenario A &amp; B):</b> <b>iterations = 300, depth = 4, learning_rate = 0,04, "
        "random_seed = 42</b> (pohon dangkal kedalaman 4 mencegah penghafalan derau curah hujan satelit).<br/>"
        "• <b>Hasil Multi-Horizon (4-Fold ddof=1 &amp; OOF h+1):</b><br/>"
        "  – Skenario A (Prakiraan Murni): <b>h+1 = 0,8060 ± 0,0738 (OOF 0,8475; RMSE 23,78 m³/s; PBIAS -3,13%; RMSE_P90 54,77 m³/s)</b> | "
        "<b>h+2 = 0,6468 ± 0,1109</b> | <b>h+3 = 0,5245 ± 0,1524</b>. Unggul atas Persistence di A: ΔNSE OOF = +0,0239 [+0,0065, +0,0478].<br/>"
        "  – Skenario B (Nowcast): <b>h+1 = 0,8480 ± 0,0527 (OOF 0,8798; PBIAS -2,86%; RMSE_P90 46,73 m³/s)</b> | "
        "<b>h+2 = 0,6773 ± 0,0924</b> | <b>h+3 = 0,5474 ± 0,1403</b>.",
        s_bullet,
    ))

    # --- EKSPERIMEN 2: MLP ---
    story.append(Paragraph("5.2 Eksperimen #2 — EXP_part98: Multi-Layer Perceptron 5-Seed (FS2, Target log_rasio)", s_h2))
    story.append(Paragraph(
        "<b>Arsitektur &amp; Cara Kerja Multi-Horizon:</b> Berbeda dengan CatBoost yang melatih 3 model terpisah, "
        "MLP (<i>Multi-Layer Perceptron</i>) menggunakan <b>satu jaringan saraf multi-output bersama</b> dengan arsitektur: "
        "<i>Input(45) → Linear(45, H) → ReLU → Dropout(p) → Linear(H, H) → ReLU → Dropout(p) → Linear(H, 3)</i>. "
        "Ketiga horizon <i>[ln(Q_{t+1}/Q_t), ln(Q_{t+2}/Q_t), ln(Q_{t+3}/Q_t)]</i> diprediksi serentak dalam satu "
        "<i>forward pass</i> dengan loss MSE rata-rata 3 horizon. Representasi tersembunyi bersama ini membantu menjaga "
        "konsistensi lintasan hidrograf dan menjadi alasan mengapa MLP sangat unggul di horizon h+2 dan h+3. Untuk "
        "mengendalikan ketidakpastian inisialisasi bobot &amp; GPU, setiap fold dilatih pada <b>5 seed independen "
        "([42, 123, 2024, 777, 999])</b> lalu prediksinya dirata-ratakan pada skala m³/s.",
        s_body,
    ))
    story.append(Paragraph(
        "• <b>Input &amp; Preprocessing Khusus:</b> 45 fitur FS2 distandardisasi memakai <i>StandardScaler</i> (fit hanya "
        "pada inner-train 82%). Dilatih di GPU memakai optimizer <i>AdamW (weight_decay = 1e-4)</i>, <i>batch_size = 64</i>, "
        "<i>max_epochs = 50</i>, <i>early stopping patience = 9</i> berdasarkan val_loss inner-val, dan <i>gradient clipping</i>.<br/>"
        "• <b>Hiperparameter Terbaik Terpilih (Nested, 24 trial A+B):</b><br/>"
        "  – Skenario A: <b>hidden = 32, lr = 0,0015, dropout = 0,15</b> (5-seed OOF mean ± SD antar-seed = 0,8411 ± 0,0027).<br/>"
        "  – Skenario B: <b>hidden = 64, lr = 0,0010, dropout = 0,20</b> (5-seed OOF mean ± SD antar-seed = 0,8805 ± 0,0037).<br/>"
        "• <b>Hasil Multi-Horizon (Rata-rata 5-Seed, 4-Fold ddof=1 &amp; OOF h+1):</b><br/>"
        "  – Skenario A (Prakiraan Murni): <b>h+1 = 0,7979 ± 0,0848 (OOF 0,8443; KGE 0,8659; RMSE 24,02 m³/s; PBIAS -2,92%; RMSE_P90 54,75 m³/s)</b> | "
        "<b>h+2 = 0,6397 ± 0,1188</b> | <b>h+3 = 0,5269 ± 0,1410</b> (tertinggi di h+3 Skenario A!).<br/>"
        "  – Skenario B (Nowcast): <b>h+1 = 0,8554 ± 0,0500 (OOF 0,8858; KGE 0,9050; RMSE 20,57 m³/s; PBIAS -1,70%; RMSE_P90 44,21 m³/s)</b> | "
        "<b>h+2 = 0,6795 ± 0,1048</b> | <b>h+3 = 0,5505 ± 0,1391</b> (tertinggi pada OOF h+1 serta 4-fold h+2 dan h+3; pada 4-fold h+1 setara dengan Ridge 0,8556).",
        s_bullet,
    ))

    # --- EKSPERIMEN 3: RIDGE ---
    story.append(Paragraph("5.3 Eksperimen #3 — EXP_part_FS3_01: Ridge Regression (FS3, Target log_rasio)", s_h2))
    story.append(Paragraph(
        "<b>Arsitektur &amp; Cara Kerja Multi-Horizon:</b> Ridge Regression adalah regresi linear multivariat dengan "
        "penalti L2: <i>min_W ||X·W − Y||²_F + α·||W||²_F</i>, di mana <b>X</b> adalah matriks 52 fitur FS3 yang telah "
        "distandardisasi dan <b>Y</b> adalah matriks target 3 kolom <i>[ln(Q_{t+1}/Q_t), ln(Q_{t+2}/Q_t), ln(Q_{t+3}/Q_t)]</i>. "
        "Solusi analitik tertutup (<i>closed-form</i>) menjamin determinisme 100% (nol varians seed/GPU), bebas dari "
        "masalah konvergensi, dan sangat kuat menangani kolinearitas antar lag debit (Q_lag_0..6) dan akumulasi hujan "
        "(P_sum_2..30, API_080..095). Penggunaan paket fitur <b>FS3</b> (+7 fitur antekeden &amp; resesi) secara khusus "
        "mengompensasi keterbatasan linearitas model sehingga mampu menyamai model neural/boosting.",
        s_body,
    ))
    story.append(Paragraph(
        "• <b>Input &amp; Preprocessing Khusus:</b> 52 fitur FS3 + <i>StandardScaler</i> fit strictly pada data latih fold.<br/>"
        "• <b>Ruang Pencarian Nested (32 trial A+B):</b> <i>alpha ∈ {1,0; 10,0; 50,0; 200,0}</i>.<br/>"
        "• <b>Hiperparameter Terbaik Terpilih (Skenario A &amp; B):</b> <b>alpha = 200,0</b> (regularisasi L2 kuat "
        "mencegah pembesaran koefisien pada fitur hujan yang berderau).<br/>"
        "• <b>Hasil Multi-Horizon (4-Fold ddof=1 &amp; OOF h+1):</b><br/>"
        "  – Skenario A (Prakiraan Murni): <b>h+1 = 0,7941 ± 0,0843 (OOF 0,8405; RMSE 24,36 m³/s; PBIAS -2,09%; RMSE_P90 54,71 m³/s)</b> | "
        "<b>h+2 = 0,6301 ± 0,1267</b> | <b>h+3 = 0,5138 ± 0,1526</b>. Unggul atas Persistence di A: ΔNSE OOF = +0,0169 [+0,0019, +0,0376].<br/>"
        "  – Skenario B (Nowcast): <b>h+1 = 0,8556 ± 0,0478 (OOF 0,8842; PBIAS -1,53%; RMSE_P90 44,25 m³/s)</b> | "
        "<b>h+2 = 0,6731 ± 0,1106</b> | <b>h+3 = 0,5427 ± 0,1494</b>. Unggul atas Persistence di B: ΔNSE OOF = +0,0606 [+0,0373, +0,0959].",
        s_bullet,
    ))

    # === BAB 6: PERBANDINGAN, PELURUHAN HORIZON, & REKOMENDASI ===
    story.append(Paragraph("6. Analisis Peluruhan Kinerja h+1 → h+2 → h+3 & Rekomendasi Praktis", s_h1))
    story.append(Paragraph(
        "Pada seluruh model terbaik, kinerja NSE menurun secara konsisten seiring bertambahnya horizon prediksi: "
        "dari <b>~0,80–0,86 pada h+1</b> menjadi <b>~0,63–0,68 pada h+2</b> dan <b>~0,51–0,55 pada h+3</b> "
        "(sebagai acuan, <b>Persistence</b> mencapai 4-fold ddof=1 / OOF: <b>h+1 = 0,7636 ± 0,1103 / 0,8237</b>; "
        "<b>h+2 = 0,5491 ± 0,1733 / 0,6443</b>; <b>h+3 = 0,3950 ± 0,2046 / 0,5168</b>). "
        "Penurunan ini <b>diduga</b> karena respons limpasan hujan-debit DAS Citarum Hulu (1.746 km²) relatif cepat "
        "(&lt;1–2 hari), sementara model murni kausal <b>tidak menerima prakiraan hujan masa depan (NWP)</b> untuk "
        "hari t+1 dan t+2. Akibatnya, pada h+2 dan h+3 model hanya dapat mengandalkan memori resesi debit hari t, "
        "kondisi kebasahan antekeden (API/P_sum), dan pola musiman.",
        s_body,
    ))
    story.append(make_table([
        ["Kriteria", "EXP_part96 (CatBoost FS2)", "EXP_part98 (MLP FS2 5-Seed)", "EXP_part_FS3_01 (Ridge FS3)"],
        ["Kekuatan Utama", "Terbaik h+1 & h+2 Skenario A; tahan outlier & non-linear", "Terbaik h+3 (A) & seluruh horizon B (Nowcast); multi-output", "Paling cepat, 100% deterministik, transparan, terbaik 4-fold B"],
        ["Kelemahan", "3 model terpisah; sedikit lebih lemah di Skenario B", "Butuh 5 seed (ketidakpastian GPU); lebih sensitif scaler", "Tidak menangkap interaksi non-linear tajam hujan ekstrem"],
        ["Rekomendasi Pakai", "Pilihan utama prakiraan murni h+1 & h+2 (Skenario A)", "Pilihan utama multi-horizon h+1..h+3 & mode Nowcast B", "Pembanding wajib & model cadangan produksi berisiko rendah"],
    ], col_widths=[2.8*cm, 4.7*cm, 4.8*cm, 4.7*cm], font_size=8.2))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Kombinasi Paling Stabil (Ensemble NNLS Beku — bukan terbukti lebih baik):</b> Menggabungkan ketiga model di atas "
        "dalam <i>Ensemble NNLS</i> yang sudah dibekukan di <i>results/beku_holdout/</i> menghasilkan kinerja paling stabil pada h+1 "
        "(selisih terhadap MLP tidak nyata secara statistik karena CI 95% melintasi nol): "
        "<b>Skenario A OOF = 0,8491 (4-fold 0,8073 ± 0,0732; bobot CatBoost 0,646 + MLP 0,335 + Ridge 0,019)</b> "
        "dan <b>Skenario B Nowcast OOF = 0,8856 (4-fold 0,8570 ± 0,0466; bobot CatBoost 0,368 + Ridge 0,322 + MLP 0,310)</b>, "
        "dilengkapi interval prediksi Conformal 90% terkalibrasi (cakupan aktual 90,24% di A dan 90,15% di B). "
        "Untuk melampaui batas informasi saat ini (~0,85 A / ~0,89 B menuju ≥ 0,90) serta meningkatkan akurasi h+2/h+3, "
        "diperlukan data baru berupa pembacaan sub-harian BWS (07/12/18 WIB), pos debit hulu, pos hujan telemetri/radar, "
        "serta prakiraan curah hujan numerik (NWP) untuk horizon &gt; 1 hari.",
        s_body,
    ))

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"=== PDF SELESAI -> {OUT_PDF} ({OUT_PDF.stat().st_size} bytes) ===")


if __name__ == "__main__":
    build_pdf()

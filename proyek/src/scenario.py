"""
Skrip skenario "JIKA HUJAN" untuk simulasi respons debit +1..+3 hari ke depan.

Menerima kondisi debit & hujan beberapa hari terakhir (dari data terakhir atau input manual),
lalu menyimulasikan skenario hujan [0, 10, 25, 50, 100] mm dan menampilkan:
- Prediksi debit +1, +2, +3 hari (m3/s)
- Status naik / tidak naik dibanding debit hari ini
- Rentang ketidakpastian (kuantil 0.1 - 0.9 bila model kuantil tersedia)
- Peringatan ekstrapolasi bila skenario melebihi hujan historis maksimum teramati.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

PROYEK_ROOT = Path(__file__).resolve().parent.parent
if str(PROYEK_ROOT) not in sys.path:
    sys.path.insert(0, str(PROYEK_ROOT))

import joblib
import numpy as np
import pandas as pd

from src.data_loader import muat_konfigurasi
from src.features import bangun_fitur_dan_target


def parse_daftar_angka(teks: str) -> List[float]:
    return [float(x.strip()) for x in teks.split(",") if x.strip() != ""]


def jalankan_skenario(
    model_id: str = "E15",
    config_path: str = str(PROYEK_ROOT / "config.yaml"),
    debit_terakhir: Optional[List[float]] = None,
    hujan_terakhir: Optional[List[float]] = None,
) -> None:
    cfg = muat_konfigurasi(config_path)
    root = PROYEK_ROOT
    model_path = root / cfg["paths"]["folder_models"] / f"{model_id}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model terlatih '{model_path}' belum ditemukan. "
            f"Jalankan eksperimen terlebih dahulu: python -m src.run_experiments"
        )

    artefak = joblib.load(model_path)
    mdl = artefak["model"]
    scaler = artefak.get("scaler")
    exp = artefak["exp"]
    jendela = int(exp["jendela"])
    set_fitur = exp["set_fitur"]
    target_tf = exp.get("target_transform", "asli")

    # Muat model kuantil 0.1 & 0.9 jika sudah dilatih (E30 dan E32) untuk rentang ketidakpastian
    q10_path = root / cfg["paths"]["folder_models"] / "E30.joblib"
    q90_path = root / cfg["paths"]["folder_models"] / "E32.joblib"
    mdl_q10 = joblib.load(q10_path)["model"] if q10_path.exists() else None
    mdl_q90 = joblib.load(q90_path)["model"] if q90_path.exists() else None

    proc_path = root / cfg["paths"]["folder_processed"] / "jalur_a_bersih.csv"
    df_a = pd.read_csv(proc_path)
    df_a["tanggal"] = pd.to_datetime(df_a["tanggal"])

    # Ambil 40 hari terakhir sebagai konteks untuk rolling/API
    df_konteks = df_a.dropna(subset=["debit", "hujan"]).tail(45).copy().reset_index(drop=True)

    if debit_terakhir is not None:
        n_d = min(len(debit_terakhir), len(df_konteks))
        df_konteks.loc[len(df_konteks) - n_d :, "debit"] = debit_terakhir[-n_d:]
    if hujan_terakhir is not None:
        n_h = min(len(hujan_terakhir), len(df_konteks))
        df_konteks.loc[len(df_konteks) - n_h :, "hujan"] = hujan_terakhir[-n_h:]
        df_konteks.loc[len(df_konteks) - n_h :, "hujan_max_sel"] = hujan_terakhir[-n_h:]

    skenario_mm = [float(x) for x in cfg["skenario"]["hujan_skenario_mm"]]
    batas_hist = float(cfg["skenario"]["batas_hujan_historis_mm"])
    ambang_naik = float(cfg["target"]["ambang_naik_relatif"])

    q_hari_ini = float(df_konteks["debit"].iloc[-1])
    print("=" * 85)
    print(f"SIMULASI SKENARIO 'JIKA HUJAN' | Model: {model_id} ({exp['model']}, {set_fitur}, jendela={jendela})")
    print(f"Debit kondisi terakhir Q(t): {q_hari_ini:.2f} m3/s | Ambang naik: > +{ambang_naik*100:.0f}%")
    print("=" * 85)

    for p_sken in skenario_mm:
        df_sim = df_konteks.copy()
        # Tetapkan hujan hari t sesuai skenario
        df_sim.loc[len(df_sim) - 1, "hujan"] = p_sken
        df_sim.loc[len(df_sim) - 1, "hujan_max_sel"] = p_sken

        # Tambahkan 3 baris dummy masa depan agar shift(-h) tidak membuang baris terakhir
        last_date = df_sim["tanggal"].iloc[-1]
        dummy = pd.DataFrame({
            "tanggal": [last_date + pd.Timedelta(days=i) for i in (1, 2, 3)],
            "debit": [q_hari_ini] * 3,
            "muka_air": [df_sim["muka_air"].iloc[-1]] * 3,
            "hujan": [0.0] * 3,
            "hujan_max_sel": [0.0] * 3,
        })
        df_sim_pad = pd.concat([df_sim, dummy], ignore_index=True)
        df_fit, daftar_fitur, _ = bangun_fitur_dan_target(
            df_sim_pad, set_fitur=set_fitur, jendela=jendela, cfg=cfg, api_decay_k=exp.get("api_decay_k"), jalur="A"
        )
        X_last = df_fit[daftar_fitur].iloc[[-1]].to_numpy()
        X_in = scaler.transform(X_last) if scaler is not None else X_last
        pred = mdl.predict(X_in)[0]
        if target_tf == "log":
            pred = np.maximum(np.expm1(pred), 0.0)
        else:
            pred = np.maximum(pred, 0.0)

        peringatan = ""
        if p_sken > batas_hist:
            peringatan = f" [PERINGATAN: > batas historis {batas_hist:.1f} mm, ekstrapolasi tidak dapat diandalkan!]"

        print(f"\nSkenario Hujan = {p_sken:.0f} mm{peringatan}")
        for idx, h in enumerate((1, 2, 3)):
            status = "NAIK" if (pred[idx] - q_hari_ini) > (ambang_naik * q_hari_ini) else "TIDAK NAIK"
            ket = ""
            if mdl_q10 is not None and mdl_q90 is not None and len(daftar_fitur) == mdl_q10.estimators_[0].n_features_in_:
                lo = float(mdl_q10.predict(X_last)[0][idx])
                hi = float(mdl_q90.predict(X_last)[0][idx])
                ket = f" | Rentang P10-P90: [{lo:.2f}, {hi:.2f}]"
            print(f"  + {h} hari: Q = {pred[idx]:7.2f} m3/s | Status: {status:<10}{ket}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulasi skenario 'Jika Hujan' untuk debit Citarum-Nanjung.")
    parser.add_argument("--model-id", default="E15", help="ID eksperimen model terlatih (misal E15)")
    parser.add_argument("--config", default=str(PROYEK_ROOT / "config.yaml"), help="Path ke config.yaml")
    parser.add_argument("--debit-terakhir", default=None, help="Daftar debit terakhir dipisah koma")
    parser.add_argument("--hujan-terakhir", default=None, help="Daftar hujan terakhir dipisah koma")
    args = parser.parse_args()

    d_list = parse_daftar_angka(args.debit_terakhir) if args.debit_terakhir else None
    h_list = parse_daftar_angka(args.hujan_terakhir) if args.hujan_terakhir else None
    jalankan_skenario(args.model_id, args.config, d_list, h_list)


if __name__ == "__main__":
    main()

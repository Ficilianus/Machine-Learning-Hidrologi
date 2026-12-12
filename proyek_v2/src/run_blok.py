"""
CLI runner per blok untuk Proyek V2 (EXP_part01 s.d. EXP_part289).

Penggunaan:
- Inisialisasi struktur & registry 289 baris:
    python src/run_blok.py --init
- Jalankan Blok 0 (Audit & Replikasi):
    python src/run_blok.py --blok 0
- Dry run (cek status registry):
    python src/run_blok.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT_V2 = Path(__file__).resolve().parent.parent
if str(ROOT_V2) not in sys.path:
    sys.path.insert(0, str(ROOT_V2))

from src.blok0_audit import jalankan_blok0
from src.blok0b_audit import jalankan_blok0b
from src.blok1_ablasi import jalankan_blok1
from src.data_pipeline import muat_config
from src.registry import inisialisasi_proyek_v2


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner per blok Proyek V2 (Citarum-Nanjung).")
    parser.add_argument("--config", default=str(ROOT_V2 / "config.yaml"))
    parser.add_argument("--init", action="store_true", help="Inisialisasi folder, env.json, dan registry.csv (289 baris)")
    parser.add_argument("--blok", type=str, default=None, help="Blok yang akan dijalankan (0, 0b, 1..8)")
    parser.add_argument("--dry-run", action="store_true", help="Cetak ringkasan status registry tanpa training")
    args = parser.parse_args()

    cfg = muat_config(args.config)
    reg_path = inisialisasi_proyek_v2(ROOT_V2)

    if args.init or args.dry_run:
        df = pd.read_csv(reg_path)
        print(f"Registry: {reg_path} (total {len(df)} baris)")
        print(df.groupby(["blok", "status"]).size().unstack(fill_value=0))
        if args.dry_run:
            return

    if args.blok == "0":
        print("=== MENJALANKAN BLOK 0: AUDIT DAN REPLIKASI (EXP_part01..12) ===")
        jalankan_blok0(cfg, ROOT_V2)
        print("\n=== BLOK 0 SELESAI. Tinjau temuan sebelum melanjutkan ke Blok 1. ===")
    elif args.blok == "0b":
        print("=== MENJALANKAN BLOK 0b: AUDIT LANJUTAN & RE-RUN 19 EKSPERIMEN L ===")
        jalankan_blok0b(cfg, ROOT_V2)
        print("\n=== BLOK 0b SELESAI. Tinjau temuan sebelum melanjutkan ke Blok 1. ===")
    elif args.blok == "1":
        print("=== MENJALANKAN BLOK 1: ABLASI PREPROCESSING (DUAL-SHIFT) ===")
        jalankan_blok1(cfg, ROOT_V2)
        print("\n=== BLOK 1 SELESAI. Berhenti sebelum Blok 2 untuk persetujuan FS1/FS2. ===")
    elif args.blok is not None:
        print(f"Blok {args.blok} menunggu persetujuan hasil Blok 1 terlebih dahulu.")


if __name__ == "__main__":
    main()

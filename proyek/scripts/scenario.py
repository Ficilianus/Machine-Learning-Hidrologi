"""Pembungkus CLI untuk menjalankan skenario 'Jika Hujan' dari folder scripts/."""

import sys
from pathlib import Path

PROYEK_ROOT = Path(__file__).resolve().parent.parent
if str(PROYEK_ROOT) not in sys.path:
    sys.path.insert(0, str(PROYEK_ROOT))

from src.scenario import main

if __name__ == "__main__":
    main()

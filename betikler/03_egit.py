"""Tek bir DnCNN eğitimi.

Kullanım:
  python betikler/03_egit.py --kosul PGC --derinlik 17 --tohum 0 --adim N
Çıktılar: sonuclar/modeller/{kosul}_d{derinlik}_s{tohum}.pt ve sonuclar/loglar/egitim_{...}.json
Model dosyası zaten varsa (eğitim bitmiş demektir) --uzerine_yaz verilmedikçe hiçbir şey yapmaz.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))

from gurultu.egitim import (KOSULLAR, VARSAYILAN_ADIM, VARSAYILAN_KANALLAR_SON,  # noqa: E402
                            VARSAYILAN_KESINLIK, VARSAYILAN_LR, egit, model_yolu)


def main() -> int:
    ap = argparse.ArgumentParser(description="DnCNN eğitimi (tek koşul / derinlik / tohum)")
    ap.add_argument("--kosul", required=True, choices=KOSULLAR)
    ap.add_argument("--derinlik", type=int, default=17)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--adim", type=int, default=VARSAYILAN_ADIM)
    ap.add_argument("--yigin", type=int, default=32)
    ap.add_argument("--lr", type=float, default=VARSAYILAN_LR)
    ap.add_argument("--cihaz", default="mps")
    ap.add_argument("--val_her", type=int, default=None, help="doğrulama aralığı (varsayılan adim/20)")
    ap.add_argument("--kesinlik", choices=("fp32", "fp16"), default=VARSAYILAN_KESINLIK)
    ap.add_argument("--kanallar_son", type=int, choices=(0, 1), default=int(VARSAYILAN_KANALLAR_SON))
    ap.add_argument("--model_klasoru", type=Path, default=None, help="varsayılan sonuclar/modeller")
    ap.add_argument("--log_klasoru", type=Path, default=None, help="varsayılan sonuclar/loglar")
    ap.add_argument("--uzerine_yaz", action="store_true", help="var olan modeli yeniden eğit")
    a = ap.parse_args()

    yol = model_yolu(a.kosul, a.derinlik, a.tohum, a.model_klasoru)
    if yol.exists() and not a.uzerine_yaz:
        print(f"Atlandı: {yol} zaten var (yeniden eğitmek için --uzerine_yaz).")
        return 0
    egit(a.kosul, derinlik=a.derinlik, tohum=a.tohum, adim=a.adim, yigin=a.yigin, lr=a.lr, cihaz=a.cihaz,
         val_her=a.val_her, kesinlik=a.kesinlik, kanallar_son=bool(a.kanallar_son),
         model_klasoru=a.model_klasoru, log_klasoru=a.log_klasoru)
    return 0


if __name__ == "__main__":
    sys.exit(main())

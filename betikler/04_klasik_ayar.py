"""Klasik yöntemlerin (Wiener, TV, NLM) parametrelerini doğrulama bloklarında ızgara aramasıyla seçer.

Yalnızca doğrulama sahnesinin 256×256 blokları kullanılır (test bloklarına dokunulmaz).
Ölçüt: blok ortalaması PSNR. Bir yöntemin tüm ızgarası süre bütçesini aşarsa ızgara, sabit
tohumla seçilen bir blok alt kümesinde taranır ve bu alt küme JSON'a kaydedilir.
Çıktı: sonuclar/klasik_ayar.json

Kullanım:  python betikler/04_klasik_ayar.py [--sure-butcesi 300] [--tohum 0] [--en-fazla-blok N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gurultu.klasik import IZGARA, ayar_kaydet, ayarla  # noqa: E402
from gurultu.veri import SONUC, bloklar, bolunme_yukle, to_float  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sure-butcesi", type=float, default=300.0,
                    help="yöntem başına ızgara süresi üst sınırı (sn); aşılırsa alt küme kullanılır")
    ap.add_argument("--tohum", type=int, default=0, help="alt küme seçimi için tohum")
    ap.add_argument("--en-fazla-blok", type=int, default=None, help="görüntü başına en fazla blok (deneme)")
    ap.add_argument("--cikti", type=Path, default=SONUC / "klasik_ayar.json")
    a = ap.parse_args()

    t0 = time.time()
    bolunme = bolunme_yukle()
    adlar = list(bolunme["dogrulama"])
    if not adlar:
        print("HATA: doğrulama kümesi boş.")
        return 1
    g8, t8, gidx = bloklar(adlar, en_fazla=a.en_fazla_blok)
    blok_no = [int((gidx[:i] == gidx[i]).sum()) for i in range(len(gidx))]
    kimlikler = [f"{adlar[gi]}#{bn}" for gi, bn in zip(gidx, blok_no)]
    print(f"Bölünme: {bolunme.get('kaynak', '?')}  |  doğrulama: {len(adlar)} görüntü, {len(g8)} blok")
    print("Izgara: " + "; ".join(f"{y}: " + ", ".join(f"{p}={v}" for p, v in d.items())
                                 for y, d in IZGARA.items()))

    ayar = ayarla(to_float(g8), to_float(t8), sure_butcesi_sn=a.sure_butcesi, tohum=a.tohum,
                  kimlikler=kimlikler)
    ayar["bolunme_kaynagi"] = bolunme.get("kaynak", "?")
    ayar["dogrulama_goruntuleri"] = adlar
    ayar_kaydet(ayar, a.cikti)

    print("\nÖzet (doğrulama, tüm bloklar):")
    print(f"  {'Gürültülü girdi':16s} PSNR {ayar['girdi_psnr']:.3f} dB  SSIM {ayar['girdi_ssim']:.4f}")
    for ad, d in ayar["yontemler"].items():
        alt = d["alt_kume"]
        print(f"  {ad:16s} {d['parametreler']}  PSNR {d['dogrulama_psnr']:.3f} dB  "
              f"SSIM {d['dogrulama_ssim']:.4f}  {d['ms_blok_sigma_dahil']:.1f} ms/blok (σ̂ dahil)  "
              f"ızgara {d['izgara_sure_sn']:.0f} sn"
              + (f", alt küme {alt['blok_sayisi']} blok" if alt["kullanildi"] else "")
              + (f"  [ızgara sınırında: {d['izgara_sinirinda']}]" if d["izgara_sinirinda"] else ""))
    print(f"Kaydedildi: {a.cikti}  ({time.time() - t0:.0f} sn)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

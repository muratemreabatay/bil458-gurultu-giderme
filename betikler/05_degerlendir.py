"""Test değerlendirmesi ve istatistik tabloları.

Tüm yöntemler (Gürültülü girdi, ayarlı Wiener/TV/NLM, bulunan DnCNN modelleri) test bloklarında
değerlendirilir; eksik modeller uyarıyla atlanır. Tahminler diske yazılmaz.

Çıktılar (--cikti, varsayılan sonuclar/):
  test_sonuclari.csv, parlaklik_doku.csv, degerlendirme_bilgi.json
  tablolar/ozet_tablo.csv + .md, wilcoxon.csv + .md, acik_kapama.csv, en_kotu_ornekler.csv

Kullanım:  python betikler/05_degerlendir.py [--model-klasoru DIR] [--cikti DIR] [--cihaz mps]
                                             [--en-fazla-goruntu N] [--en-fazla-blok N]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from gurultu.analiz import (CIFTLER, acik_kapama, degerlendir_hepsi, en_kotu_ornekler,  # noqa: E402
                            ozet_tablo, ozet_tablo_metin, wilcoxon_tablosu, wilcoxon_tablosu_metin)
from gurultu.veri import SONUC  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Test değerlendirmesi (TASARIM.md Bölüm 6)")
    ap.add_argument("--model-klasoru", type=Path, default=SONUC / "modeller")
    ap.add_argument("--klasik-ayar", type=Path, default=SONUC / "klasik_ayar.json")
    ap.add_argument("--cikti", type=Path, default=SONUC)
    ap.add_argument("--cihaz", default=None, help="mps / cuda / cpu (varsayılan: kullanılabilir ilk GPU)")
    ap.add_argument("--yigin", type=int, default=8)
    ap.add_argument("--en-fazla-goruntu", type=int, default=None, help="deneme için görüntü sınırı")
    ap.add_argument("--en-fazla-blok", type=int, default=None, help="deneme için görüntü başına blok sınırı")
    a = ap.parse_args()

    df = degerlendir_hepsi(model_klasoru=a.model_klasoru, klasik_ayar_yolu=a.klasik_ayar,
                           cikti_klasoru=a.cikti, cihaz=a.cihaz, yigin=a.yigin,
                           en_fazla_goruntu=a.en_fazla_goruntu, en_fazla_blok=a.en_fazla_blok)

    tablo_klasoru = a.cikti / "tablolar"
    tablo_klasoru.mkdir(parents=True, exist_ok=True)

    ozet = ozet_tablo(df)
    ozet.to_csv(tablo_klasoru / "ozet_tablo.csv", index=False, float_format="%.6f")
    (tablo_klasoru / "ozet_tablo.md").write_text(ozet_tablo_metin(ozet) + "\n", encoding="utf-8")

    with warnings.catch_warnings(record=True) as uyarilar:
        warnings.simplefilter("always")
        wil = wilcoxon_tablosu(df, CIFTLER)
    for u in uyarilar:
        print(f"UYARI: {u.message}")
    wil.to_csv(tablo_klasoru / "wilcoxon.csv", index=False, float_format="%.6g")
    (tablo_klasoru / "wilcoxon.md").write_text(wilcoxon_tablosu_metin(wil) + "\n", encoding="utf-8")

    acik = acik_kapama(ozet, df)
    if len(acik):
        acik.to_csv(tablo_klasoru / "acik_kapama.csv", index=False, float_format="%.6f")

    kotu = []
    for et in ("PGC", "Gercek", "G", "TV"):  # TV: doğrulamada en iyi klasik yöntem
        if et in set(df["etiket"]):
            for olcut in ("psnr", "kazanc"):
                kotu.append(en_kotu_ornekler(df, et, n=5, olcut=olcut))
    if kotu:
        pd.concat(kotu).to_csv(tablo_klasoru / "en_kotu_ornekler.csv", index=False, float_format="%.6f")

    # --- konsol özeti ---
    pd.set_option("display.width", 160)
    print("\nÖzet (görüntü ortalaması → tohum ortalaması ± std):")
    print(ozet[["ad", "tohum_sayisi", "psnr_ort", "psnr_std", "ssim_ort", "ssim_std", "sure_ms_ort", "sure_ms_medyan"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nWilcoxon (Holm):")
    sutun = [s for s in ("ad_A", "ad_B", "n", "medyan_fark", "p", "p_holm", "anlamli") if s in wil.columns]
    print(wil[sutun].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if len(acik):
        print("\nAçık kapama oranı (12):")
        print(acik.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nTablolar: {tablo_klasoru}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Rapor şekillerini üretir (TASARIM.md Bölüm 6) → sonuclar/sekiller/*.png (300 dpi).

  Şekil 1  akış diyagramı                         (her zaman)
  Şekil 2  NLF uyumu                              (veri/gurultu_parametreleri.json)
  Şekil 3  öz-ilinti: gerçek vs model             (aynı dosya)
  Şekil 4  gürültü örnekleri (Gerçek/G/GC/PG/PGC) (aynı dosya)
  Şekil 5  öğrenme eğrileri                       (sonuclar/loglar/egitim_*.json)
  Şekil 6  sonuç çubukları                        (test_sonuclari.csv)
  Şekil 7  parlaklık/doku eğrileri                (parlaklik_doku.csv)
  Şekil 8  nitel karşılaştırma                    (test_sonuclari.csv + modeller + klasik_ayar.json)
  Şekil 9  en kötü 5 örnek                        (aynı)
Girdisi olmayan şekil uyarıyla atlanır. Nitel şekiller için gereken birkaç tahmin anlık üretilir.

Kullanım:  python betikler/06_sekiller.py [--sonuc DIR] [--model-klasoru DIR] [--log-klasoru DIR]
                                          [--sekil-klasoru DIR] [--parametreler JSON] [--en-kotu-yontem PGC]
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ekransız çizim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gurultu import cizim  # noqa: E402
from gurultu.analiz import (GIRDI, cihaz_sec, dncnn_yukle, en_kotu_ornekler, etiket_olustur,  # noqa: E402
                            modelleri_bul, ornek_tahminleri, ozet_tablo)
from gurultu.klasik import ayar_yukle, secilen_parametreler  # noqa: E402
from gurultu.metrik import psnr, ssim  # noqa: E402
from gurultu.veri import SONUC, VERI, demo_kirpinti, kutu_istatistikleri, meta_tablosu, to_float  # noqa: E402

ISIK = {"L": "düşük ışık", "N": "normal ışık", "H": "yüksek ışık"}


def _parametreler(yol: Path):
    from gurultu.gurultu_modeli import parametreleri_yukle
    if not yol.exists():
        raise FileNotFoundError(f"{yol} yok (önce 02_bolunme_ve_parametreler.py)")
    return parametreleri_yukle(yol)


def sekil2(p, meta, klasor):
    from gurultu.gurultu_modeli import kutu_varyanslari
    adlar = [a for a in p["goruntuler"] if a in meta.index]
    adlar = sorted(adlar, key=lambda a: (meta.loc[a, "iso"], a))
    secim = sorted({adlar[int(round(q * (len(adlar) - 1)))] for q in (0, 1 / 3, 2 / 3, 1)},
                   key=lambda a: meta.loc[a, "iso"])
    ornekler = []
    for ad in secim:
        l, v, _, gecerli = kutu_varyanslari(**kutu_istatistikleri(ad))
        g = p["goruntuler"][ad]
        m = meta.loc[ad]
        ornekler.append({"baslik": f"{m['telefon']}, ISO {int(m['iso'])}, {ISIK.get(m['parlaklik'], m['parlaklik'])}",
                         "l": l, "v": v, "gecerli": gecerli, "a": g["a"], "b": g["b"], "r2": g["r2"]})
    return cizim.sekil_nlf_uyumu(ornekler, klasor)


def sekil3(p, klasor):
    satirlar = [{"baslik": "sRGB alanı (GC)", "R": p["R_srgb"], "rho": p["h_ozilinti_srgb"], "C": p["C_srgb"],
                 "hata": p["cekirdek_uyum_hatasi"]["srgb"]},
                {"baslik": "Doğrusal alan (PGC)", "R": p["R_lin"], "rho": p["h_ozilinti_lin"], "C": p["C_lin"],
                 "hata": p["cekirdek_uyum_hatasi"]["lin"]}]
    return cizim.sekil_ozilinti(satirlar, klasor)


def _duz_bolge(temiz: np.ndarray, boy: int = 96, adim: int = 32) -> tuple[int, int]:
    """Orta parlaklıkta (luma 0,25–0,75) en düz (en düşük Sobel enerjili) pencerenin sol üst köşesi."""
    from gurultu.analiz import luma, sobel_buyuklugu
    Y = luma(temiz)
    G = sobel_buyuklugu(Y)
    adaylar = []
    for i in range(0, Y.shape[0] - boy + 1, adim):
        for j in range(0, Y.shape[1] - boy + 1, adim):
            ort = Y[i:i + boy, j:j + boy].mean()
            adaylar.append((0 if 0.25 <= ort <= 0.75 else 1, G[i:i + boy, j:j + boy].mean(), i, j))
    _, _, i, j = min(adaylar)
    return i, j


def sekil4(p, meta, klasor):
    from gurultu.gurultu_modeli import kosul_cekirdegi, sentetik_ornek_np
    adlar = [a for a in p["goruntuler"] if a in meta.index]
    # gürültü yapısının iyi göründüğü örnek: eğitim görüntüleri içinde en yüksek σ'nın %80 dilimi
    adlar = sorted(adlar, key=lambda a: (p["goruntuler"][a]["sigma"], a))
    ad = adlar[int(round(0.8 * (len(adlar) - 1)))]
    g8, t8 = demo_kirpinti(ad)
    x_tam, y_tam = to_float(t8), to_float(g8)
    i, j = _duz_bolge(x_tam)
    x = x_tam[i:i + 96, j:j + 96]
    gur = {"Gercek": y_tam[i:i + 96, j:j + 96]}
    g = p["goruntuler"][ad]
    for k in ("G", "GC", "PG", "PGC"):
        h, L = kosul_cekirdegi(p, k)
        gur[k] = sentetik_ornek_np(x, k, sigma=g["sigma"], a=g["a"], b=g["b"], h=h, L=L, tohum=0)
    m = meta.loc[ad]
    return cizim.sekil_gurultu_ornekleri(
        x, gur, klasor, baslik=f"{ad} ({m['telefon']}, ISO {int(m['iso'])}), 96×96 kırpıntı; "
                               "sentetik gürültüler bu görüntünün kendi parametreleriyle")


def sekil5(log_klasoru, klasor):
    loglar = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(log_klasoru).glob("egitim_*_d*_s*.json"))]
    if not loglar:
        raise FileNotFoundError(f"{log_klasoru} içinde eğitim logu yok")
    return cizim.sekil_ogrenme_egrileri(loglar, klasor)


def _modeller(model_klasoru, cihaz) -> dict:
    """Her etiket için en küçük tohumlu model (nitel şekiller için)."""
    bulunan, _ = modelleri_bul(model_klasoru, yaz=None)
    secilen = {}
    for m in sorted(bulunan, key=lambda m: m["tohum"]):
        et = etiket_olustur("DnCNN", m["kosul"], m["derinlik"])
        if et not in secilen:
            secilen[et] = (m["tohum"], dncnn_yukle(m["yol"], cihaz))
    return secilen


def _blok_basligi(meta, ad, blok):
    m = meta.loc[ad]
    return f"{m['telefon']}, ISO {int(m['iso'])}\n{ISIK.get(m['parlaklik'], m['parlaklik'])}, blok {blok}"


def sekil8(df, meta, modeller, klasik_param, cihaz, klasor):
    girdi = df[df["etiket"] == GIRDI].reset_index(drop=True)
    q25, q50 = girdi["psnr"].quantile([0.25, 0.5])
    dusuk = girdi[girdi["parlaklik"] == "L"] if (girdi["parlaklik"] == "L").any() else girdi
    a = dusuk.iloc[(dusuk["psnr"] - q25).abs().argsort().iloc[0]]
    digeri = girdi[girdi["goruntu"] != a["goruntu"]]
    b = digeri.iloc[(digeri["psnr"] - q50).abs().argsort().iloc[0]]
    nets = {et: net for et, (_, net) in modeller.items() if "_d" not in et}
    ornekler = []
    for s in (a, b):
        g = ornek_tahminleri(s["goruntu"], int(s["blok"]), nets, klasik_param, cihaz)
        olc = {et: (psnr(im, g["Temiz"]), ssim(im, g["Temiz"])) for et, im in g.items() if et != "Temiz"}
        ornekler.append({"baslik": _blok_basligi(meta, s["goruntu"], int(s["blok"])), "goruntuler": g,
                         "olcumler": olc})
    tohumlar = sorted({t for t, _ in modeller.values()})
    print(f"  Şekil 8 blokları: {a['goruntu']}#{int(a['blok'])}, {b['goruntu']}#{int(b['blok'])} "
          f"(DnCNN tohum {tohumlar})")
    return cizim.sekil_nitel(ornekler, klasor)


def sekil9(df, meta, modeller, etiket, cihaz, klasor):
    from gurultu.analiz import dncnn_uygula
    from gurultu.metrik import nicemle
    from gurultu.veri import bloklar
    if etiket not in modeller:
        adaylar = [e for e in ("PGC", "Gercek", "G", "PG", "GC") if e in modeller]
        if not adaylar:
            raise RuntimeError("DnCNN modeli yok")
        print(f"  UYARI: {etiket} modeli yok, en kötü örnekler {adaylar[0]} için çiziliyor")
        etiket = adaylar[0]
    kotu = en_kotu_ornekler(df, etiket, n=5, olcut="psnr")
    tohum, net = modeller[etiket]
    satirlar = []
    for _, s in kotu.iterrows():
        g8, t8, _ = bloklar([s["goruntu"]])
        y, x = to_float(g8[int(s["blok"])]), to_float(t8[int(s["blok"])])
        x_hat = nicemle(dncnn_uygula(net, y[None], cihaz)[0])
        satirlar.append({"y": y, "x": x, "x_hat": x_hat, "psnr": psnr(x_hat, x), "girdi_psnr": psnr(y, x),
                         "baslik": _blok_basligi(meta, s["goruntu"], int(s["blok"]))})
    print(f"  Şekil 9: {etiket} (görüntülenen tahmin tohum {tohum}), bloklar: "
          + ", ".join(f"{r.goruntu}#{int(r.blok)}" for r in kotu.itertuples()))
    return cizim.sekil_en_kotu(satirlar, etiket, klasor)


def main() -> int:
    ap = argparse.ArgumentParser(description="Rapor şekilleri")
    ap.add_argument("--sonuc", type=Path, default=SONUC, help="test_sonuclari.csv ve parlaklik_doku.csv klasörü")
    ap.add_argument("--model-klasoru", type=Path, default=SONUC / "modeller")
    ap.add_argument("--log-klasoru", type=Path, default=SONUC / "loglar")
    ap.add_argument("--klasik-ayar", type=Path, default=SONUC / "klasik_ayar.json")
    ap.add_argument("--parametreler", type=Path, default=VERI / "gurultu_parametreleri.json")
    ap.add_argument("--sekil-klasoru", type=Path, default=SONUC / "sekiller")
    ap.add_argument("--en-kotu-yontem", default="PGC")
    ap.add_argument("--cihaz", default=None)
    ap.add_argument("--sekiller", default="1,2,3,4,5,6,7,8,9", help="çizilecek şekil numaraları")
    a = ap.parse_args()
    istenen = {int(s) for s in a.sekiller.split(",") if s.strip()}
    klasor = a.sekil_klasoru
    cihaz = cihaz_sec(a.cihaz)
    meta = meta_tablosu().set_index("ad")

    onbellek: dict = {}

    def parametreler():
        if "p" not in onbellek:
            onbellek["p"] = _parametreler(a.parametreler)
        return onbellek["p"]

    def sonuc_tablosu():
        if "df" not in onbellek:
            yol = a.sonuc / "test_sonuclari.csv"
            if not yol.exists():
                raise FileNotFoundError(f"{yol} yok (önce 05_degerlendir.py)")
            onbellek["df"] = pd.read_csv(yol, dtype={"telefon": str, "parlaklik": str, "kosul": str},
                                         keep_default_na=False)
        return onbellek["df"]

    def modeller():
        if "m" not in onbellek:
            onbellek["m"] = _modeller(a.model_klasoru, cihaz)
            if not onbellek["m"]:
                raise FileNotFoundError(f"{a.model_klasoru} içinde model yok")
        return onbellek["m"]

    def klasik():
        return secilen_parametreler(ayar_yukle(a.klasik_ayar)) if a.klasik_ayar.exists() else {}

    isler = {
        1: ("akış diyagramı", lambda: cizim.sekil_akis_diyagrami(klasor)),
        2: ("NLF uyumu", lambda: sekil2(parametreler(), meta, klasor)),
        3: ("öz-ilinti", lambda: sekil3(parametreler(), klasor)),
        4: ("gürültü örnekleri", lambda: sekil4(parametreler(), meta, klasor)),
        5: ("öğrenme eğrileri", lambda: sekil5(a.log_klasoru, klasor)),
        6: ("sonuç çubukları", lambda: cizim.sekil_sonuclar(ozet_tablo(sonuc_tablosu()), klasor)),
        7: ("parlaklık/doku", lambda: cizim.sekil_parlaklik_doku(pd.read_csv(a.sonuc / "parlaklik_doku.csv"), klasor)),
        8: ("nitel karşılaştırma", lambda: sekil8(sonuc_tablosu(), meta, modeller(), klasik(), cihaz, klasor)),
        9: ("en kötü örnekler", lambda: sekil9(sonuc_tablosu(), meta, modeller(), a.en_kotu_yontem, cihaz, klasor)),
    }
    uretilen, atlanan = [], []
    for no, (ad, fn) in isler.items():
        if no not in istenen:
            continue
        try:
            yol = fn()
            uretilen.append(yol)
            print(f"Şekil {no} ({ad}): {yol}")
        except (FileNotFoundError, KeyError, RuntimeError) as e:
            atlanan.append(no)
            print(f"UYARI: Şekil {no} ({ad}) atlandı: {e}")
        except Exception:  # beklenmeyen hata: ayrıntıyı göster, diğer şekillere devam et
            atlanan.append(no)
            print(f"HATA: Şekil {no} ({ad}) çizilemedi:")
            traceback.print_exc()
    print(f"\n{len(uretilen)} şekil üretildi, {len(atlanan)} atlandı {atlanan if atlanan else ''} → {klasor}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

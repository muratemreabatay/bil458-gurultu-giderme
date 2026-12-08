"""Bölünmeyi denetler ve gürültü parametrelerini YALNIZCA eğitim görüntülerinden kestirir.

  * veri/bolunme.json'u (kesin, sahne bazlı: eğitim 1–5, 9, 10 / doğrulama 6 / test 7, 8) okur, ona dokunmaz
    (bu betik bolunme.json YAZMAZ).
  * Sahne sızıntısı denetimi: bir sahne birden fazla kümede olmamalı.
  * gurultu_modeli.parametreleri_kestir → veri/gurultu_parametreleri.json
  * Özet: σ dağılımı, a/b aralıkları, uydurma R², öz-ilinti ve kanal korelasyonu, çekirdek uyum hatası,
    sentetik gürültünün gücünün gerçek gürültüyle karşılaştırması (aynı eğitim yamalarında sRGB std oranı).

Kullanım:  python betikler/02_bolunme_ve_parametreler.py [--cikti YOL]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))

import numpy as np  # noqa: E402

from gurultu.gurultu_modeli import (PARAMETRE_DOSYASI, SENTETIK_KOSULLAR, goruntu_parametre_dizileri,  # noqa: E402
                                    kosul_cekirdegi, parametreleri_kaydet, parametreleri_kestir,
                                    sentetik_ornek_np)
from gurultu.veri import bolunme_yukle, egitim_yamalari, meta_tablosu  # noqa: E402


def bolunme_denetle(b: dict) -> None:
    """Küme boyutlarını, sahneleri ve sahne sızıntısını yazdırır; sızıntı varsa hata verir."""
    df = meta_tablosu().set_index("ad")
    print(f"Bölünme kaynağı: {b.get('kaynak')}  (toplam işlenmiş görüntü: {len(df)})")
    sahne_kume = {}
    for kume in ("egitim", "dogrulama", "test"):
        adlar = b[kume]
        eksik = [a for a in adlar if a not in df.index]
        if eksik:
            raise SystemExit(f"HATA: {kume} kümesinde işlenmemiş {len(eksik)} görüntü var (ör. {eksik[0]}).")
        alt = df.loc[adlar]
        sahneler = sorted(alt["sahne"].unique().tolist())
        for s in sahneler:
            sahne_kume.setdefault(s, set()).add(kume)
        telefon = alt["telefon"].value_counts().to_dict()
        print(f"  {kume:10s}: {len(adlar):3d} görüntü, sahneler {sahneler}, telefonlar {telefon}, "
              f"girdi PSNR medyan {alt['girdi_psnr'].median():.2f} dB")
    sizinti = {s: k for s, k in sahne_kume.items() if len(k) > 1}
    if sizinti:
        raise SystemExit(f"HATA: sahne sızıntısı: {sizinti}")
    print("  Sahne sızıntısı yok.")


def _dagilim(v) -> str:
    v = np.asarray(v, float)
    q = np.percentile(v, [0, 25, 50, 75, 100])
    return f"min {q[0]:.3g}  Ç1 {q[1]:.3g}  medyan {q[2]:.3g}  Ç3 {q[3]:.3g}  maks {q[4]:.3g}"


def _matris(M: np.ndarray, ad: str, yaricap: int | None = None) -> None:
    M = np.asarray(M)
    if yaricap is not None:
        c = M.shape[0] // 2
        M = M[c - yaricap:c + yaricap + 1, c - yaricap:c + yaricap + 1]
    print(f"  {ad}:")
    for satir in M:
        print("    " + " ".join(f"{v:7.3f}" for v in satir))


def ozet_yazdir(p: dict) -> None:
    """Kestirilen parametrelerin sayısal özeti."""
    g = p["goruntuler"]
    sig = np.array([d["sigma"] for d in g.values()])
    a = np.array([d["a"] for d in g.values()]); b = np.array([d["b"] for d in g.values()])
    r2 = np.array([d["r2"] for d in g.values()], float)
    print(f"\nGörüntü başına parametreler ({len(g)} eğitim görüntüsü)")
    print(f"  σ_i (sRGB, [0,1])     : {_dagilim(sig)}")
    print(f"  σ_i (8 bit birimi)    : {_dagilim(sig * 255)}")
    for c, kanal in enumerate("RGB"):
        print(f"  a[{kanal}]                 : {_dagilim(a[:, c])}")
    for c, kanal in enumerate("RGB"):
        print(f"  b[{kanal}]                 : {_dagilim(b[:, c])}")
    print(f"  b = 0 olan kanal oranı: {np.mean(b == 0):.2%}")
    for c, kanal in enumerate("RGB"):
        print(f"  R²[{kanal}]                : {_dagilim(r2[:, c])}")
    print(f"  R² > 0.9 oranı        : {np.nanmean(r2 > 0.9):.2%},  R² > 0.7 oranı: {np.nanmean(r2 > 0.7):.2%}")
    print("\nGlobal ilişki parametreleri (r = 4, k = 9)")
    for alan in ("srgb", "lin"):
        print(f" [{alan}]  normalize artık varyansı (≈1 beklenir): {p['z_varyans'][alan]:.3f}")
        _matris(p[f"R_{alan}"], f"R_{alan} (|Δ| ≤ 2)", 2)
        _matris(p[f"C_{alan}"], f"C_{alan}")
        _matris(p[f"h_{alan}"], f"h_{alan} (merkez 5×5)", 2)
        print(f"  çekirdek uyum hatası: maks |ρ_h − R| = {p['cekirdek_uyum_hatasi'][alan]:.4f}, "
              f"RMSE = {p['cekirdek_uyum_rmse'][alan]:.4f}")


def guc_denetimi(p: dict, adlar: list[str], yama_say: int = 40) -> None:
    """Her eğitim görüntüsünün ilk `yama_say` yamasında sentetik ve gerçek artığın sRGB std oranı.

    Koşulların yalnızca yapıda ayrışıp güçte ayrışmadığını denetler (oran ≈ 1 beklenir).
    """
    diz = goruntu_parametre_dizileri(p, adlar)
    oranlar = {k: [] for k in SENTETIK_KOSULLAR}
    for i, ad in enumerate(adlar):
        g, t, _ = egitim_yamalari([ad])
        g, t = g[:yama_say], t[:yama_say]
        gercek_std = (g.astype(np.float32) - t.astype(np.float32)).std() / 255
        for kosul in SENTETIK_KOSULLAR:
            h, L = kosul_cekirdegi(p, kosul)
            y = sentetik_ornek_np(t, kosul, sigma=diz["sigma"][i], a=diz["a"][i], b=diz["b"][i],
                                  h=h, L=L, tohum=i)
            oranlar[kosul].append(float((y - t / 255.0).std() / gercek_std))
    print(f"\nSentetik / gerçek artık std oranı (sRGB; görüntü başına {yama_say} eğitim yaması)")
    for kosul, v in oranlar.items():
        print(f"  {kosul:4s}: {_dagilim(v)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cikti", type=Path, default=PARAMETRE_DOSYASI, help="parametre JSON yolu")
    ap.add_argument("--guc_yama", type=int, default=40, help="güç denetiminde görüntü başına yama (0 = atla)")
    arg = ap.parse_args()

    t0 = time.time()
    b = bolunme_yukle()
    bolunme_denetle(b)
    print(f"\nParametreler {len(b['egitim'])} eğitim görüntüsünden kestiriliyor...", flush=True)
    p = parametreleri_kestir(b["egitim"], bolunme_kaynagi=b.get("kaynak", "bilinmiyor"))
    yol = parametreleri_kaydet(p, arg.cikti)
    ozet_yazdir(p)
    if arg.guc_yama > 0:
        guc_denetimi(p, b["egitim"], arg.guc_yama)
    print(f"\nYazıldı: {yol}  ({time.time() - t0:.0f} sn)")


if __name__ == "__main__":
    main()

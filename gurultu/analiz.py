"""Test değerlendirmesi ve istatistiksel analiz (TASARIM.md Bölüm 6).

* DnCNN modellerini yükleyip bloklara uygulama (MPS/CPU), çalışma süresi ölçümü
* ``degerlendir_hepsi``: tüm yöntemleri test bloklarında değerlendirir → test_sonuclari.csv
  (satır = yöntem × koşul × derinlik × tohum × görüntü × blok; psnr, ssim, sure_ms)
* ``ozet_tablo``: görüntü ortalaması → tohum ortalaması ± std (klasikler deterministik, std = 0)
* ``wilcoxon_tablosu``: görüntü başına (tohum ortalamalı) PSNR'de eşleştirilmiş iki yönlü
  Wilcoxon işaretli sıralar testi, Holm düzeltmesi
* ``parlaklik_doku_analizi``: temiz luma'nın 8 sabit aralığı ve Sobel büyüklüğünün 8 nicel
  aralığı için yöntem başına PSNR
* ``en_kotu_ornekler``, ``acik_kapama`` (Denklem 12)

Büyük tahmin dizileri diske yazılmaz; yalnız metrikler (CSV/JSON) kaydedilir.
İçe aktarıldığında hiçbir iş yapmaz.
"""
from __future__ import annotations

import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage, stats

from gurultu.klasik import ayar_yukle, secilen_parametreler, uygula
from gurultu.metrik import nicemle, psnr, ssim, sure_olc
from gurultu.model import kayittan_yukle, mac_sayisi, parametre_sayisi
from gurultu.veri import SONUC, bloklar, bolunme_yukle, meta_tablosu, to_float

# ----------------------------------------------------------------- sabitler
KOSULLAR = ("G", "GC", "PG", "PGC", "Gercek")
TOHUMLAR = (0, 1, 2)
KLASIKLER = ("Wiener", "TV", "NLM")
GIRDI = "Girdi"                 # etiket
GIRDI_YONTEM = "Gürültülü girdi"  # yöntem adı (hiçbir şey yapmama)
DETERMINISTIK_TOHUM = -1        # klasik yöntemler ve girdi için tohum sütunu
BEKLENEN_MODELLER = ([(k, 17, s) for k in KOSULLAR for s in TOHUMLAR]
                     + [(k, 8, s) for k in ("G", "Gercek") for s in TOHUMLAR])
# H1: Gercek–G; H2: bileşenler; klasik karşılaştırma doğrulamada en iyi klasik yöntem (TV) ile;
# ablasyon: derinlik. Holm düzeltmesi bu ailenin tamamı üzerinde uygulanır.
CIFTLER = [("Gercek", "G"), ("PG", "G"), ("GC", "G"), ("PGC", "G"), ("PGC", "PG"),
           ("PGC", "GC"), ("Gercek", "PGC"), ("G", "TV"), ("PGC", "TV"), ("Gercek", "TV"),
           ("G_d8", "G_d17"), ("Gercek_d8", "Gercek_d17")]
ETIKET_SIRASI = ["Girdi", "Wiener", "TV", "NLM", "G", "GC", "PG", "PGC", "Gercek",
                 "G_d8", "Gercek_d8"]
GORUNEN_AD = {"Girdi": "Gürültülü girdi", "Wiener": "Wiener", "TV": "TV", "NLM": "NLM",
              "G": "DnCNN-G", "GC": "DnCNN-GC", "PG": "DnCNN-PG", "PGC": "DnCNN-PGC",
              "Gercek": "DnCNN-Gerçek", "G_d8": "DnCNN-G (D=8)",
              "Gercek_d8": "DnCNN-Gerçek (D=8)"}
N_KUTU = 8
PARLAKLIK_SINIRLARI = np.linspace(0.0, 1.0, N_KUTU + 1)   # temiz luma için 8 sabit aralık
LUMA_AGIRLIK = np.array([0.299, 0.587, 0.114])            # ITU-R BT.601, sRGB değerleri üzerinde


# ------------------------------------------------------------ yardımcılar
def etiket_olustur(yontem: str, kosul: str | None = None, derinlik: int | None = None) -> str:
    """Satır etiketi: DnCNN-17 için koşul adı (ör. 'PGC'), DnCNN-8 için 'G_d8', diğerleri yöntem adı."""
    if yontem == "DnCNN":
        return kosul if int(derinlik) == 17 else f"{kosul}_d{int(derinlik)}"
    if yontem == GIRDI_YONTEM:
        return GIRDI
    return yontem


def etiket_normalle(etiket: str) -> str:
    """'G_d17' → 'G' (varsayılan derinlik 17); diğerleri aynen."""
    return etiket[:-4] if etiket.endswith("_d17") else etiket


def gorunen_ad(etiket: str) -> str:
    """Tablo ve şekillerde kullanılan Türkçe ad."""
    e = etiket_normalle(etiket)
    return GORUNEN_AD.get(e, e)


def cihaz_sec(tercih: str | None = None) -> str:
    """Tercih verilmemişse MPS → CUDA → CPU sırasıyla ilk kullanılabilir cihaz."""
    if tercih:
        return tercih
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def model_yolu(klasor, kosul: str, derinlik: int, tohum: int) -> Path:
    """sonuclar/modeller/{kosul}_d{derinlik}_s{tohum}.pt"""
    return Path(klasor) / f"{kosul}_d{derinlik}_s{tohum}.pt"


def modelleri_bul(klasor, beklenen=BEKLENEN_MODELLER, yaz=print) -> tuple[list[dict], list[str]]:
    """Beklenen model dosyalarını arar; eksikleri uyarıyla bildirir.

    Dönüş: (bulunan [{kosul, derinlik, tohum, yol}], eksik dosya adları).
    """
    bulunan, eksik = [], []
    for kosul, derinlik, tohum in beklenen:
        yol = model_yolu(klasor, kosul, derinlik, tohum)
        if yol.exists():
            bulunan.append({"kosul": kosul, "derinlik": derinlik, "tohum": tohum, "yol": yol})
        else:
            eksik.append(yol.name)
    if eksik and yaz:
        yaz(f"UYARI: {len(eksik)}/{len(beklenen)} model bulunamadı, atlanıyor: {', '.join(eksik)}")
    return bulunan, eksik


def dncnn_yukle(yol, cihaz: str = "cpu") -> torch.nn.Module:
    """Kayıtlı DnCNN'i (state_dict + yapılandırma) yükler, eval kipinde ``cihaz``a taşır."""
    return kayittan_yukle(yol, cihaz)


@torch.no_grad()
def dncnn_uygula(model: torch.nn.Module, bloklar_float: np.ndarray, cihaz: str, yigin: int = 8,
                 sure_dondur: bool = False):
    """(9) x̂ = y − f_θ(y) çıkarımı; bloklar [N,H,W,3] float [0,1].

    Dönüş: x̂ [N,H,W,3] float32, [0,1]'e kırpılmış. ``sure_dondur=True`` ise ayrıca blok başına
    ms dizisi [N] (her yığının süresi, CPU↔GPU aktarımı dahil, yığındaki bloklara bölünür).
    """
    model.eval()
    n = len(bloklar_float)
    cikti = np.empty_like(np.asarray(bloklar_float, dtype=np.float32))
    sureler = np.zeros(n)
    for bas in range(0, n, yigin):
        parca = np.ascontiguousarray(bloklar_float[bas:bas + yigin], dtype=np.float32)

        def _calistir():
            t = torch.from_numpy(parca).permute(0, 3, 1, 2).to(cihaz)
            return model(t).clamp_(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()

        sonuc, ms = sure_olc(_calistir, cihaz=cihaz)
        cikti[bas:bas + len(parca)] = sonuc
        sureler[bas:bas + len(parca)] = ms / len(parca)
    return (cikti, sureler) if sure_dondur else cikti


# ---------------------------------------------------- parlaklık ve doku
def luma(x: np.ndarray) -> np.ndarray:
    """Temiz sRGB görüntünün parlaklığı Y = 0.299R + 0.587G + 0.114B, [...,H,W]."""
    return np.asarray(x, np.float32) @ LUMA_AGIRLIK.astype(np.float32)


def sobel_buyuklugu(Y: np.ndarray) -> np.ndarray:
    """Luma'nın Sobel gradyan büyüklüğü √(gx² + gy²); [H,W] ya da [N,H,W] (görüntü başına ayrı)."""
    Y = np.asarray(Y, np.float32)
    if Y.ndim == 3:
        return np.stack([sobel_buyuklugu(y) for y in Y])
    gx = ndimage.sobel(Y, axis=1, mode="reflect")
    gy = ndimage.sobel(Y, axis=0, mode="reflect")
    return np.hypot(gx, gy)


def parlaklik_kutusu(Y: np.ndarray) -> np.ndarray:
    """Luma'yı 8 sabit aralığa atar: [0,1/8), …, [7/8,1]; 1.0 son kutuya girer. int8."""
    return np.clip(np.floor(np.asarray(Y) * N_KUTU), 0, N_KUTU - 1).astype(np.int8)


def doku_sinirlari_hesapla(temiz_bloklar_listesi) -> np.ndarray:
    """Tüm test bloklarının temiz Sobel büyüklüğünden 8 nicel aralığın sınırları [9].

    İç sınırlar %12.5, %25, …, %87.5 nicelikleri; dış sınırlar 0 ve en büyük değer.
    """
    degerler = np.concatenate([sobel_buyuklugu(luma(t)).ravel() for t in temiz_bloklar_listesi])  # liste ya da üreteç
    ic = np.quantile(degerler, np.arange(1, N_KUTU) / N_KUTU)
    return np.concatenate([[0.0], ic, [float(degerler.max())]])


def doku_kutusu(G: np.ndarray, sinirlar: np.ndarray) -> np.ndarray:
    """Sobel büyüklüğünü nicel aralığa atar (iç sınırlara göre searchsorted); int8, 0..7."""
    return np.clip(np.searchsorted(sinirlar[1:-1], G, side="right"), 0, N_KUTU - 1).astype(np.int8)


def kutu_indisleri(temiz: np.ndarray, doku_sinirlari: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Temiz bloklar [N,H,W,3] için piksel başına (parlaklık kutusu, doku kutusu), her biri [N,H,W]."""
    Y = luma(temiz)
    return parlaklik_kutusu(Y), doku_kutusu(sobel_buyuklugu(Y), doku_sinirlari)


def parlaklik_doku_analizi(temiz: np.ndarray, tahmin: np.ndarray, doku_sinirlari=None,
                           kutular=None, birikim: dict | None = None) -> dict:
    """Piksel kare hatalarını parlaklık ve doku kutularına göre biriktirir.

    Piksel hatası kanal ortalaması e(p) = mean_c (x̂_c(p) − x_c(p))². Kutu başına SSE ve piksel
    sayısı toplanır; PSNR_kutu = 10·log10(1 / (SSE/sayı)) (``parlaklik_doku_tablosu``).
    ``kutular`` verilmezse ``doku_sinirlari`` ile hesaplanır. ``birikim`` verilirse üzerine eklenir.
    Dönüş: {"parlaklik_sse", "parlaklik_say", "doku_sse", "doku_say"} (her biri [8]).
    """
    if birikim is None:
        birikim = {a: np.zeros(N_KUTU) for a in ("parlaklik_sse", "parlaklik_say", "doku_sse", "doku_say")}
    if kutular is None:
        if doku_sinirlari is None:
            raise ValueError("doku_sinirlari ya da kutular verilmeli")
        kutular = kutu_indisleri(temiz, doku_sinirlari)
    pk, dk = kutular
    e = ((np.asarray(tahmin, np.float64) - np.asarray(temiz, np.float64)) ** 2).mean(-1)
    for tur, k in (("parlaklik", pk), ("doku", dk)):
        birikim[f"{tur}_sse"] += np.bincount(k.ravel(), weights=e.ravel(), minlength=N_KUTU)
        birikim[f"{tur}_say"] += np.bincount(k.ravel(), minlength=N_KUTU)
    return birikim


def parlaklik_doku_tablosu(birikimler: dict, doku_sinirlari: np.ndarray) -> pd.DataFrame:
    """{(etiket, tohum): birikim} → uzun tablo (etiket, tohum, tur, kutu, alt, ust, piksel, mse, psnr)."""
    satirlar = []
    for (etiket, tohum), b in birikimler.items():
        for tur, sinir in (("parlaklik", PARLAKLIK_SINIRLARI), ("doku", doku_sinirlari)):
            say, sse = b[f"{tur}_say"], b[f"{tur}_sse"]
            for k in range(N_KUTU):
                mse = sse[k] / say[k] if say[k] > 0 else np.nan
                satirlar.append({"etiket": etiket, "tohum": tohum, "tur": tur, "kutu": k,
                                 "alt": float(sinir[k]), "ust": float(sinir[k + 1]),
                                 "piksel": int(say[k]), "mse": mse,
                                 "psnr": 10 * np.log10(1 / max(mse, 1e-10)) if say[k] > 0 else np.nan})
    return pd.DataFrame(satirlar)


# ------------------------------------------------------ ana değerlendirme
def degerlendir_hepsi(test_adlari=None, model_klasoru=None, klasik_ayar_yolu=None,
                      cikti_klasoru=None, cihaz: str | None = None, yigin: int = 8,
                      en_fazla_goruntu: int | None = None, en_fazla_blok: int | None = None,
                      kaydet: bool = True, yaz=print) -> pd.DataFrame:
    """Tüm yöntemleri test bloklarında değerlendirir.

    Yöntemler: Gürültülü girdi, ayarlı Wiener/TV/NLM (``klasik_ayar.json``), bulunan tüm DnCNN
    modelleri ({G,GC,PG,PGC,Gercek}_d17_s{0,1,2}, {G,Gercek}_d8_s{0,1,2}; eksikler uyarıyla atlanır).
    Çıktı 8 bite nicelenir, PSNR/SSIM (10) blok başına; süre ms/blok (klasiklerde σ̂ dahil, CPU;
    DnCNN'de yığın süresi / yığın boyu, aktarım dahil, ``cihaz``).
    Kaydedilenler (``cikti_klasoru``, varsayılan sonuclar/): test_sonuclari.csv,
    parlaklik_doku.csv, degerlendirme_bilgi.json. Dönüş: test_sonuclari DataFrame'i.
    """
    yaz = yaz or (lambda *a, **k: None)
    t_bas = time.perf_counter()
    cikti = Path(cikti_klasoru) if cikti_klasoru else SONUC
    model_klasoru = Path(model_klasoru) if model_klasoru else SONUC / "modeller"
    klasik_ayar_yolu = Path(klasik_ayar_yolu) if klasik_ayar_yolu else SONUC / "klasik_ayar.json"
    cihaz = cihaz_sec(cihaz)

    bolunme = bolunme_yukle()
    adlar = list(test_adlari) if test_adlari is not None else list(bolunme["test"])
    if en_fazla_goruntu:
        adlar = adlar[:en_fazla_goruntu]
    if not adlar:
        raise RuntimeError("Değerlendirilecek test görüntüsü yok.")
    meta = meta_tablosu().set_index("ad")

    # Klasik yöntem parametreleri
    if klasik_ayar_yolu.exists():
        klasik_param = secilen_parametreler(ayar_yukle(klasik_ayar_yolu))
    else:
        klasik_param = {}
        yaz(f"UYARI: {klasik_ayar_yolu} yok; klasik yöntemler atlanıyor (önce 04_klasik_ayar.py).")

    # DnCNN modelleri: yükle, ısındır (MPS çekirdek derlemesi süreye girmesin)
    bulunan, eksik = modelleri_bul(model_klasoru, yaz=yaz)
    modeller = []
    for m in bulunan:
        net = dncnn_yukle(m["yol"], cihaz)
        for _ in range(2):  # gerçek yığın boyuyla iki ısınma geçişi
            dncnn_uygula(net, np.zeros((yigin, 256, 256, 3), np.float32), cihaz, yigin)
        modeller.append({**m, "model": net, "etiket": etiket_olustur("DnCNN", m["kosul"], m["derinlik"])})
    yaz(f"Cihaz: {cihaz}  |  test görüntüsü: {len(adlar)}  |  DnCNN modeli: {len(modeller)}  |  "
        f"klasik: {', '.join(klasik_param) or '-'}")

    # Doku (Sobel) nicel sınırları: tüm test bloklarının temiz luma'sından
    doku_sinirlari = doku_sinirlari_hesapla(to_float(bloklar([ad], en_fazla=en_fazla_blok)[1]) for ad in adlar)

    satirlar: list[dict] = []
    birikimler: dict = {}

    for gi, ad in enumerate(adlar):
        t_g = time.perf_counter()
        g8, t8, _ = bloklar([ad], en_fazla=en_fazla_blok)
        y, x = to_float(g8), to_float(t8)
        kutular = kutu_indisleri(x, doku_sinirlari)
        m = meta.loc[ad]
        ortak = {"goruntu": ad, "sahne": int(m["sahne"]), "telefon": m["telefon"],
                 "iso": int(m["iso"]), "parlaklik": m["parlaklik"]}

        def ekle(yontem, kosul, derinlik, tohum, cihaz_adi, tahmin, sure_ms):
            tahmin = nicemle(tahmin)
            ps = psnr(tahmin, x, toplu=True)
            ss = ssim(tahmin, x, toplu=True)
            et = etiket_olustur(yontem, kosul, derinlik)
            for j in range(len(x)):
                satirlar.append({"yontem": yontem, "etiket": et, "kosul": kosul, "derinlik": derinlik,
                                 "tohum": tohum, **ortak, "blok": j, "psnr": ps[j], "ssim": ss[j],
                                 "sure_ms": float(sure_ms[j]), "cihaz": cihaz_adi})
            anahtar = (et, tohum)
            birikimler[anahtar] = parlaklik_doku_analizi(x, tahmin, kutular=kutular,
                                                         birikim=birikimler.get(anahtar))

        ekle(GIRDI_YONTEM, "-", 0, DETERMINISTIK_TOHUM, "-", y, np.zeros(len(y)))
        for yontem, p in klasik_param.items():
            tahmin = np.empty_like(y)
            sureler = np.zeros(len(y))
            for j in range(len(y)):
                tahmin[j], sureler[j] = sure_olc(uygula, yontem, y[j], p)  # σ̂ kestirimi dahil
            ekle(yontem, "-", 0, DETERMINISTIK_TOHUM, "cpu", tahmin, sureler)
        for md in modeller:
            tahmin, sureler = dncnn_uygula(md["model"], y, cihaz, yigin, sure_dondur=True)
            ekle("DnCNN", md["kosul"], md["derinlik"], md["tohum"], cihaz, tahmin, sureler)

        gecen = time.perf_counter() - t_bas
        kalan = (time.perf_counter() - t_g) * (len(adlar) - gi - 1)
        yaz(f"[{gi + 1:3d}/{len(adlar)}] {ad}: {len(y)} blok, {time.perf_counter() - t_g:.1f} sn "
            f"(geçen {gecen / 60:.1f} dk, kalan ≈ {kalan / 60:.1f} dk)")

    df = pd.DataFrame(satirlar)
    pd_tablo = parlaklik_doku_tablosu(birikimler, doku_sinirlari)
    bilgi = {
        "olusturma": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cihaz_dncnn": cihaz, "cihaz_klasik": "cpu",
        "torch": torch.__version__, "platform": platform.platform(), "islemci": platform.processor(),
        "bolunme_kaynagi": bolunme.get("kaynak", "?"),
        "test_goruntuleri": adlar, "blok_sayisi": int((df["etiket"] == GIRDI).sum()),
        "yigin": yigin,
        "modeller_bulunan": [model_yolu("", m["kosul"], m["derinlik"], m["tohum"]).name for m in bulunan],
        "modeller_eksik": eksik,
        "klasik_parametreler": klasik_param,
        "parlaklik_sinirlari": PARLAKLIK_SINIRLARI.tolist(),
        "doku_sinirlari": doku_sinirlari.tolist(),
        "nicemleme": "tüm çıktılar round(255·clip(x̂))/255 ile 8 bite nicelendi (Denklem 5)",
        "sure_olcumu": "ms/blok; klasik: tek blok, CPU, σ̂ dahil; DnCNN: yığın süresi/yığın boyu, aktarım dahil",
        "karmasiklik": {f"DnCNN-{d}": {"parametre": parametre_sayisi(_bos_dncnn(d)),
                                       "mac_256x256": mac_sayisi(d, 64, 256, 256)} for d in (17, 8)},
        "toplam_sure_sn": float(time.perf_counter() - t_bas),
    }
    if kaydet:
        cikti.mkdir(parents=True, exist_ok=True)
        df.to_csv(cikti / "test_sonuclari.csv", index=False, float_format="%.6f")
        pd_tablo.to_csv(cikti / "parlaklik_doku.csv", index=False, float_format="%.6f")
        (cikti / "degerlendirme_bilgi.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
        yaz(f"Kaydedildi: {cikti / 'test_sonuclari.csv'} ({len(df)} satır), parlaklik_doku.csv, "
            f"degerlendirme_bilgi.json  |  toplam {bilgi['toplam_sure_sn'] / 60:.1f} dk")
    return df


def _bos_dncnn(derinlik: int):
    """Parametre sayısı için ağırlıksız DnCNN örneği."""
    from gurultu.model import DnCNN
    return DnCNN(derinlik=derinlik)


def ornek_tahminleri(ad: str, blok: int, modeller: dict, klasik_param: dict, cihaz: str = "cpu") -> dict:
    """Tek bir test bloğu için nitel şekillerde kullanılacak tahminleri anlık üretir (diske yazmaz).

    modeller: {etiket: nn.Module}; klasik_param: {yöntem: parametreler}.
    Dönüş: {"Girdi": y, "Temiz": x, etiket: x̂, ...} — hepsi [H,W,3] float32, 8 bit nicelenmiş.
    """
    g8, t8, _ = bloklar([ad])
    y, x = to_float(g8[blok]), to_float(t8[blok])
    sonuc = {GIRDI: y, "Temiz": x}
    for yontem, p in klasik_param.items():
        sonuc[yontem] = nicemle(uygula(yontem, y, p))
    for et, net in modeller.items():
        sonuc[et] = nicemle(dncnn_uygula(net, y[None], cihaz)[0])
    return sonuc


# ------------------------------------------------------------- özetleme
def _ozellik_sutunlari(df: pd.DataFrame) -> list[str]:
    return [s for s in ("etiket", "yontem", "kosul", "derinlik") if s in df.columns]


def goruntu_ortalamalari(df: pd.DataFrame) -> pd.DataFrame:
    """Blokların görüntü başına ortalaması: (etiket, tohum, goruntu) → psnr, ssim, sure_ms."""
    anahtar = _ozellik_sutunlari(df) + ["tohum", "goruntu"]
    return df.groupby(anahtar, as_index=False)[["psnr", "ssim", "sure_ms"]].mean()


def _sirala(etiketler) -> list[str]:
    bilinen = [e for e in ETIKET_SIRASI if e in set(etiketler)]
    return bilinen + sorted(set(etiketler) - set(bilinen))


def ozet_tablo(df: pd.DataFrame) -> pd.DataFrame:
    """Görüntü ortalaması → tohum başına test ortalaması → tohumlar üzerinden ortalama ± std.

    std örneklem standart sapmasıdır (ddof=1). Klasik yöntemler ve girdi deterministiktir:
    tek çalıştırma, std = 0 ve ``deterministik=True`` ile açıkça işaretlenir.
    DnCNN'de tek tohum varsa std = NaN.
    """
    g = goruntu_ortalamalari(df)
    t = g.groupby(_ozellik_sutunlari(df) + ["tohum"], as_index=False)[["psnr", "ssim", "sure_ms"]].mean()
    satirlar = []
    for et in _sirala(t["etiket"].unique()):
        grup = t[t["etiket"] == et]
        det = grup["yontem"].iloc[0] != "DnCNN"
        n = len(grup)
        satir = {"etiket": et, "ad": gorunen_ad(et), "yontem": grup["yontem"].iloc[0],
                 "kosul": grup["kosul"].iloc[0], "derinlik": int(grup["derinlik"].iloc[0]),
                 "tohum_sayisi": 0 if det else n, "deterministik": det,
                 "goruntu_sayisi": int(g.loc[g["etiket"] == et, "goruntu"].nunique()),
                 "blok_sayisi": int((df["etiket"] == et).sum() // max(n, 1))}
        for olcu in ("psnr", "ssim", "sure_ms"):
            satir[f"{olcu}_ort"] = float(grup[olcu].mean())
            satir[f"{olcu}_std"] = 0.0 if det else (float(grup[olcu].std(ddof=1)) if n > 1 else np.nan)
        # süre için blok medyanı da verilir (uzun koşuda ısıl kısma/arka plan yükü ortalamayı şişirebilir)
        satir["sure_ms_medyan"] = float(df.loc[df["etiket"] == et, "sure_ms"].median())
        satirlar.append(satir)
    oz = pd.DataFrame(satirlar)
    if GIRDI in set(oz["etiket"]):
        oz["kazanc_db"] = oz["psnr_ort"] - float(oz.loc[oz["etiket"] == GIRDI, "psnr_ort"].iloc[0])
    return oz


def _sayi(x, basamak: int = 2, ondalik: str = ",") -> str:
    """Sayıyı Türkçe ondalık virgülle biçimler; NaN → '–'."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    metin = f"{x:.{basamak}f}"
    if float(metin) == 0:
        metin = f"{0:.{basamak}f}"  # "-0,00" yazılmasın
    return metin.replace(".", ondalik)


def _p_bicim(p, ondalik: str = ",") -> str:
    if p is None or not np.isfinite(p):
        return "–"
    return ("< 0" + ondalik + "001") if p < 1e-3 else _sayi(p, 3, ondalik)


def ozet_tablo_metin(ozet: pd.DataFrame, ondalik: str = ",") -> str:
    """Özet tablonun rapora hazır Markdown hâli (ondalık ayırıcı virgül)."""
    s = ["| Yöntem | Tohum | PSNR (dB) | SSIM | Kazanç (dB) | Süre (ms/blok, medyan) |",
         "|---|---|---|---|---|---|"]
    for _, r in ozet.iterrows():
        isaret = " †" if r["deterministik"] else ""
        tohum = "det." if r["deterministik"] else str(int(r["tohum_sayisi"]))
        s.append(f"| {r['ad']} | {tohum} | {_sayi(r['psnr_ort'], 2, ondalik)} ± {_sayi(r['psnr_std'], 2, ondalik)}{isaret}"
                 f" | {_sayi(r['ssim_ort'], 4, ondalik)} ± {_sayi(r['ssim_std'], 4, ondalik)}{isaret}"
                 f" | {_sayi(r.get('kazanc_db', np.nan), 2, ondalik)}"
                 f" | {_sayi(r.get('sure_ms_medyan', r['sure_ms_ort']), 1, ondalik)} |")
    s.append("")
    s.append("† Deterministik yöntem: tohumdan bağımsız tek çalıştırma, std = 0. DnCNN satırlarında "
             "± tohumlar arası standart sapmadır (görüntü ortalaması → tohum ortalaması).")
    return "\n".join(s)


# ---------------------------------------------------------- istatistik
def holm_duzelt(p) -> np.ndarray:
    """Holm–Bonferroni düzeltmesi (adım adım küçülen). NaN girdiler yok sayılır ve NaN kalır.

    Sıralı p_(1) ≤ … ≤ p_(m) için p̃_(i) = max_{j ≤ i} min(1, (m − j + 1)·p_(j)).
    """
    p = np.asarray(p, dtype=np.float64)
    cikti = np.full_like(p, np.nan)
    gecerli = np.where(np.isfinite(p))[0]
    m = len(gecerli)
    if m == 0:
        return cikti
    sira = gecerli[np.argsort(p[gecerli], kind="stable")]
    duz = np.minimum(1.0, (m - np.arange(m)) * p[sira])
    cikti[sira] = np.maximum.accumulate(duz)
    return cikti


def goruntu_tohum_ortalamasi(df: pd.DataFrame, olcu: str = "psnr") -> pd.DataFrame:
    """Görüntü başına, tohum ortalamalı ölçü: satır = görüntü, sütun = etiket."""
    g = goruntu_ortalamalari(df)
    return g.groupby(["etiket", "goruntu"])[olcu].mean().unstack("etiket")


def wilcoxon_tablosu(df: pd.DataFrame, ciftler=CIFTLER, alfa: float = 0.05) -> pd.DataFrame:
    """Eşleştirilmiş iki yönlü Wilcoxon işaretli sıralar testi + Holm düzeltmesi.

    Birim: test görüntüsü; değer: görüntünün blok ortalaması PSNR'si, tohumlar üzerinden
    ortalanmış. Fark d = A − B. Sıfır farklar atılır (zero_method='wilcox'); n ≤ 50 ve bağ
    yoksa scipy tam dağılımı kullanır. Etki büyüklüğü: eşleştirilmiş sıra-iki serili korelasyon
    r = (W⁺ − W⁻)/(W⁺ + W⁻) ∈ [−1, 1] (pozitif → A daha iyi). Holm düzeltmesi tüm çiftler üzerinden.
    """
    gt = goruntu_tohum_ortalamasi(df, "psnr")
    satirlar = []
    for a, b in ciftler:
        A, B = etiket_normalle(a), etiket_normalle(b)
        satir = {"A": A, "B": B, "ad_A": gorunen_ad(A), "ad_B": gorunen_ad(B)}
        if A not in gt.columns or B not in gt.columns:
            eksik = [e for e in (A, B) if e not in gt.columns]
            warnings.warn(f"Wilcoxon {A}–{B}: sonuç yok ({', '.join(eksik)}), atlanıyor")
            satirlar.append({**satir, "n": 0, "p": np.nan, "not": f"eksik: {', '.join(eksik)}"})
            continue
        d = (gt[A] - gt[B]).dropna().to_numpy()
        satir.update({"n": len(d), "ort_fark": float(d.mean()) if len(d) else np.nan,
                      "medyan_fark": float(np.median(d)) if len(d) else np.nan,
                      "A_daha_iyi": int((d > 0).sum()), "B_daha_iyi": int((d < 0).sum())})
        dz = d[d != 0]
        if len(dz) == 0:
            satirlar.append({**satir, "p": np.nan, "not": "tüm farklar sıfır"})
            continue
        sira = stats.rankdata(np.abs(dz))
        w_arti, w_eksi = float(sira[dz > 0].sum()), float(sira[dz < 0].sum())
        sonuc = stats.wilcoxon(dz, zero_method="wilcox", alternative="two-sided")
        satir.update({"W": float(sonuc.statistic), "W_arti": w_arti, "W_eksi": w_eksi,
                      "etki_r": (w_arti - w_eksi) / (w_arti + w_eksi), "p": float(sonuc.pvalue),
                      "not": ""})
        satirlar.append(satir)
    tablo = pd.DataFrame(satirlar)
    tablo["p_holm"] = holm_duzelt(tablo["p"].to_numpy())
    tablo["anlamli"] = tablo["p_holm"] < alfa
    return tablo


def wilcoxon_tablosu_metin(tablo: pd.DataFrame, ondalik: str = ",") -> str:
    """Wilcoxon tablosunun Markdown hâli (ondalık virgül)."""
    s = ["| Karşılaştırma (A – B) | n | Medyan fark (dB) | A > B | W | r | p | p (Holm) | Anlamlı |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, r in tablo.iterrows():
        s.append(f"| {r['ad_A']} – {r['ad_B']} | {int(r['n'])} | {_sayi(r.get('medyan_fark', np.nan), 2, ondalik)}"
                 f" | {int(r['A_daha_iyi']) if pd.notna(r.get('A_daha_iyi')) else '–'}/{int(r['n'])}"
                 f" | {_sayi(r.get('W', np.nan), 1, ondalik)} | {_sayi(r.get('etki_r', np.nan), 2, ondalik)}"
                 f" | {_p_bicim(r['p'], ondalik)} | {_p_bicim(r['p_holm'], ondalik)}"
                 f" | {'–' if not np.isfinite(r['p_holm']) else ('evet' if r['anlamli'] else 'hayır')} |")
    s.append("")
    s.append("Eşleştirilmiş iki yönlü Wilcoxon işaretli sıralar testi; birim = test görüntüsü (blok ve "
             "tohum ortalamalı PSNR); p değerleri Holm yöntemiyle düzeltildi (α = 0,05); "
             "r = (W⁺ − W⁻)/(W⁺ + W⁻).")
    return "\n".join(s)


def en_kotu_ornekler(df: pd.DataFrame, yontem: str, n: int = 5, olcut: str = "psnr") -> pd.DataFrame:
    """Bir yöntemin en kötü n test bloğu (tohum ortalamalı).

    olcut='psnr': en düşük PSNR; olcut='kazanc': girdiye göre en düşük PSNR kazancı
    (yöntemin en az yardım ettiği ya da zarar verdiği bloklar).
    """
    et = etiket_normalle(yontem)
    alt = df[df["etiket"] == et]
    if alt.empty:
        raise KeyError(f"'{et}' için sonuç yok")
    ek = [s for s in ("sahne", "telefon", "iso", "parlaklik") if s in df.columns]
    s = alt.groupby(["goruntu", "blok"]).agg(psnr=("psnr", "mean"), ssim=("ssim", "mean"),
                                             **{k: (k, "first") for k in ek})
    girdi = df[df["etiket"] == GIRDI].set_index(["goruntu", "blok"])["psnr"]
    s["girdi_psnr"] = girdi.reindex(s.index)
    s["kazanc"] = s["psnr"] - s["girdi_psnr"]
    s = s.sort_values(olcut).head(n).reset_index()
    s.insert(0, "etiket", et)
    s.insert(1, "olcut", olcut)
    return s


def acik_kapama(ozet: pd.DataFrame, df: pd.DataFrame | None = None, kosullar=("GC", "PG", "PGC"),
                n_bootstrap: int = 2000, tohum: int = 0) -> pd.DataFrame:
    """(12) Açık kapama oranı: (PSNR_M − PSNR_G)/(PSNR_Gercek − PSNR_G).

    0 → G ile aynı, 1 → gerçek veriyle eğitilen modelle aynı. ``df`` verilirse görüntüler
    yeniden örneklenerek (bootstrap, tohum ortalamalı görüntü PSNR'leri) %95 güven aralığı eklenir.
    """
    oz = ozet.set_index("etiket")
    if "G" not in oz.index or "Gercek" not in oz.index:
        warnings.warn("Açık kapama oranı için G ve Gercek sonuçları gerekli")
        return pd.DataFrame()
    pG, pR = float(oz.loc["G", "psnr_ort"]), float(oz.loc["Gercek", "psnr_ort"])
    gt = goruntu_tohum_ortalamasi(df) if df is not None else None
    rng = np.random.default_rng(tohum)
    satirlar = []
    for M in kosullar:
        if M not in oz.index:
            continue
        pM = float(oz.loc[M, "psnr_ort"])
        satir = {"kosul": M, "ad": gorunen_ad(M), "psnr_M": pM, "psnr_G": pG, "psnr_Gercek": pR,
                 "acik_db": pR - pG, "oran": (pM - pG) / (pR - pG) if pR != pG else np.nan}
        if gt is not None and n_bootstrap:
            v = gt[["G", "Gercek", M]].dropna().to_numpy()
            idx = rng.integers(0, len(v), size=(n_bootstrap, len(v)))
            ort = v[idx].mean(axis=1)                     # [B, 3]
            with np.errstate(divide="ignore", invalid="ignore"):
                oranlar = (ort[:, 2] - ort[:, 0]) / (ort[:, 1] - ort[:, 0])
            oranlar = oranlar[np.isfinite(oranlar)]
            satir["ga_alt"], satir["ga_ust"] = (np.percentile(oranlar, [2.5, 97.5]).tolist()
                                                if len(oranlar) else (np.nan, np.nan))
        satirlar.append(satir)
    return pd.DataFrame(satirlar)

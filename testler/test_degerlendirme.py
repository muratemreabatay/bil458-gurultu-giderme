"""Değerlendirme ve analiz kodunun birim testleri (metrik.py, klasik.py, analiz.py, cizim.py).

Çalıştırma (proje/ klasöründe):  ../.venv/bin/python -m pytest testler/test_degerlendirme.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

matplotlib.use("Agg")  # testlerde ekransız çizim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gurultu.analiz import (DETERMINISTIK_TOHUM, GIRDI, GIRDI_YONTEM, N_KUTU, acik_kapama,  # noqa: E402
                            dncnn_uygula, doku_kutusu, en_kotu_ornekler, etiket_olustur,
                            holm_duzelt, kutu_indisleri, luma, ozet_tablo, parlaklik_doku_analizi,
                            parlaklik_doku_tablosu, parlaklik_kutusu, wilcoxon_tablosu)
from gurultu.klasik import (_PYWT_VAR, _sigma_mad_db2, ayarla, nlm, sigma_kestir, tv,  # noqa: E402
                            uygula, wiener)
from gurultu.metrik import mse, nicemle, psnr, ssim, sure_olc  # noqa: E402
from gurultu import cizim  # noqa: E402
from gurultu.model import DnCNN  # noqa: E402


def _duzgun_goruntu(boy: int = 64, tohum: int = 0) -> np.ndarray:
    """Pürüzsüz renkli test görüntüsü, [0,1] (uçlarda tam 0 ve 1 değerleri de var)."""
    yy, xx = np.mgrid[0:boy, 0:boy] / (boy - 1)
    x = np.stack([xx, yy, 0.5 + 0.4 * np.sin(6 * xx) * np.cos(4 * yy)], -1)
    x[:4, :4] = 0.0
    x[-4:, -4:] = 1.0
    return x.astype(np.float32)


def _gurultulu(x: np.ndarray, sigma: float, tohum: int = 0) -> np.ndarray:
    rng = np.random.default_rng(tohum)
    return nicemle(x + sigma * rng.standard_normal(x.shape))


# ------------------------------------------------------------------ metrik
def test_ozdes_goruntude_psnr_cok_yuksek_ssim_bir():
    x = np.random.default_rng(0).random((48, 48, 3)).astype(np.float32)
    assert psnr(x, x) >= 99.0
    assert np.isfinite(psnr(x, x))
    assert ssim(x, x) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("fark, beklenen", [(0.1, 20.0), (0.01, 40.0), (1 / 255, 20 * np.log10(255))])
def test_psnr_bilinen_mse(fark, beklenen):
    """(10) PSNR = 10·log10(1/MSE): sabit fark d için MSE = d²."""
    x = np.full((16, 16, 3), 0.3)
    y = x + fark
    assert mse(y, x) == pytest.approx(fark ** 2)
    assert psnr(y, x) == pytest.approx(beklenen, abs=1e-9)


def test_psnr_ssim_toplu_ornek_basina():
    x = np.zeros((3, 8, 8, 3))
    y = x + np.array([0.1, 0.01, 0.0])[:, None, None, None]
    p = psnr(y, x, toplu=True)
    assert p.shape == (3,)
    np.testing.assert_allclose(p[:2], [20.0, 40.0])
    assert p[2] >= 99.0
    xr = np.random.default_rng(1).random((2, 16, 16, 3))
    assert ssim(xr, xr, toplu=True) == pytest.approx([1.0, 1.0])


def test_nicemle_8bit():
    x = np.array([-0.2, 0.0, 0.5, 0.501, 1.0, 1.7])
    q = nicemle(x)
    assert q.min() >= 0 and q.max() <= 1
    np.testing.assert_allclose(q * 255, np.round(q * 255))


def test_sure_olc_ms():
    sonuc, ms = sure_olc(lambda a, b: a + b, 2, b=3)
    assert sonuc == 5 and ms >= 0


# ------------------------------------------------------------------ klasik
@pytest.mark.parametrize("yontem, param", [("Wiener", {"k": 1.0, "w": 5}), ("Wiener", {"k": 3.0, "w": 3}),
                                            ("TV", {"k": 1.0}), ("NLM", {"k": 1.0}), ("NLM", {"k": 3.0})])
def test_klasik_boyut_ve_aralik_korunur(yontem, param):
    x = _duzgun_goruntu(64)
    y = _gurultulu(x, 0.08)
    cikti = uygula(yontem, y, param)
    assert cikti.shape == y.shape
    assert cikti.dtype == np.float32
    assert np.all(np.isfinite(cikti))
    assert cikti.min() >= 0.0 and cikti.max() <= 1.0
    # pürüzsüz görüntüde gürültü azaltılmalı
    assert psnr(nicemle(cikti), x) > psnr(y, x)


@pytest.mark.parametrize("fn, param", [(wiener, {"k": 1.0, "w": 5}), (tv, {"k": 1.0}), (nlm, {"k": 1.0})])
def test_klasik_sabit_goruntu_nan_uretmez(fn, param):
    """σ̂ = 0 olan sabit görüntüde (0/0 riski) çıktı girdiye eşit ve sonlu kalmalı."""
    y = np.full((32, 32, 3), 0.4, np.float32)
    cikti = fn(y, **param)
    assert np.all(np.isfinite(cikti))
    np.testing.assert_allclose(cikti, y, atol=1 / 255)


@pytest.mark.parametrize("sigma", [0.01, 0.03, 0.1])
def test_sigma_kestirimi_gauss(sigma):
    x = np.full((256, 256, 3), 0.5)
    y = x + sigma * np.random.default_rng(3).standard_normal(x.shape)
    assert sigma_kestir(y) == pytest.approx(sigma, rel=0.05)


@pytest.mark.skipif(not _PYWT_VAR, reason="PyWavelets kurulu değil")
def test_sigma_numpy_karsiligi_skimage_ile_ayni():
    from skimage.restoration import estimate_sigma
    y = np.random.default_rng(4).random((70, 90, 3))
    beklenen = estimate_sigma(y, channel_axis=-1, average_sigmas=True)
    bulunan = np.mean([_sigma_mad_db2(y[..., c]) for c in range(3)])
    assert bulunan == pytest.approx(beklenen, rel=1e-10)


def test_ayarla_izgaradan_secer():
    x = np.stack([_duzgun_goruntu(48, t) for t in range(2)])
    y = np.stack([_gurultulu(xi, 0.06, t) for t, xi in enumerate(x)])
    izgara = {"Wiener": {"k": [0.5, 1.0], "w": [3, 5]}, "TV": {"k": [0.5, 2.0]}, "NLM": {"k": [1.0]}}
    ayar = ayarla(y, x, izgara=izgara, sure_butcesi_sn=None, genislet=False, yaz=None)
    for ad, d in ayar["yontemler"].items():
        for p, v in d["parametreler"].items():
            assert v in izgara[ad][p]
        en_iyi = max(s["psnr"] for s in d["izgara_sonuclari"])
        assert d["secim_psnr"] == pytest.approx(en_iyi)
        assert d["dogrulama_psnr"] > ayar["girdi_psnr"]


def test_ayarla_ust_sinirda_izgarayi_genisletir():
    """Optimum ızgaranın üst sınırındaysa k ızgarası GENISLETME değerleriyle genişletilmeli."""
    x = _duzgun_goruntu(48)[None]
    y = _gurultulu(x[0], 0.08)[None]
    izgara = {"Wiener": {"k": [0.1, 0.2], "w": [5]}}
    ayar = ayarla(y, x, izgara=izgara, yontemler=("Wiener",), sure_butcesi_sn=None, yaz=None)
    d = ayar["yontemler"]["Wiener"]
    assert "k" in d["izgara_genisletme"]
    assert d["parametreler"]["k"] > 0.2
    assert len(d["izgara_sonuclari"]) == len(d["son_izgara"]["k"])


# ------------------------------------------------------------------- DnCNN
def test_dncnn_uygula_boyut_aralik_sure():
    torch.manual_seed(0)
    net = DnCNN(derinlik=3, kanal=8).eval()
    y = np.random.default_rng(0).random((5, 32, 32, 3)).astype(np.float32)
    x_hat, ms = dncnn_uygula(net, y, "cpu", yigin=2, sure_dondur=True)
    assert x_hat.shape == y.shape and x_hat.dtype == np.float32
    assert x_hat.min() >= 0 and x_hat.max() <= 1
    assert ms.shape == (5,) and np.all(ms > 0)
    with torch.no_grad():
        beklenen = net(torch.from_numpy(y).permute(0, 3, 1, 2)).clamp(0, 1).permute(0, 2, 3, 1).numpy()
    np.testing.assert_allclose(x_hat, beklenen, atol=1e-5)


# ---------------------------------------------------------------- istatistik
def test_holm_bilinen_girdi():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # sıralı: 0.005·4 = 0.02, 0.01·3 = 0.03, 0.03·2 = 0.06, 0.04·1 = 0.04 → monoton: 0.06
    np.testing.assert_allclose(holm_duzelt(p), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(holm_duzelt([0.5, 0.9]), [1.0, 1.0])
    sonuc = holm_duzelt([0.01, np.nan, 0.02])
    assert np.isnan(sonuc[1])
    np.testing.assert_allclose(sonuc[[0, 2]], [0.02, 0.02])


def _sonuc_tablosu(degerler: dict[str, np.ndarray], tohumlar: dict[str, list[int]] | None = None):
    """Görüntü başına PSNR'lerden (blok = 2, aynı değer) sahte test_sonuclari tablosu."""
    satirlar = []
    for et, v in degerler.items():
        deterministik = et in ("Girdi", "NLM", "Wiener", "TV")
        for tohum in (tohumlar or {}).get(et, [DETERMINISTIK_TOHUM] if deterministik else [0]):
            for i, p in enumerate(v):
                for blok in range(2):
                    satirlar.append({"yontem": GIRDI_YONTEM if et == GIRDI else (et if deterministik else "DnCNN"),
                                     "etiket": et, "kosul": "-" if deterministik else et,
                                     "derinlik": 0 if deterministik else 17, "tohum": tohum,
                                     "goruntu": f"g{i:02d}", "blok": blok, "psnr": float(p),
                                     "ssim": 0.9, "sure_ms": 1.0})
    return pd.DataFrame(satirlar)


def test_wilcoxon_bilinen_sonuc_ve_holm():
    taban = np.linspace(25, 32, 8)
    df = _sonuc_tablosu({"G": taban, "NLM": taban - np.arange(1, 9),          # G − NLM = 1..8 > 0
                         "PG": taban + np.array([0.5, -0.2, 0.3, 0.9, -0.1, 0.4, 0.7, 0.6])})
    with pytest.warns(UserWarning, match="PGC"):
        t = wilcoxon_tablosu(df, ciftler=[("G", "NLM"), ("PG", "G_d17"), ("PGC", "G")])
    r = t.set_index("A").loc["G"]
    # tüm farklar pozitif, n = 8: W = min(W⁺, W⁻) = 0, tam iki yönlü p = 2/2⁸
    assert r["n"] == 8 and r["W"] == 0 and r["W_arti"] == 36
    assert r["p"] == pytest.approx(2 / 2 ** 8)
    assert r["etki_r"] == pytest.approx(1.0)
    assert r["medyan_fark"] == pytest.approx(4.5)
    r2 = t.set_index("A").loc["PG"]
    assert r2["B"] == "G"  # 'G_d17' → 'G'
    assert r2["p"] == pytest.approx(stats.wilcoxon(np.array([0.5, -0.2, 0.3, 0.9, -0.1, 0.4, 0.7, 0.6])).pvalue)
    # eksik model → NaN, Holm yalnız geçerli p'lerle (m = 2)
    assert np.isnan(t.set_index("A").loc["PGC", "p"])
    np.testing.assert_allclose(t["p_holm"].to_numpy()[:2], holm_duzelt(t["p"].to_numpy()[:2]))
    assert t["anlamli"].iloc[0]


def test_wilcoxon_tohum_ortalamasi_kullanir():
    """Tohumlar önce görüntü başına ortalanmalı: iki tohum ±1 sapıyorsa ortalama tabana eşit."""
    taban = np.linspace(28, 30, 6)
    a = _sonuc_tablosu({"G": taban + 1}, {"G": [0]})
    b = _sonuc_tablosu({"G": taban - 1}, {"G": [1]})
    c = _sonuc_tablosu({"NLM": taban - 0.5})
    t = wilcoxon_tablosu(pd.concat([a, b, c]), ciftler=[("G", "NLM")])
    assert t.loc[0, "medyan_fark"] == pytest.approx(0.5)


def test_ozet_tablo_deterministik_ve_tohum_std():
    v = np.array([30.0, 32.0])
    df = pd.concat([_sonuc_tablosu({"Girdi": v - 5, "NLM": v}),
                    _sonuc_tablosu({"G": v + 1}, {"G": [0]}), _sonuc_tablosu({"G": v + 2}, {"G": [1]}),
                    _sonuc_tablosu({"G": v + 3}, {"G": [2]})])
    oz = ozet_tablo(df).set_index("etiket")
    assert oz.loc["NLM", "deterministik"] and oz.loc["NLM", "psnr_std"] == 0.0
    assert oz.loc["G", "tohum_sayisi"] == 3
    assert oz.loc["G", "psnr_ort"] == pytest.approx(33.0)
    assert oz.loc["G", "psnr_std"] == pytest.approx(1.0)       # ddof=1: std(32, 33, 34)
    assert oz.loc["G", "kazanc_db"] == pytest.approx(33.0 - 26.0)
    assert list(oz.index) == ["Girdi", "NLM", "G"]


def test_acik_kapama_denklem_12():
    oz = pd.DataFrame({"etiket": ["G", "PGC", "Gercek"], "psnr_ort": [30.0, 33.0, 34.0]})
    t = acik_kapama(oz)
    assert t.set_index("kosul").loc["PGC", "oran"] == pytest.approx(0.75)


def test_en_kotu_ornekler_kazanc():
    df = _sonuc_tablosu({"Girdi": np.array([20.0, 30.0, 25.0]), "PGC": np.array([22.0, 29.0, 33.0])})
    k = en_kotu_ornekler(df, "PGC", n=2, olcut="kazanc")
    assert k["goruntu"].tolist()[0] == "g01" and k["kazanc"].iloc[0] == pytest.approx(-1.0)
    p = en_kotu_ornekler(df, "PGC", n=1, olcut="psnr")
    assert p["goruntu"].iloc[0] == "g00"


# ------------------------------------------------------- parlaklık / doku
def test_parlaklik_kutulamasi_tum_pikselleri_kapsar():
    rng = np.random.default_rng(5)
    x = rng.random((3, 40, 50, 3)).astype(np.float32)
    x[0, 0, 0] = 0.0        # luma = 0 → ilk kutu
    x[0, 0, 1] = 1.0        # luma = 1 → son kutu
    x[0, 0, 2] = [0.125, 0.125, 0.125]  # tam sınır → kutu 1
    Y = luma(x)
    k = parlaklik_kutusu(Y)
    assert k.shape == Y.shape and k.min() >= 0 and k.max() <= N_KUTU - 1
    assert k[0, 0, 0] == 0 and k[0, 0, 1] == N_KUTU - 1 and k[0, 0, 2] == 1
    assert np.bincount(k.ravel(), minlength=N_KUTU).sum() == Y.size
    # birikim üzerinden: her piksel tam bir parlaklık ve bir doku kutusunda sayılır
    sinir = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 10.0])
    b = parlaklik_doku_analizi(x, np.clip(x + 0.01, 0, 1), doku_sinirlari=sinir)
    assert b["parlaklik_say"].sum() == x.shape[0] * x.shape[1] * x.shape[2]
    assert b["doku_say"].sum() == x.shape[0] * x.shape[1] * x.shape[2]
    tablo = parlaklik_doku_tablosu({("NLM", -1): b}, sinir)
    assert set(tablo["tur"]) == {"parlaklik", "doku"} and len(tablo) == 2 * N_KUTU


def test_doku_kutusu_sinir_disi_degerler():
    sinir = np.linspace(0, 1, N_KUTU + 1)
    G = np.array([-1.0, 0.0, 0.5, 1.0, 5.0])
    k = doku_kutusu(G, sinir)
    assert k.min() == 0 and k.max() == N_KUTU - 1 and k[0] == 0 and k[-1] == N_KUTU - 1


def test_kutu_indisleri_ve_psnr_tutarli():
    x = _duzgun_goruntu(32)[None]
    sinir = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 9.0])
    pk, dk = kutu_indisleri(x, sinir)
    assert pk.shape == dk.shape == x.shape[:3]
    tahmin = np.clip(x + 0.01, 0, 1)
    b = parlaklik_doku_analizi(x, tahmin, kutular=(pk, dk))
    # tüm kutuların toplam SSE'si, toplam MSE ile tutarlı olmalı
    assert b["parlaklik_sse"].sum() / b["parlaklik_say"].sum() == pytest.approx(mse(tahmin, x))


def test_etiketler():
    assert etiket_olustur("DnCNN", "PGC", 17) == "PGC"
    assert etiket_olustur("DnCNN", "Gercek", 8) == "Gercek_d8"
    assert etiket_olustur(GIRDI_YONTEM) == GIRDI
    assert etiket_olustur("NLM") == "NLM"


# ------------------------------------------------------------------ şekiller
def _sekil_girdileri() -> dict:
    """Her sekil_* fonksiyonu için gerçekçi boyutta yapay girdi (rapor şekilleriyle aynı sayıda öğe)."""
    rng = np.random.default_rng(0)
    kosullar = ["G", "GC", "PG", "PGC", "Gercek"]
    etiketler = ["Girdi", "Wiener", "TV", "NLM"] + kosullar + ["G_d8", "Gercek_d8"]
    l = np.tile(np.linspace(0.01, 0.8, 40), (3, 1))
    nlf = [{"baslik": f"IP, ISO {iso}, düşük ışık", "l": l, "v": 1e-3 * (l + 0.01) + 1e-5 * rng.random(l.shape),
            "gecerli": np.ones_like(l, bool), "a": [1e-3] * 3, "b": [1e-5] * 3, "r2": [0.98, 0.97, 0.99]}
           for iso in (100, 800, 3200, 10000)]
    g = np.exp(-np.add.outer(np.arange(-4, 5) ** 2, np.arange(-4, 5) ** 2) / 3.0)
    C = np.array([[1, 0.26, 0.46], [0.26, 1, 0.26], [0.46, 0.26, 1]])
    ozilinti = [{"baslik": b, "R": g, "rho": g + 0.002, "C": C, "hata": 0.002}
                for b in ("sRGB alanı (GC)", "Doğrusal alan (PGC)")]
    temiz = _duzgun_goruntu(96)
    gurultulu = {k: _gurultulu(temiz, 0.04, i) for i, k in enumerate(["Gercek"] + kosullar[:4])}
    adim = np.arange(0, 8001, 400)
    loglar = [{"kosul": k.split("_d")[0], "derinlik": 8 if "_d" in k else 17, "tohum": s,
               "kayip_egrisi": {"adim": adim.tolist(), "kayip": (1e-3 / (1 + adim / 500)).tolist()},
               "dogrulama_egrisi": {"adim": adim.tolist(), "psnr": (30 + 5 * adim / 8000).tolist()},
               "dogrulama_girdi_psnr": 27.5} for k in kosullar + ["G_d8", "Gercek_d8"] for s in range(3)]
    ozet = pd.DataFrame([{"etiket": e, "psnr_ort": 27.4 + i, "psnr_std": 0.0 if i < 4 else 0.1,
                          "ssim_ort": 0.48 + 0.04 * i, "ssim_std": 0.0 if i < 4 else 0.004,
                          "deterministik": i < 4} for i, e in enumerate(etiketler)])
    kutu_satirlari = []
    for tur in ("parlaklik", "doku"):
        for k in range(N_KUTU):
            for i, e in enumerate(["Girdi", "TV"] + kosullar):
                for s in ((DETERMINISTIK_TOHUM,) if i < 2 else range(3)):
                    kutu_satirlari.append({"etiket": e, "tur": tur, "kutu": k, "alt": k / N_KUTU, "ust": (k + 1) / N_KUTU,
                                           "piksel": 1000 * (k + 1), "psnr": 25 + i + 0.1 * s, "tohum": s})
    blok = _duzgun_goruntu(128)
    nitel = [{"baslik": "IP, ISO 800\ndüşük ışık, blok 12",
              "goruntuler": {e: blok for e in ["Girdi", "Temiz", "Wiener", "TV", "NLM"] + kosullar},
              "olcumler": {e: (34.56, 0.912) for e in ["Girdi", "Wiener", "TV", "NLM"] + kosullar}} for _ in range(2)]
    en_kotu = [{"y": _gurultulu(blok, 0.08, i), "x": blok, "x_hat": _gurultulu(blok, 0.03, i),
                "baslik": "N6, ISO 3200\nyüksek ışık, blok 12", "psnr": 28.12, "girdi_psnr": 21.5} for i in range(5)]
    return {
        "sekil01": (cizim.sekil_akis_diyagrami, ()),
        "sekil02": (cizim.sekil_nlf_uyumu, (nlf,)),
        "sekil03": (cizim.sekil_ozilinti, (ozilinti,)),
        "sekil04": (cizim.sekil_gurultu_ornekleri, (temiz, gurultulu)),
        "sekil05": (cizim.sekil_ogrenme_egrileri, (loglar,)),
        "sekil06": (cizim.sekil_sonuclar, (ozet,)),
        "sekil07": (cizim.sekil_parlaklik_doku, (pd.DataFrame(kutu_satirlari),)),
        "sekil08": (cizim.sekil_nitel, (nitel,)),
        "sekil09": (cizim.sekil_en_kotu, (en_kotu, "PGC")),
    }


@pytest.mark.parametrize("onek", sorted(cizim.DOGAL_GENISLIK_CM))
def test_sekil_dogal_genislikte_yazilar_en_az_7pt(onek, tmp_path, monkeypatch):
    """Şekil, DOGAL_GENISLIK_CM genişliğinde basıldığında en küçük yazı ≥ 7 pt (Türkçe glif uyarısı da hata)."""
    import warnings
    olcum = {}

    def sahte_kaydet(fig, klasor, dosya):
        olcum.update(cizim.yazi_olcumu(fig, baski_cm=cizim.DOGAL_GENISLIK_CM[onek]))
        olcum["dosya"] = dosya
        cizim.plt.close(fig)
        return Path(klasor) / dosya

    monkeypatch.setattr(cizim, "kaydet", sahte_kaydet)
    fn, argumanlar = _sekil_girdileri()[onek]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        if onek == "sekil04":
            fn(*argumanlar, tmp_path, baslik="0059 (G4, ISO 800), 96×96 kırpıntı; sentetik gürültüler bu "
                                             "görüntünün kendi parametreleriyle")
        else:
            fn(*argumanlar, tmp_path)
    assert olcum["dosya"].startswith(onek)
    assert olcum["en_kucuk_pt"] >= cizim.EN_KUCUK_PT
    assert olcum["baskida_en_kucuk_pt"] >= cizim.EN_KUCUK_PT - 1e-6, olcum
    if onek == "sekil01":
        assert olcum["yukseklik_cm"] <= 9.0

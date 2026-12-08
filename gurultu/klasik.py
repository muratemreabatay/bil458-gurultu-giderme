"""Klasik gürültü giderme yöntemleri (Denklem 11) ve doğrulama bloklarında ızgara araması.

* Wiener (Lee): yerel uyarlamalı Wiener süzgeci, kanal başına, pencere w.
* TV (ROF): toplam değişinti, Chambolle izdüşüm algoritması.
* NLM: yerel olmayan ortalamalar (OpenCV, renkli sürüm).

Üç yöntemin gücü de kör kestirilen gürültü düzeyiyle ölçeklenir: ν = λ = k·σ̂,
NLM'de h = hColor = k·σ̂·255. k (ve Wiener için w) yalnızca doğrulama bloklarında
ızgara aramasıyla seçilir. Girdi ve çıktılar [H,W,3] float, [0,1] aralığında.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import wiener as _scipy_wiener
from skimage.restoration import denoise_tv_chambolle

from gurultu.metrik import nicemle, psnr, ssim, sure_olc

try:  # skimage.estimate_sigma PyWavelets ister; yoksa aynı algoritmanın numpy karşılığı kullanılır
    import pywt as _pywt  # noqa: F401
    _PYWT_VAR = True
except ImportError:  # pragma: no cover - ortama bağlı
    _PYWT_VAR = False

# Izgara: k için 0.25–3.0 arası, Wiener penceresi 3/5/7.
K_IZGARA = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
IZGARA = {
    "Wiener": {"k": K_IZGARA, "w": [3, 5, 7]},
    "TV": {"k": K_IZGARA},
    "NLM": {"k": K_IZGARA},
}
# Seçilen değer ızgaranın ÜST sınırına düşerse (optimum ızgara dışında olabilir) bir kez bu
# değerlerle genişletilir. Gerekçe: σ̂ en ince dalgacık ölçeğinden kestirildiği için uzamsal
# ilişkili gerçek gürültüde gürültü düzeyini olduğundan küçük kestirir; bu yüzden uygun k > 3 olabilir.
GENISLETME = {"k": [3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0], "w": [9, 11, 13, 15, 19]}
NLM_SABLON = 7    # şablon (yama) boyutu t
NLM_ARAMA = 21    # arama penceresi s
TV_EPS = 2.0e-4   # skimage varsayılanı
TV_MAKS_YINELEME = 200

# db2 dalgacığının ayrıştırma yüksek geçiren süzgeci (pywt.Wavelet('db2').dec_hi)
_DB2_DEC_HI = np.array([-0.48296291314469025, 0.836516303737469,
                        -0.22414386804185735, -0.12940952255092145])
_NORM_Q75 = 0.6744897501960817  # scipy.stats.norm.ppf(0.75)


# --------------------------------------------------------------------------- σ̂
def _db2_detay(x: np.ndarray, eksen: int) -> np.ndarray:
    """Tek eksende db2 yüksek geçiren ayrıştırma + 2'ye seyreltme.

    ``pywt.dwt(..., 'db2', mode='symmetric')`` ile aynı hizalama: yarım örnek simetrik
    uzatma, tam konvolüsyon, tek indisli örnekler (çıktı boyu ⌊(N+F−1)/2⌋).
    """
    F = len(_DB2_DEC_HI)
    n = x.shape[eksen]
    dolgu = [(0, 0)] * x.ndim
    dolgu[eksen] = (F - 1, F - 1)
    xe = np.pad(x, dolgu, mode="symmetric")
    L = n + F - 1
    toplam = np.zeros_like(np.take(xe, np.arange(L), axis=eksen))
    for j, f in enumerate(_DB2_DEC_HI):
        bas = F - 1 - j
        toplam += f * np.take(xe, np.arange(bas, bas + L), axis=eksen)
    return np.take(toplam, np.arange(1, L, 2), axis=eksen)


def _sigma_mad_db2(kanal: np.ndarray) -> float:
    """Donoho–Johnstone MAD kestirimi: σ = medyan(|HH|)/Φ⁻¹(0.75) (skimage ile aynı)."""
    hh = _db2_detay(_db2_detay(np.asarray(kanal, np.float64), 0), 1)
    hh = hh[np.nonzero(hh)]
    if hh.size == 0:
        return 0.0
    return float(np.median(np.abs(hh)) / _NORM_Q75)


def sigma_kestir(y: np.ndarray) -> float:
    """(11) σ̂: ``skimage.restoration.estimate_sigma(y, channel_axis=-1, average_sigmas=True)``.

    Kör (temiz görüntü kullanmayan) dalgacık MAD kestirimi, kanal ortalaması.
    PyWavelets kurulu değilse aynı algoritma (db2, simetrik uzatma, HH alt bandı)
    numpy ile hesaplanır.
    """
    y = np.asarray(y, dtype=np.float64)
    if _PYWT_VAR:
        from skimage.restoration import estimate_sigma

        return float(estimate_sigma(y, channel_axis=-1, average_sigmas=True))
    return float(np.mean([_sigma_mad_db2(y[..., c]) for c in range(y.shape[-1])]))


# ------------------------------------------------------------------- yöntemler
def wiener(y: np.ndarray, k: float, w: int, sigma: float | None = None) -> np.ndarray:
    """(11) Yerel uyarlamalı Wiener (Lee) süzgeci, kanal başına.

    x̂ = μ + max(σ²_yerel − ν², 0)/σ²_yerel · (y − μ),  ν = k·σ̂,
    μ ve σ²_yerel w×w pencerede yerel ortalama ve varyans (``scipy.signal.wiener``).
    scipy kenarlarda sıfır dolgu yaptığı için görüntü önce w//2 kadar yansıtılarak
    dolgulanır, sonra kırpılır (kenar kararmasını önler).
    """
    y = np.asarray(y, dtype=np.float64)
    if sigma is None:
        sigma = sigma_kestir(y)
    nu2 = max(float(k * sigma) ** 2, 1e-12)  # ν² = 0 iken 0/0 oluşmasın
    p = int(w) // 2
    yp = np.pad(y, ((p, p), (p, p), (0, 0)), mode="reflect")
    cikti = np.empty_like(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        for c in range(y.shape[-1]):
            cikti[..., c] = _scipy_wiener(yp[..., c], mysize=int(w), noise=nu2)[p:p + y.shape[0],
                                                                               p:p + y.shape[1]]
    return np.clip(cikti, 0.0, 1.0).astype(np.float32)


def tv(y: np.ndarray, k: float, sigma: float | None = None) -> np.ndarray:
    """(11) TV (ROF): min_u ||u − y||²/2 + λ·TV(u),  λ = k·σ̂.

    ``skimage.restoration.denoise_tv_chambolle(weight=λ, channel_axis=-1)``; skimage'ın
    ``weight`` parametresi bu yazımdaki λ'ya karşılık gelir. Kanallar ayrı çözülür.
    """
    y = np.asarray(y, dtype=np.float64)
    if sigma is None:
        sigma = sigma_kestir(y)
    lam = float(k * sigma)
    if lam <= 0:
        return np.clip(y, 0.0, 1.0).astype(np.float32)
    cikti = denoise_tv_chambolle(y, weight=lam, eps=TV_EPS, max_num_iter=TV_MAKS_YINELEME,
                                 channel_axis=-1)
    return np.clip(cikti, 0.0, 1.0).astype(np.float32)


def nlm(y: np.ndarray, k: float, sigma: float | None = None) -> np.ndarray:
    """(11) NLM: x̂(p) = Σ_q w(p,q)·y(q),  w ∝ exp(−||P(p) − P(q)||² / h²).

    ``cv2.fastNlMeansDenoisingColored`` (şablon 7, arama 21), h = hColor = k·σ̂·255.
    OpenCV 8 bit BGR girdi bekler; veri zaten 8 bit olduğundan dönüşüm kayıpsızdır.
    """
    y = np.asarray(y, dtype=np.float64)
    if sigma is None:
        sigma = sigma_kestir(y)
    h = max(float(k * sigma * 255.0), 1e-2)
    u8 = np.round(np.clip(y, 0.0, 1.0) * 255.0).astype(np.uint8)
    bgr = np.ascontiguousarray(u8[..., ::-1])
    cikti = cv2.fastNlMeansDenoisingColored(bgr, None, h, h, NLM_SABLON, NLM_ARAMA)
    return (cikti[..., ::-1].astype(np.float32) / 255.0)


YONTEMLER = {"Wiener": wiener, "TV": tv, "NLM": nlm}


def uygula(yontem: str, y: np.ndarray, parametreler: dict, sigma: float | None = None) -> np.ndarray:
    """Adı verilen klasik yöntemi ``parametreler`` (ör. {'k': 1.0, 'w': 5}) ile uygular."""
    return YONTEMLER[yontem](y, sigma=sigma, **parametreler)


# ------------------------------------------------------------- ızgara araması
def _kombinasyonlar(izgara_yontem: dict) -> list[dict]:
    """{'k': [...], 'w': [...]} → [{'k':.., 'w':..}, ...] (tüm kartezyen çarpım)."""
    anahtarlar = list(izgara_yontem)
    return [dict(zip(anahtarlar, d)) for d in itertools.product(*izgara_yontem.values())]


def ayarla(gurultulu: np.ndarray, temiz: np.ndarray, izgara: dict | None = None,
           yontemler=("Wiener", "TV", "NLM"), sure_butcesi_sn: float | None = 300.0,
           tohum: int = 0, kimlikler: list[str] | None = None, genislet: bool = True,
           yaz=print) -> dict:
    """Doğrulama bloklarında ızgara araması.

    Ölçüt: blok ortalaması PSNR (çıktı 8 bite nicelendikten sonra). σ̂ her blok için
    bir kez kestirilir ve tüm ızgara noktalarında yeniden kullanılır.
    Bir yöntemin tüm ızgarası ``sure_butcesi_sn`` saniyeyi aşacaksa, ızgara
    ``tohum`` ile seçilen sabit bir blok alt kümesinde taranır (alt küme kaydedilir);
    seçilen parametreler ayrıca tüm doğrulama bloklarında değerlendirilir.
    ``genislet=True`` iken seçilen değer bir parametrenin ızgara üst sınırındaysa ızgara bir kez
    ``GENISLETME`` değerleriyle genişletilir (kaydedilir).

    Parametreler: gurultulu/temiz [N,H,W,3] float [0,1]; kimlikler: her blok için
    'görüntü_adı#blok' gibi etiketler (kayıt için).
    Dönüş: JSON'a yazılabilir sözlük (``ayar_kaydet``).
    """
    yaz = yaz or (lambda *a, **k: None)
    izgara = IZGARA if izgara is None else izgara
    n = len(gurultulu)
    if kimlikler is None:
        kimlikler = [str(i) for i in range(n)]
    t_bas = time.perf_counter()

    t0 = time.perf_counter()
    sigmalar = np.array([sigma_kestir(y) for y in gurultulu])
    sigma_ms = (time.perf_counter() - t0) * 1000.0 / max(n, 1)
    girdi = psnr(gurultulu, temiz, toplu=True)
    yaz(f"Doğrulama blokları: {n}  |  girdi PSNR {girdi.mean():.2f} dB  |  "
        f"σ̂ ortalama {sigmalar.mean():.4f} ({sigma_ms:.1f} ms/blok)")

    sonuc = {
        "olusturma": time.strftime("%Y-%m-%d %H:%M:%S"),
        "olcut": "blok ortalaması PSNR (dB), çıktı 8 bite nicelenmiş",
        "sigma_kestirimi": ("skimage.estimate_sigma" if _PYWT_VAR
                            else "estimate_sigma ile aynı algoritma (numpy, PyWavelets yok)"),
        "blok_sayisi": int(n),
        "blok_kimlikleri": list(kimlikler),
        "girdi_psnr": float(girdi.mean()),
        "girdi_ssim": float(ssim(gurultulu, temiz, toplu=True).mean()),
        "sigma_ort": float(sigmalar.mean()),
        "sigma_ms_blok": float(sigma_ms),
        "izgara": izgara,
        "sure_butcesi_sn": sure_butcesi_sn,
        "tohum": int(tohum),
        "yontemler": {},
    }

    for ad in yontemler:
        fn = YONTEMLER[ad]
        komb = _kombinasyonlar(izgara[ad])
        # Süre kestirimi: ortadaki ızgara noktası, ilk 2 blok
        orta = komb[len(komb) // 2]
        m = min(2, n)
        _, ms = sure_olc(lambda: [fn(gurultulu[i], sigma=sigmalar[i], **orta) for i in range(m)])
        ms_blok = ms / m
        tahmini_sn = ms_blok / 1000.0 * n * len(komb)
        if sure_butcesi_sn and tahmini_sn > sure_butcesi_sn:
            n_alt = int(sure_butcesi_sn / (ms_blok / 1000.0 * len(komb)))
            n_alt = int(min(n, max(16, n_alt)))
            secim = np.sort(np.random.default_rng(tohum).choice(n, size=n_alt, replace=False))
            yaz(f"[{ad}] tüm ızgara ~{tahmini_sn:.0f} sn sürecek; tohum {tohum} ile "
                f"{n_alt}/{n} blokluk alt küme kullanılıyor")
        else:
            secim = np.arange(n)

        def _tara(kombinasyonlar):
            satirlar = []
            for p in kombinasyonlar:
                ps, sureler = [], []
                for i in secim:
                    x_hat, ms = sure_olc(fn, gurultulu[i], sigma=sigmalar[i], **p)
                    ps.append(psnr(nicemle(x_hat), temiz[i]))
                    sureler.append(ms)
                satir = {**p, "psnr": float(np.mean(ps)), "ms_blok": float(np.mean(sureler))}
                satirlar.append(satir)
                yaz(f"  {ad:6s} " + " ".join(f"{a}={v}" for a, v in p.items())
                    + f"  PSNR {satir['psnr']:.3f} dB  {satir['ms_blok']:.1f} ms/blok")
            return satirlar

        t_yontem = time.perf_counter()
        tablo = _tara(komb)
        en_iyi = max(tablo, key=lambda s: s["psnr"])
        son_izgara = {a: list(v) for a, v in izgara[ad].items()}
        genisletilen = {}
        if genislet:
            for a, degerler in izgara[ad].items():
                ek = [v for v in GENISLETME.get(a, []) if v > max(degerler)]
                if len(degerler) > 1 and en_iyi[a] == max(degerler) and ek:
                    genisletilen[a] = ek
            if genisletilen:
                yaz(f"[{ad}] seçilen değer ızgara üst sınırında; ızgara genişletiliyor: {genisletilen}")
                son_izgara = {a: v + genisletilen.get(a, []) for a, v in son_izgara.items()}
                yapilan = {tuple(sorted(p.items())) for p in komb}
                tablo += _tara([p for p in _kombinasyonlar(son_izgara)
                                if tuple(sorted(p.items())) not in yapilan])
                en_iyi = max(tablo, key=lambda s: s["psnr"])
        parametreler = {a: en_iyi[a] for a in izgara[ad]}

        # Seçilen parametrelerle tüm doğrulama blokları
        ps_tum, ss_tum, ms_tum = [], [], []
        for i in range(n):
            x_hat, ms = sure_olc(fn, gurultulu[i], sigma=sigmalar[i], **parametreler)
            x_hat = nicemle(x_hat)
            ps_tum.append(psnr(x_hat, temiz[i]))
            ss_tum.append(ssim(x_hat, temiz[i]))
            ms_tum.append(ms)
        sinirda = [a for a in son_izgara
                   if len(son_izgara[a]) > 1 and parametreler[a] in (min(son_izgara[a]), max(son_izgara[a]))]
        sonuc["yontemler"][ad] = {
            "parametreler": parametreler,
            "dogrulama_psnr": float(np.mean(ps_tum)),
            "dogrulama_psnr_std_blok": float(np.std(ps_tum)),
            "dogrulama_ssim": float(np.mean(ss_tum)),
            "secim_psnr": float(en_iyi["psnr"]),
            "ms_blok": float(np.mean(ms_tum)),
            "ms_blok_sigma_dahil": float(np.mean(ms_tum) + sigma_ms),
            "izgara_sonuclari": tablo,
            "izgara_genisletme": genisletilen,
            "son_izgara": son_izgara,
            "izgara_sure_sn": float(time.perf_counter() - t_yontem),
            "alt_kume": {
                "kullanildi": bool(len(secim) < n),
                "blok_sayisi": int(len(secim)),
                "tohum": int(tohum),
                "indisler": [int(i) for i in secim] if len(secim) < n else None,
            },
            "izgara_sinirinda": sinirda,
        }
        yaz(f"[{ad}] seçilen {parametreler}  doğrulama PSNR {np.mean(ps_tum):.3f} dB, "
            f"SSIM {np.mean(ss_tum):.4f}, {np.mean(ms_tum):.1f} ms/blok"
            + (f"  (UYARI: ızgara sınırında: {sinirda})" if sinirda else ""))

    sonuc["toplam_sure_sn"] = float(time.perf_counter() - t_bas)
    return sonuc


def ayar_kaydet(ayar: dict, yol) -> None:
    """Ayar sözlüğünü JSON olarak yazar (UTF-8, Türkçe karakterler korunur)."""
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(ayar, ensure_ascii=False, indent=2), encoding="utf-8")


def ayar_yukle(yol) -> dict:
    """``ayar_kaydet`` ile yazılmış JSON'u okur."""
    return json.loads(Path(yol).read_text(encoding="utf-8"))


def secilen_parametreler(ayar: dict) -> dict:
    """Ayar sözlüğünden {yöntem: parametreler} çıkarır."""
    return {ad: d["parametreler"] for ad, d in ayar["yontemler"].items()}

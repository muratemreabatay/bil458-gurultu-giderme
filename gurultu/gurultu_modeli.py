"""Gürültü modelleri (TASARIM.md Bölüm 3, Denklem 1–8).

İçerik:
  * (1) sRGB ↔ doğrusal dönüşüm (numpy ve torch girdisi kabul eder)
  * (6) doğrusal alanda Poisson-Gauss gürültü düzeyi fonksiyonu (NLF) uydurma: v ≈ a·l + b
  * (7) normalize artıklar, maskeli FFT öz-ilintisi ve sıfır gecikmeli kanal korelasyonu
  * (8) ölçülen öz-ilintiden uzamsal çekirdek tasarımı (Wiener–Hinçin) ve uyum denetimi
  * eğitim görüntülerinden tüm parametrelerin kestirimi, JSON'a yazma/okuma
  * (2)–(5) torch tabanlı sentetik gürültü üreticisi (G, GC, PG, PGC; MPS/CPU) ve numpy sarmalayıcı

Gösterim: x temiz sRGB ∈ [0,1], y gürültülü, n = y − x, lin(·) Denklem (1).
İçe aktarıldığında hiçbir iş yapmaz.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import nnls
from scipy.signal import correlate2d

from gurultu.veri import VERI, egitim_yamalari, kutu_istatistikleri, meta_oku

SENTETIK_KOSULLAR = ("G", "GC", "PG", "PGC")
PARAMETRE_DOSYASI = VERI / "gurultu_parametreleri.json"


# ---------------------------------------------------------------------------
# (1) sRGB eğrisi
# ---------------------------------------------------------------------------
def _float_mi(x) -> None:
    if not isinstance(x, torch.Tensor):
        x = np.asarray(x)
        if not np.issubdtype(x.dtype, np.floating):
            raise TypeError("sRGB dönüşümü [0,1] aralığında float bekler; uint8 için önce to_float kullanın.")


def srgb_to_lin(x):
    """(1) sRGB → doğrusal: lin(x) = x/12.92 (x ≤ 0.04045), ((x+0.055)/1.055)^2.4 (aksi).

    numpy dizisi ya da torch tensörü alır, aynı türde döndürür (float girdi beklenir).
    """
    _float_mi(x)
    if isinstance(x, torch.Tensor):
        us = ((x.clamp_min(0.04045) + 0.055) / 1.055) ** 2.4   # dal dışı değerlerde NaN olmasın
        return torch.where(x <= 0.04045, x / 12.92, us)
    x = np.asarray(x)
    us = ((np.maximum(x, 0.04045) + 0.055) / 1.055) ** 2.4
    return np.where(x <= 0.04045, x / 12.92, us).astype(x.dtype, copy=False)


def lin_to_srgb(l):
    """(1) doğrusal → sRGB: srgb(l) = 12.92·l (l ≤ 0.0031308), 1.055·l^(1/2.4) − 0.055 (aksi).

    numpy dizisi ya da torch tensörü alır, aynı türde döndürür.
    """
    _float_mi(l)
    if isinstance(l, torch.Tensor):
        us = 1.055 * l.clamp_min(0.0031308) ** (1 / 2.4) - 0.055
        return torch.where(l <= 0.0031308, 12.92 * l, us)
    l = np.asarray(l)
    us = 1.055 * np.maximum(l, 0.0031308) ** (1 / 2.4) - 0.055
    return np.where(l <= 0.0031308, 12.92 * l, us).astype(l.dtype, copy=False)


# ---------------------------------------------------------------------------
# (6) Poisson-Gauss NLF uydurma (doğrusal alan)
# ---------------------------------------------------------------------------
def kutu_varyanslari(say, s1, s2, sx, min_say: int = 2000, l_min: float = 0.002, l_max: float = 0.9):
    """(6) Kutu başına doğrusal alan gürültü varyansı ve ortalama temiz yoğunluk.

    Girdiler [C,K] (ya da [K]) yeterli istatistiklerdir (veri.kutu_istatistikleri).
    v_b = s2/say − (s1/say)²,  l̄_b = sx/say.
    Dönüş: (l̄, v, say, gecerli) — hepsi [C,K]; gecerli = (say ≥ min_say) ∧ (l_min < l̄ < l_max).
    """
    say, s1, s2, sx = (np.atleast_2d(np.asarray(v, np.float64)) for v in (say, s1, s2, sx))
    with np.errstate(divide="ignore", invalid="ignore"):
        l_ort = np.where(say > 0, sx / np.maximum(say, 1), np.nan)
        ort = np.where(say > 0, s1 / np.maximum(say, 1), np.nan)
        v = np.where(say > 0, s2 / np.maximum(say, 1) - ort ** 2, np.nan)
    gecerli = (say >= min_say) & (l_ort > l_min) & (l_ort < l_max) & np.isfinite(v)
    return l_ort, v, say, gecerli


def pg_uydur(say, s1, s2, sx, min_say: int = 2000, l_min: float = 0.002, l_max: float = 0.9) -> dict:
    """(6) Kanal başına Poisson-Gauss NLF uydurma: v_b ≈ a·l̄_b + b, a, b ≥ 0.

    Ağırlıklı negatif olmayan en küçük kareler (scipy.optimize.nnls): her kutunun satırı √say ile
    çarpılır, yani amaç Σ_b say_b (v_b − a l̄_b − b)². R² aynı ağırlıklarla hesaplanır.
    Geçerli kutu sayısı 2'den azsa a = 0, b = ağırlıklı ortalama varyans alınır.
    Dönüş: {"a": [C], "b": [C], "r2": [C], "kutu_sayisi": [C]} (numpy).
    """
    l_ort, v, n, gecerli = kutu_varyanslari(say, s1, s2, sx, min_say, l_min, l_max)
    C = l_ort.shape[0]
    a = np.zeros(C); b = np.zeros(C); r2 = np.full(C, np.nan); kutu = gecerli.sum(1)
    for c in range(C):
        m = gecerli[c]
        if m.sum() < 2:
            if m.any():
                b[c] = max(float(np.average(v[c, m], weights=n[c, m])), 0.0)
            continue
        w = np.sqrt(n[c, m])
        A = np.stack([l_ort[c, m], np.ones(m.sum())], 1)
        (a[c], b[c]), _ = nnls(A * w[:, None], v[c, m] * w)
        tahmin = a[c] * l_ort[c, m] + b[c]
        agirlik = n[c, m]
        ort = np.average(v[c, m], weights=agirlik)
        ss_art = np.sum(agirlik * (v[c, m] - tahmin) ** 2)
        ss_top = np.sum(agirlik * (v[c, m] - ort) ** 2)
        r2[c] = 1.0 - ss_art / ss_top if ss_top > 0 else np.nan
    return {"a": a, "b": b, "r2": r2, "kutu_sayisi": kutu}


# ---------------------------------------------------------------------------
# (7) Normalize artıklar, öz-ilinti, kanal korelasyonu
# ---------------------------------------------------------------------------
def gecerli_maske(gurultulu_u8: np.ndarray, temiz_u8: np.ndarray) -> np.ndarray:
    """Kırpılmamış pikseller (tüm kanallarda): 2 < temiz < 253 ve 0 < gürültülü < 255.

    01_veri_hazirla.py'deki kutu istatistikleriyle aynı kural. uint8 [...,3] → bool [...].
    """
    m = (temiz_u8 > 2) & (temiz_u8 < 253) & (gurultulu_u8 > 0) & (gurultulu_u8 < 255)
    return m.all(-1)


def _floata(u) -> np.ndarray:
    u = np.asarray(u)
    return u.astype(np.float32) / 255.0 if u.dtype == np.uint8 else u.astype(np.float32, copy=False)


def _parametre_bicimle(p, z_ndim: int) -> np.ndarray:
    """σ ya da a/b parametresini [N,H,W,C] artıklarla yayınlanabilir biçime getirir.
    Skaler → skaler; [C] → kanal başına; [N] → görüntü/yama başına; [N,C] → ikisi birden."""
    p = np.asarray(p, np.float32)
    if p.ndim == 0:
        return p
    if p.ndim == 1 and p.shape[0] == 3:
        return p
    if p.ndim == 1:
        return p.reshape(-1, *([1] * (z_ndim - 1)))
    return p.reshape(p.shape[0], *([1] * (z_ndim - 2)), p.shape[-1])


def normalize_artik_srgb(gurultulu, temiz, sigma) -> np.ndarray:
    """(7) GC için normalize artık: z = (y − x)/σ_i (sRGB alanı).

    gurultulu, temiz: uint8 ya da float [...,H,W,3]; sigma: skaler, [N] ya da [N,3].
    """
    y, x = _floata(gurultulu), _floata(temiz)
    return (y - x) / _parametre_bicimle(sigma, y.ndim)


def normalize_artik_lin(gurultulu, temiz, a, b, taban: float = 1e-10) -> np.ndarray:
    """(7) PGC için normalize artık: z = (lin(y) − lin(x)) / sqrt(a·lin(x) + b) (doğrusal alan).

    a, b: [3] (kanal başına) ya da [N,3]. Paydanın karesi `taban` altına inmez.
    """
    y, x = _floata(gurultulu), _floata(temiz)
    lx = srgb_to_lin(x)
    var = _parametre_bicimle(a, y.ndim) * lx + _parametre_bicimle(b, y.ndim)
    return (srgb_to_lin(y) - lx) / np.sqrt(np.maximum(var, taban))


def _ortalama_cikar(z: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Her yama ve kanal için geçerli piksellerin ortalamasını çıkarır, geçersizleri 0 yapar.
    z [N,H,W,C], m [N,H,W] (bool)."""
    mf = m[..., None].astype(np.float32)
    n = np.maximum(mf.sum((1, 2), keepdims=True), 1.0)
    ort = (z * mf).sum((1, 2), keepdims=True) / n
    return (z - ort) * mf


def _hizli_boy(n: int) -> int:
    """n'den büyük ya da eşit, 8'in katı FFT boyu."""
    return int(np.ceil(n / 8) * 8)


def ozilinti(z: np.ndarray, r: int = 4, maske: np.ndarray | None = None, ham: bool = False):
    """(7) Dairesel olmayan, ortalaması çıkarılmış uzamsal öz-ilinti, |Δ| ≤ r penceresinde.

    z: [N,H,W,C] (ya da [H,W,C]) normalize artık; maske: [N,H,W] bool (None = tümü geçerli).
    Her yama/kanal için ortalama çıkarılır; z·m sıfır dolgulu FFT ile (boy ≥ H+r, sarmalama yok)
    öz-ilintilenir ve her gecikmedeki toplam, aynı yolla hesaplanan örtüşen geçerli piksel sayısına
    bölünür (maske yoksa bu (H−|Δy|)(W−|Δx|) olur). Toplamlar yama ve kanal üzerinden havuzlanır.
    Dönüş: R [(2r+1),(2r+1)], R[r,r] = 1 (gecikme 0 merkezde). ham=True ise (pay, payda) döner;
    böylece birden çok çağrının toplamı biriktirilip sonra R = (pay/payda)/(pay/payda)[r,r] alınabilir.
    """
    z = np.asarray(z, np.float32)
    if z.ndim == 3:
        z = z[None]
        maske = None if maske is None else np.asarray(maske)[None]
    N, H, W, C = z.shape
    m = np.ones((N, H, W), bool) if maske is None else np.asarray(maske, bool)
    zc = _ortalama_cikar(z, m)
    s = (_hizli_boy(H + r), _hizli_boy(W + r))
    Fz = np.fft.rfft2(zc, s=s, axes=(1, 2))
    pay = np.fft.irfft2((Fz.real ** 2 + Fz.imag ** 2).sum((0, 3)), s=s)
    Fm = np.fft.rfft2(m.astype(np.float32), s=s, axes=(1, 2))
    payda = C * np.fft.irfft2((Fm.real ** 2 + Fm.imag ** 2).sum(0), s=s)
    # gecikme Δ, (Δ mod boy) indisinde; merkeze kaydırıp pencereyi kes
    pay = np.roll(pay, (r, r), axis=(0, 1))[:2 * r + 1, :2 * r + 1].astype(np.float64)
    payda = np.round(np.roll(payda, (r, r), axis=(0, 1))[:2 * r + 1, :2 * r + 1]).astype(np.float64)
    if ham:
        return pay, payda
    oto = pay / np.maximum(payda, 1)
    return oto / oto[r, r]


def kanal_korelasyonu(z: np.ndarray, maske: np.ndarray | None = None, ham: bool = False):
    """(7) Sıfır gecikmede 3×3 kanal korelasyon matrisi C (yama/kanal ortalaması çıkarılmış z).

    ham=True ise (S, n) döner: S = Σ z zᵀ (3×3), n = geçerli piksel sayısı (biriktirme için).
    """
    z = np.asarray(z, np.float32)
    if z.ndim == 3:
        z = z[None]
        maske = None if maske is None else np.asarray(maske)[None]
    m = np.ones(z.shape[:3], bool) if maske is None else np.asarray(maske, bool)
    zc = _ortalama_cikar(z, m).reshape(-1, z.shape[-1]).astype(np.float64)
    S = zc.T @ zc
    n = float(m.sum())
    if ham:
        return S, n
    return kovaryanstan_korelasyon(S / n)


def kovaryanstan_korelasyon(K: np.ndarray) -> np.ndarray:
    """Kovaryans matrisini korelasyon matrisine çevirir."""
    d = np.sqrt(np.diag(K))
    return K / np.outer(d, d)


# ---------------------------------------------------------------------------
# (8) Çekirdek tasarımı
# ---------------------------------------------------------------------------
def cekirdek_tasarla(R: np.ndarray, k: int = 9, N: int = 64) -> np.ndarray:
    """(8) Ölçülen öz-ilinti R'den uzamsal çekirdek h tasarlar (Wiener–Hinçin).

    R'yi N×N ızgaraya merkezli koy, gecikme 0'ı (0,0) indisine kaydır, S = max(Re FFT(R), 0)
    (güç spektrumu; negatif kısımlar geçerli bir öz-ilinti için kırpılır), h = IFFT(√S) (sıfır fazlı),
    merkeze kaydır, k×k kırp, Σh² = 1 normalize et. Böylece h'nin öz-ilintisi ≈ R olur.
    """
    R = np.asarray(R, np.float64)
    r = R.shape[0] // 2
    c = N // 2
    G = np.zeros((N, N))
    G[c - r:c + r + 1, c - r:c + r + 1] = R
    S = np.maximum(np.fft.fft2(np.fft.ifftshift(G)).real, 0.0)
    h_tam = np.fft.fftshift(np.fft.ifft2(np.sqrt(S)).real)
    y = k // 2
    h = h_tam[c - y:c + y + 1, c - y:c + y + 1]
    return h / np.sqrt(np.sum(h ** 2))


def cekirdek_ozilinti(h: np.ndarray, r: int = 4) -> np.ndarray:
    """(4)/(8) Çekirdek h'nin deterministik öz-ilintisi ρ_h, |Δ| ≤ r penceresi, merkez = 1.

    η = h ⊛ ε (ε beyaz, birim varyans) alanının kuramsal öz-ilintisidir: ρ_h(Δ) = Σ_p h(p)h(p+Δ)/Σh².
    """
    h = np.asarray(h, np.float64)
    A = correlate2d(h, h, mode="full")
    c = h.shape[0] - 1
    A = A[c - r:c + r + 1, c - r:c + r + 1]
    return A / A[r, r]


def cekirdek_uyum_hatasi(h: np.ndarray, R: np.ndarray) -> dict:
    """(8) Doğrulama: tasarlanan h'nin öz-ilintisi ile hedef R arasındaki fark (|Δ| ≤ r)."""
    r = np.asarray(R).shape[0] // 2
    fark = cekirdek_ozilinti(h, r) - R
    return {"maks_mutlak": float(np.abs(fark).max()), "rmse": float(np.sqrt(np.mean(fark ** 2)))}


def kanal_cholesky(C: np.ndarray) -> np.ndarray:
    """(4) C = L Lᵀ için alt üçgensel L. C pozitif tanımlı değilse köşegene küçük sayı eklenir."""
    C = np.asarray(C, np.float64)
    for ek in (0.0, 1e-6, 1e-4, 1e-2):
        try:
            return np.linalg.cholesky(C + ek * np.eye(len(C)))
        except np.linalg.LinAlgError:
            continue
    raise ValueError("Kanal korelasyon matrisi Cholesky ayrışımına uygun değil.")


# ---------------------------------------------------------------------------
# Eğitim görüntülerinden parametre kestirimi
# ---------------------------------------------------------------------------
def parametreleri_kestir(egitim_adlari: list[str], r: int = 4, k: int = 9, N: int = 64,
                         bolunme_kaynagi: str = "bilinmiyor", ayrintili: bool = True) -> dict:
    """Gürültü parametrelerini YALNIZCA verilen eğitim görüntülerinden kestirir.

    Görüntü başına:
      * sigma : tam görüntüde sRGB artığının std'si (meta srgb_std_tum) → G, GC için σ_i
      * a, b, r2 : (6) doğrusal alan NLF uydurması (kanal başına) → PG, PGC için a_i, b_i
    Global (tüm eğitim yamaları, kırpılmış pikseller maskeli, havuzlanmış):
      * R_srgb, C_srgb : z = n/σ_i için (7) öz-ilinti ve kanal korelasyonu → h_srgb (8)
      * R_lin,  C_lin  : z = (lin(y)−lin(x))/sqrt(a lin(x)+b) için aynıları → h_lin (8)
      * cekirdek_uyum_hatasi : ρ_h ile R arasındaki en büyük mutlak fark (rmse ayrıca)
      * z_varyans : normalize artıkların gecikme-0 varyansı (≈1 olmalı; tutarlılık denetimi)
    """
    goruntuler = {}
    birikim = {d: {"pay": 0.0, "payda": 0.0, "S": 0.0, "n": 0.0} for d in ("srgb", "lin")}
    for i, ad in enumerate(egitim_adlari):
        meta = meta_oku(ad)
        sigma = float(meta["srgb_std_tum"])
        nlf = pg_uydur(**kutu_istatistikleri(ad))
        goruntuler[ad] = {"sigma": sigma, "a": nlf["a"].tolist(), "b": nlf["b"].tolist(),
                          "r2": nlf["r2"].tolist(), "kutu_sayisi": nlf["kutu_sayisi"].tolist()}
        g, t, _ = egitim_yamalari([ad])
        m = gecerli_maske(g, t)
        for alan, z in (("srgb", normalize_artik_srgb(g, t, sigma)),
                        ("lin", normalize_artik_lin(g, t, nlf["a"], nlf["b"]))):
            pay, payda = ozilinti(z, r, m, ham=True)
            S, n = kanal_korelasyonu(z, m, ham=True)
            bk = birikim[alan]
            bk["pay"] += pay; bk["payda"] += payda; bk["S"] += S; bk["n"] += n
        if ayrintili and ((i + 1) % 20 == 0 or i + 1 == len(egitim_adlari)):
            print(f"  parametre kestirimi: {i + 1}/{len(egitim_adlari)} görüntü", flush=True)

    p = {"surum": 1, "olusturma": _dt.datetime.now().isoformat(timespec="seconds"),
         "bolunme_kaynagi": bolunme_kaynagi, "egitim_adlari": list(egitim_adlari),
         "r": r, "k": k, "N": N, "goruntuler": goruntuler,
         "cekirdek_uyum_hatasi": {}, "cekirdek_uyum_rmse": {}, "z_varyans": {}}
    for alan, bk in birikim.items():
        oto = bk["pay"] / np.maximum(bk["payda"], 1)
        R = oto / oto[r, r]
        C = kovaryanstan_korelasyon(bk["S"] / bk["n"])
        h = cekirdek_tasarla(R, k, N)
        hata = cekirdek_uyum_hatasi(h, R)
        p[f"R_{alan}"] = R
        p[f"C_{alan}"] = C
        p[f"h_{alan}"] = h
        p[f"h_ozilinti_{alan}"] = cekirdek_ozilinti(h, r)
        p["cekirdek_uyum_hatasi"][alan] = hata["maks_mutlak"]
        p["cekirdek_uyum_rmse"][alan] = hata["rmse"]
        p["z_varyans"][alan] = float(oto[r, r])
    return p


_MATRIS_ANAHTARLARI = ("R_srgb", "C_srgb", "h_srgb", "h_ozilinti_srgb",
                       "R_lin", "C_lin", "h_lin", "h_ozilinti_lin")


def parametreleri_kaydet(p: dict, yol: Path | str | None = None) -> Path:
    """Parametre sözlüğünü JSON'a yazar (varsayılan veri/gurultu_parametreleri.json, atomik)."""
    yol = Path(yol) if yol is not None else PARAMETRE_DOSYASI

    def _donustur(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, dict):
            return {kk: _donustur(vv) for kk, vv in v.items()}
        if isinstance(v, (list, tuple)):
            return [_donustur(vv) for vv in v]
        return v

    yol.parent.mkdir(parents=True, exist_ok=True)
    gecici = yol.with_suffix(".json.tmp")
    with open(gecici, "w", encoding="utf-8") as f:
        json.dump(_donustur(p), f, ensure_ascii=False, indent=1)
    os.replace(gecici, yol)
    return yol


def parametreleri_yukle(yol: Path | str | None = None) -> dict:
    """JSON'dan parametreleri okur; matrisleri ve görüntü başına a, b'yi numpy dizisine çevirir."""
    yol = Path(yol) if yol is not None else PARAMETRE_DOSYASI
    if not yol.exists():
        raise FileNotFoundError(f"{yol} yok; önce betikler/02_bolunme_ve_parametreler.py çalıştırılmalı.")
    with open(yol, encoding="utf-8") as f:
        p = json.load(f)
    for anahtar in _MATRIS_ANAHTARLARI:
        if anahtar in p:
            p[anahtar] = np.asarray(p[anahtar], np.float64)
    for d in p["goruntuler"].values():
        for anahtar in ("a", "b", "r2"):
            d[anahtar] = np.asarray(d[anahtar], np.float64)
    return p


def kosul_cekirdegi(p: dict, kosul: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Koşula göre (h, L): GC → (h_srgb, chol(C_srgb)), PGC → (h_lin, chol(C_lin)), diğerleri (None, None)."""
    if kosul == "GC":
        return np.asarray(p["h_srgb"]), kanal_cholesky(p["C_srgb"])
    if kosul == "PGC":
        return np.asarray(p["h_lin"]), kanal_cholesky(p["C_lin"])
    return None, None


def goruntu_parametre_dizileri(p: dict, adlar: list[str]) -> dict:
    """Verilen görüntü sırasıyla numpy dizileri: sigma [n], a [n,3], b [n,3] (float32)."""
    eksik = [ad for ad in adlar if ad not in p["goruntuler"]]
    if eksik:
        raise KeyError(f"Parametre dosyasında olmayan {len(eksik)} görüntü var (ör. {eksik[0]}); "
                       "02_bolunme_ve_parametreler.py yeniden çalıştırılmalı.")
    g = p["goruntuler"]
    return {"sigma": np.array([g[ad]["sigma"] for ad in adlar], np.float32),
            "a": np.stack([np.asarray(g[ad]["a"], np.float32) for ad in adlar]),
            "b": np.stack([np.asarray(g[ad]["b"], np.float32) for ad in adlar])}


# ---------------------------------------------------------------------------
# (2)–(5) Sentetik gürültü üreticisi (torch; MPS ya da CPU)
# ---------------------------------------------------------------------------
def iliskili_alan(B: int, H: int, W: int, h: torch.Tensor, L: torch.Tensor,
                  gen: torch.Generator | None = None) -> torch.Tensor:
    """(4) İlişkili gürültü alanı η = L · (h ⊛ ε), ε ~ N(0, I) iid.

    ε [B,3,H+k−1,W+k−1] üretilir, her kanala aynı h ile depthwise conv2d (valid) uygulanır,
    sonra kanallar L ile karıştırılır (einsum). Σh² = 1 olduğundan her kanalın varyansı C_cc = 1;
    Cov(η_c(p), η_c'(p+Δ)) = C_cc' · ρ_h(Δ). (conv2d çapraz ilinti yapar; ρ_h çekirdek
    ters çevrilince değişmediği için fark etmez.)
    """
    k = h.shape[-1]
    eps = torch.randn(B, 3, H + k - 1, W + k - 1, generator=gen, device=h.device, dtype=h.dtype)
    agirlik = h.reshape(1, 1, k, k).repeat(3, 1, 1, 1)
    alan = F.conv2d(eps, agirlik, groups=3)
    return torch.einsum("ij,bjhw->bihw", L, alan)


def _tensore(v, B: int, sekil: tuple, cihaz, dtype=torch.float32) -> torch.Tensor:
    """Skaler/dizi/tensör parametreyi cihazda [B, *sekil] tensöre yayar."""
    t = v if isinstance(v, torch.Tensor) else torch.as_tensor(np.asarray(v, np.float32))
    t = t.to(device=cihaz, dtype=dtype)
    return t.expand(B, *sekil) if t.dim() < 1 + len(sekil) else t


@torch.no_grad()
def sentetik_gurultulu(temiz: torch.Tensor, kosul: str, sigma=None, a=None, b=None,
                       h: torch.Tensor | None = None, L: torch.Tensor | None = None,
                       gen: torch.Generator | None = None) -> torch.Tensor:
    """Temiz sRGB yığınından sentetik gürültülü yığın üretir (cihazda; MPS'te çalışır).

    temiz: [B,3,H,W] float ∈ [0,1]. kosul ∈ {"G","GC","PG","PGC"}.
    sigma: [B] (G, GC); a, b: [B,3] (PG, PGC); h: [k,k], L: [3,3] (GC, PGC) — tensör ya da dizi.
      (2) G  : y = Q(clip(x + σ ε))
      (3) PG : l = lin(x), l_y = l + sqrt(a l + b) ⊙ ε, y = Q(clip(srgb(clip(l_y, 0, 1))))
      (4) GC / PGC: yukarıda ε yerine η = L·(h ⊛ ε)
      (5) Q(y) = round(255 y)/255, clip [0,1]
    Dönüş: [B,3,H,W] float32, 8 bit nicelenmiş.
    """
    if kosul not in SENTETIK_KOSULLAR:
        raise ValueError(f"Bilinmeyen sentetik koşul: {kosul}")
    x = temiz.float()
    B, C, H, W = x.shape
    cihaz = x.device
    if kosul in ("GC", "PGC"):
        if h is None or L is None:
            raise ValueError(f"{kosul} için h ve L gerekli.")
        h_t = torch.as_tensor(np.asarray(h, np.float32)) if not isinstance(h, torch.Tensor) else h
        L_t = torch.as_tensor(np.asarray(L, np.float32)) if not isinstance(L, torch.Tensor) else L
        eps = iliskili_alan(B, H, W, h_t.to(cihaz, torch.float32), L_t.to(cihaz, torch.float32), gen)
    else:
        eps = torch.randn(x.shape, generator=gen, device=cihaz, dtype=torch.float32)
    if kosul in ("G", "GC"):
        s = _tensore(sigma, B, (), cihaz).reshape(B, 1, 1, 1)
        y = x + s * eps                                                    # (2)
    else:
        a_t = _tensore(a, B, (3,), cihaz).reshape(B, 3, 1, 1)
        b_t = _tensore(b, B, (3,), cihaz).reshape(B, 3, 1, 1)
        l = srgb_to_lin(x)
        l_y = (l + torch.sqrt((a_t * l + b_t).clamp_min(0)) * eps).clamp(0, 1)   # (3)
        y = lin_to_srgb(l_y)
    return torch.round(y.clamp(0, 1) * 255) / 255                          # (5)


def sentetik_ornek_np(temiz, kosul: str, sigma=None, a=None, b=None, h=None, L=None,
                      tohum: int = 0, cihaz: str = "cpu") -> np.ndarray:
    """sentetik_gurultulu için numpy sarmalayıcı (şekiller ve analiz için).

    temiz: uint8 ya da float [H,W,3] veya [N,H,W,3]; sigma skaler ya da [N]; a, b [3] ya da [N,3];
    h [k,k], L [3,3] numpy. Dönüş: aynı düzende float32 ∈ [0,1] (8 bit nicelenmiş).
    """
    x = _floata(temiz)
    tek = x.ndim == 3
    if tek:
        x = x[None]
    xt = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).to(cihaz)
    gen = torch.Generator(device=cihaz)
    gen.manual_seed(int(tohum))
    y = sentetik_gurultulu(xt, kosul, sigma, a, b, h, L, gen)
    y = y.cpu().numpy().transpose(0, 2, 3, 1)
    return y[0] if tek else y

"""Değerlendirme metrikleri: PSNR ve SSIM (Denklem 10), 8 bit niceleme (Denklem 5)
ve çalışma süresi ölçümü.

Tüm görüntüler [0,1] aralığında float kabul edilir (veri aralığı = 1).
Biçim: tek görüntü [H,W,3]; toplu hesapta [N,H,W,3] ve ``toplu=True``.
"""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from skimage.metrics import structural_similarity

# Özdeş görüntülerde MSE = 0 olur ve PSNR sonsuza gider. Tablolar ve ortalamalar
# bozulmasın diye MSE bu alt sınırla kırpılır, yani PSNR en fazla 100 dB olur.
MSE_ALT_SINIR = 1e-10


def mse(tahmin: np.ndarray, temiz: np.ndarray, toplu: bool = False):
    """Ortalama kare hata. ``toplu=True`` ise ilk eksendeki her örnek için ayrı değer döner."""
    a = np.asarray(tahmin, dtype=np.float64)
    b = np.asarray(temiz, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Boyutlar uyuşmuyor: {a.shape} ve {b.shape}")
    fark2 = (a - b) ** 2
    if toplu:
        return fark2.reshape(len(fark2), -1).mean(axis=1)
    return float(fark2.mean())


def psnr(tahmin: np.ndarray, temiz: np.ndarray, toplu: bool = False):
    """(10) PSNR = 10·log10(1 / MSE), veri aralığı 1.

    MSE, ``MSE_ALT_SINIR`` ile alttan kırpılır (özdeş görüntüde 100 dB).
    """
    m = np.maximum(mse(tahmin, temiz, toplu=toplu), MSE_ALT_SINIR)
    deger = 10.0 * np.log10(1.0 / m)
    return deger if toplu else float(deger)


def ssim(tahmin: np.ndarray, temiz: np.ndarray, toplu: bool = False):
    """(10) SSIM: skimage ``structural_similarity(channel_axis=-1, data_range=1.0)``.

    Varsayılan 7×7 kayan pencere kullanılır; renkli görüntüde kanal ortalamasıdır.
    """
    if toplu:
        return np.array([ssim(a, b) for a, b in zip(tahmin, temiz)], dtype=np.float64)
    a = np.asarray(tahmin, dtype=np.float32)
    b = np.asarray(temiz, dtype=np.float32)
    return float(structural_similarity(a, b, channel_axis=-1, data_range=1.0))


def nicemle(x: np.ndarray) -> np.ndarray:
    """(5) Q(clip(x)) = round(255·clip(x, 0, 1)) / 255.

    Değerlendirmede bütün yöntemlerin çıktısı kaydedilmiş bir 8 bit görüntü gibi
    ele alınır; böylece uint8 çıktı veren NLM ile float çıktı veren yöntemler
    aynı koşulda karşılaştırılır.
    """
    return (np.round(np.clip(x, 0.0, 1.0) * 255.0) / 255.0).astype(np.float32)


def senkronize(cihaz: Any = None) -> None:
    """GPU kuyruğundaki işler bitene kadar bekler (MPS/CUDA); CPU'da bir şey yapmaz."""
    if cihaz is None:
        return
    c = str(cihaz)
    if c.startswith("mps") or c.startswith("cuda"):
        import torch  # yalnızca GPU ölçümünde gerekir

        if c.startswith("mps"):
            torch.mps.synchronize()
        else:
            torch.cuda.synchronize()


def sure_olc(fn: Callable, *args, cihaz: Any = None, **kwargs):
    """``fn(*args, **kwargs)`` çağrısının duvar saati süresini ölçer.

    GPU'da (``cihaz`` 'mps' ya da 'cuda') ölçümün başında ve sonunda senkronize
    edilir; aksi hâlde eşzamansız çekirdekler yüzünden süre eksik ölçülür.

    Dönüş: ``(sonuc, sure_ms)``.
    """
    senkronize(cihaz)
    t0 = time.perf_counter()
    sonuc = fn(*args, **kwargs)
    senkronize(cihaz)
    return sonuc, (time.perf_counter() - t0) * 1000.0

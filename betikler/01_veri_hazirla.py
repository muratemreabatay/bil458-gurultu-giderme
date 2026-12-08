"""SIDD-Small sRGB verisini diske zip/tar kaydetmeden akış hâlinde işler.

Her sahne örneği (gürültülü + temiz PNG çifti) için:
  * meta veri (sahne no, telefon, ISO, ...)
  * eğitim yamaları   : P adet 64x64 rastgele yama (gürültülü, temiz)
  * değerlendirme blokları: K adet 256x256 rastgele blok (gürültülü, temiz)
  * demo kırpıntısı  : 512x512 merkez kırpıntı
  * tam görüntü üzerinden gürültü istatistikleri (sRGB std, doğrusal alanda
    yoğunluk-kutulu varyans için yeterli istatistikler)
veri/islenmis/<ad>.npz dosyasına yazılır. Tar akışı bittiğinde ham PNG'ler
diskte kalmaz.

Kullanım:  python 01_veri_hazirla.py [--url URL] [--limit N]
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "veri" / "islenmis"
VARSAYILAN_URL = ("https://huggingface.co/datasets/Anbinh93/image_restoration/"
                  "resolve/main/SIDD_Small.tar")
DESEN = re.compile(r"Data/(\d{4}_\d{3}_[A-Z0-9]{2}_\d+_\d+_\d+_[A-Z])/(NOISY|GT)_SRGB_010\.PNG$")

P_YAMA, YAMA = 300, 64
K_BLOK, BLOK = 16, 256
DEMO = 512
N_KUTU = 64  # doğrusal yoğunluk kutuları


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    """sRGB EOTF (IEC 61966-2-1). x in [0,1]."""
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def ad_coz(ad: str) -> dict:
    inst, sahne, tel, iso, enstantane, sicaklik, parlaklik = ad.split("_")
    return dict(ad=ad, ornek=int(inst), sahne=int(sahne), telefon=tel, iso=int(iso),
                enstantane=int(enstantane), sicaklik=int(sicaklik), parlaklik=parlaklik)


def png_oku(b: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("PNG çözülemedi")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def rastgele_konum(rng, h, w, boy, adet):
    ys = rng.integers(0, h - boy + 1, size=adet)
    xs = rng.integers(0, w - boy + 1, size=adet)
    return np.stack([ys, xs], 1)


def cift_isle(ad: str, gurultulu: np.ndarray, temiz: np.ndarray, sira: int) -> None:
    assert gurultulu.shape == temiz.shape, (ad, gurultulu.shape, temiz.shape)
    h, w, _ = temiz.shape
    rng = np.random.default_rng(10_000 + sira)

    yk = rastgele_konum(rng, h, w, YAMA, P_YAMA)
    bk = rastgele_konum(rng, h, w, BLOK, K_BLOK)
    yama_g = np.stack([gurultulu[y:y + YAMA, x:x + YAMA] for y, x in yk])
    yama_t = np.stack([temiz[y:y + YAMA, x:x + YAMA] for y, x in yk])
    blok_g = np.stack([gurultulu[y:y + BLOK, x:x + BLOK] for y, x in bk])
    blok_t = np.stack([temiz[y:y + BLOK, x:x + BLOK] for y, x in bk])
    cy, cx = (h - DEMO) // 2, (w - DEMO) // 2
    demo_g = gurultulu[cy:cy + DEMO, cx:cx + DEMO].copy()
    demo_t = temiz[cy:cy + DEMO, cx:cx + DEMO].copy()

    # --- tam görüntü gürültü istatistikleri ---
    xg = temiz.astype(np.float32) / 255.0
    yg = gurultulu.astype(np.float32) / 255.0
    n = yg - xg
    srgb_std = n.reshape(-1, 3).std(0)                      # kanal başına
    srgb_std_tum = float(n.std())
    lx = srgb_to_lin(xg)
    ln = srgb_to_lin(yg) - lx
    kutu = np.clip((lx * N_KUTU).astype(np.int64), 0, N_KUTU - 1)
    # kırpılmış pikselleri dışarıda bırak
    gecerli = (temiz > 2) & (temiz < 253) & (gurultulu > 0) & (gurultulu < 255)
    say = np.zeros((3, N_KUTU)); s1 = np.zeros((3, N_KUTU)); s2 = np.zeros((3, N_KUTU)); sx = np.zeros((3, N_KUTU))
    for c in range(3):
        m = gecerli[..., c]
        k = kutu[..., c][m]; v = ln[..., c][m].astype(np.float64); lv = lx[..., c][m].astype(np.float64)
        say[c] = np.bincount(k, minlength=N_KUTU)
        s1[c] = np.bincount(k, weights=v, minlength=N_KUTU)
        s2[c] = np.bincount(k, weights=v * v, minlength=N_KUTU)
        sx[c] = np.bincount(k, weights=lv, minlength=N_KUTU)

    meta = ad_coz(ad)
    meta.update(yukseklik=h, genislik=w, srgb_std=srgb_std.tolist(), srgb_std_tum=srgb_std_tum,
                girdi_psnr=float(10 * np.log10(1.0 / np.mean(n.astype(np.float64) ** 2))))
    np.savez(CIKTI / f"{ad}.npz",
             yama_gurultulu=yama_g, yama_temiz=yama_t, yama_konum=yk,
             blok_gurultulu=blok_g, blok_temiz=blok_t, blok_konum=bk,
             demo_gurultulu=demo_g, demo_temiz=demo_t,
             kutu_say=say, kutu_s1=s1, kutu_s2=s2, kutu_sx=sx,
             meta=np.array(json.dumps(meta)))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=VARSAYILAN_URL)
    ap.add_argument("--limit", type=int, default=0, help="test için en fazla N çift")
    a = ap.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    mevcut = {p.stem for p in CIKTI.glob("*.npz")}
    print(f"Mevcut işlenmiş çift: {len(mevcut)}", flush=True)

    t0 = time.time(); bekleyen: dict[str, dict] = {}; tamam = 0; okunan = 0
    metas = []
    req = urllib.request.Request(a.url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=120) as yanit:
        with tarfile.open(fileobj=yanit, mode="r|") as tar:
            for uye in tar:
                if not uye.isfile():
                    continue
                okunan += uye.size
                m = DESEN.search(uye.name)
                if not m:
                    continue
                ad, tur = m.group(1), m.group(2)
                if ad in mevcut:
                    continue
                b = tar.extractfile(uye).read()
                bekleyen.setdefault(ad, {})[tur] = png_oku(b)
                if len(bekleyen[ad]) == 2:
                    cift = bekleyen.pop(ad)
                    meta = cift_isle(ad, cift["NOISY"], cift["GT"], sira=len(mevcut) + tamam)
                    metas.append(meta); tamam += 1
                    gecen = time.time() - t0
                    print(f"[{tamam:3d}] {ad}  {meta['yukseklik']}x{meta['genislik']}  "
                          f"girdi PSNR {meta['girdi_psnr']:.2f} dB  {okunan/1e9:.2f} GB  {gecen:.0f} sn",
                          flush=True)
                    if a.limit and tamam >= a.limit:
                        break
    if bekleyen:
        print("UYARI: eşi gelmeyen dosyalar:", list(bekleyen), flush=True)
    print(f"Bitti: {tamam} yeni çift, {time.time()-t0:.0f} sn", flush=True)


if __name__ == "__main__":
    sys.exit(main())

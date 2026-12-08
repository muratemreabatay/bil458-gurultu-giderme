"""Veri erişimi: işlenmiş SIDD-Small çiftleri (veri/islenmis/<ad>.npz).

01_veri_hazirla.py her gürültülü/temiz çift için bir .npz yazar (anahtarlar TASARIM.md Bölüm 2).
Bu modül şunları sağlar:
  * yollar: KOK, VERI, ISLENMIS, SONUC
  * meta_tablosu()  : tüm görüntülerin meta verisi (pandas; veri/meta.csv önbelleği)
  * bolunme_yukle() : sahne düzeyinde eğitim/doğrulama/test bölünmesi
  * egitim_yamalari(), bloklar(), demo_kirpinti(), kutu_istatistikleri(), to_float()

.npz dosyaları sıkıştırılmamıştır; np.load yalnızca istenen anahtarı okur, bu yüzden
örneğin yalnız meta ya da yalnız yamalar okunduğunda dosyanın geri kalanı belleğe gelmez.
İçe aktarıldığında hiçbir iş yapmaz (yalnızca yol sabitlerini hesaplar).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def _kok_bul() -> Path:
    """Proje kökünü (TASARIM.md'nin bulunduğu `proje/` klasörü) bulur.

    Öncelik: BIL458_KOK ortam değişkeni → bu dosyanın konumu → çalışma klasörü ve üstleri.
    Notebook hücresinde `__file__` olmadığı için son seçenek kullanılır.
    """
    ortam = os.environ.get("BIL458_KOK")
    if ortam:
        return Path(ortam).expanduser().resolve()
    try:
        return Path(__file__).resolve().parents[1]
    except NameError:
        pass
    for aday in [Path.cwd(), *Path.cwd().parents]:
        if (aday / "veri" / "islenmis").is_dir():
            return aday
        if (aday / "proje" / "veri" / "islenmis").is_dir():
            return aday / "proje"
    return Path.cwd()


KOK = _kok_bul()
VERI = KOK / "veri"
ISLENMIS = VERI / "islenmis"
SONUC = KOK / "sonuclar"

# Yedek bölünme kuralı (veri/bolunme.json yoksa): kesin bölünmeyle aynı — sahne 1–5, 9, 10 eğitim; 6 doğrulama; 7, 8 test.
GECICI_SAHNELER = {"egitim": [1, 2, 3, 4, 5, 9, 10], "dogrulama": [6], "test": [7, 8]}  # bolunme.json ile aynı


def npz_yolu(ad: str) -> Path:
    """Görüntü adına karşılık gelen işlenmiş .npz dosyasının yolu."""
    return ISLENMIS / f"{ad}.npz"


def _meta_oku(yol: Path) -> dict:
    """Bir .npz dosyasından yalnızca meta JSON dizgesini okur ve düz sözlüğe çevirir."""
    with np.load(yol) as d:
        m = json.loads(str(d["meta"]))
    std = m.pop("srgb_std")
    m["srgb_std_r"], m["srgb_std_g"], m["srgb_std_b"] = (float(s) for s in std)
    return m


def meta_tablosu(yenile: bool = False) -> pd.DataFrame:
    """Tüm işlenmiş görüntülerin meta tablosu (satır = görüntü, ada göre sıralı).

    Sütunlar: ad, ornek, sahne, telefon, iso, enstantane, sicaklik, parlaklik, yukseklik, genislik,
    srgb_std_r/g/b, srgb_std_tum, girdi_psnr.
    Sonuç veri/meta.csv'ye önbelleklenir; klasördeki .npz kümesi değişmişse yeniden kurulur.
    Okunamayan (ör. hâlâ yazılmakta olan) dosyalar atlanır ve bu durumda önbellek yazılmaz.
    """
    dosyalar = sorted(ISLENMIS.glob("*.npz"))
    adlar = [p.stem for p in dosyalar]
    onbellek = VERI / "meta.csv"
    if not yenile and onbellek.exists():
        df = pd.read_csv(onbellek, dtype={"ad": str, "telefon": str, "parlaklik": str},
                         keep_default_na=False)
        if sorted(df["ad"]) == adlar:
            return df
    satirlar, okunamayan = [], []
    for p in dosyalar:
        try:
            satirlar.append(_meta_oku(p))
        except Exception:  # yazılmakta olan ya da bozuk dosya
            okunamayan.append(p.stem)
    df = pd.DataFrame(satirlar)
    if len(df):
        df = df.sort_values("ad").reset_index(drop=True)
    if okunamayan:
        print(f"UYARI: {len(okunamayan)} dosya okunamadı (indirme sürüyor olabilir), "
              f"meta.csv önbelleği yazılmadı: {okunamayan[:3]}...")
    elif len(df):
        gecici = onbellek.with_suffix(".csv.tmp")
        df.to_csv(gecici, index=False)
        os.replace(gecici, onbellek)
    return df


def bolunme_yukle(uyar: bool = True) -> dict:
    """Sahne düzeyinde bölünmeyi döndürür: {"egitim": [...], "dogrulama": [...], "test": [...],
    "sahneler": {...}, "kaynak": "bolunme.json" | "gecici"}.

    veri/bolunme.json varsa olduğu gibi okunur. Yoksa TASARIM.md'deki geçici kural uygulanır
    (sahne 1–7 eğitim, 8 doğrulama, 9–10 test); bu durumda dosya YAZILMAZ.
    """
    yol = VERI / "bolunme.json"
    if yol.exists():
        with open(yol, encoding="utf-8") as f:
            b = json.load(f)
        b.setdefault("kaynak", "bolunme.json")
        return b
    df = meta_tablosu()
    b = {"kaynak": "gecici", "sahneler": {k: list(v) for k, v in GECICI_SAHNELER.items()}}
    for kume, sahneler in GECICI_SAHNELER.items():
        b[kume] = sorted(df.loc[df["sahne"].isin(sahneler), "ad"].tolist())
    if uyar:
        print(f"UYARI: veri/bolunme.json yok; geçici bölünme kullanılıyor (sahne 1–7 eğitim, "
              f"8 doğrulama, 9–10 test): {len(b['egitim'])}/{len(b['dogrulama'])}/{len(b['test'])} görüntü.")
    return b


def egitim_yamalari(adlar: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Verilen görüntülerin 64×64 eğitim yamalarını belleğe alır.

    Dönüş: (g, t, kaynak) — g, t: uint8 [N,64,64,3] gürültülü ve temiz yamalar,
    kaynak: int64 [N], her yamanın `adlar` içindeki görüntü indisi.
    Bellek önceden ayrılır (kopya birikmez); 101 eğitim görüntüsü × 300 yama için ≈ 0.75 GB.
    """
    sayilar = []
    for ad in adlar:
        with np.load(npz_yolu(ad)) as d:
            sayilar.append(len(d["yama_konum"]))  # küçük dizi; yamaları okumadan sayı
    toplam = int(sum(sayilar))
    with np.load(npz_yolu(adlar[0])) as d:
        bicim = d["yama_temiz"].shape[1:]
    g = np.empty((toplam, *bicim), np.uint8)
    t = np.empty((toplam, *bicim), np.uint8)
    kaynak = np.repeat(np.arange(len(adlar), dtype=np.int64), sayilar)
    bas = 0
    for ad, n in zip(adlar, sayilar):
        with np.load(npz_yolu(ad)) as d:
            g[bas:bas + n] = d["yama_gurultulu"]
            t[bas:bas + n] = d["yama_temiz"]
        bas += n
    return g, t, kaynak


def bloklar(adlar: list[str], en_fazla: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Değerlendirme bloklarını (256×256) okur.

    en_fazla: görüntü başına en fazla bu kadar blok (ilk `en_fazla` blok; None = hepsi, 16).
    Dönüş: (g, t, goruntu_idx) — g, t: uint8 [M,256,256,3], goruntu_idx: int64 [M] (`adlar` indisi).
    Aynı görüntünün blokları ardışıktır; görüntü içi blok sırası .npz'deki sıradır.
    """
    gl, tl, il = [], [], []
    for i, ad in enumerate(adlar):
        with np.load(npz_yolu(ad)) as d:
            g = d["blok_gurultulu"]
            t = d["blok_temiz"]
        if en_fazla is not None:
            g, t = g[:en_fazla], t[:en_fazla]
        gl.append(g); tl.append(t); il.append(np.full(len(g), i, np.int64))
    return np.concatenate(gl), np.concatenate(tl), np.concatenate(il)


def demo_kirpinti(ad: str) -> tuple[np.ndarray, np.ndarray]:
    """512×512 merkez kırpıntı: (gürültülü, temiz) uint8 [512,512,3]."""
    with np.load(npz_yolu(ad)) as d:
        return d["demo_gurultulu"], d["demo_temiz"]


def kutu_istatistikleri(ad: str) -> dict:
    """Doğrusal alanda temiz yoğunluk kutularına göre gürültü istatistikleri (tam görüntü).

    Dönüş: {"say", "s1", "s2", "sx"} — her biri float64 [3,64]: kutudaki piksel sayısı,
    Σ(lin(y)−lin(x)), Σ(lin(y)−lin(x))², Σ lin(x). Denklem (6) için girdi.
    """
    with np.load(npz_yolu(ad)) as d:
        return {k: d[f"kutu_{k}"].astype(np.float64) for k in ("say", "s1", "s2", "sx")}


def meta_oku(ad: str) -> dict:
    """Tek görüntünün meta sözlüğü (.npz içinden; srgb_std ayrı r/g/b alanlarına açılmış)."""
    return _meta_oku(npz_yolu(ad))


def to_float(u8: np.ndarray) -> np.ndarray:
    """uint8 [0,255] → float32 [0,1]."""
    return np.asarray(u8, dtype=np.float32) / 255.0

"""Canlı demo: telefon fotoğrafında gürültü giderme (Gradio arayüzü).

Kullanım (proje/ klasöründen):
    python demo_app.py                 # http://127.0.0.1:7860 adresinde açılır, tarayıcıyı da açar
    python demo_app.py --cihaz cpu     # GPU (MPS/CUDA) yerine CPU
    python demo_app.py --port 7861 --tarayicisiz
    python demo_app.py --paylas        # geçici, herkese açık bir Gradio bağlantısı da oluşturur

Yöntemler: beş gürültü koşuluyla (G, GC, PG, PGC, Gerçek) eğitilmiş DnCNN-17 modelleri (varsayılan tohum 0;
dosya yoksa tohum 1, 2 denenir) ve doğrulama bloklarında ayarlanmış klasik Wiener, TV ve NLM
(sonuclar/klasik_ayar.json). Büyük fotoğraflar karo karo işlenir (dosemeli_uygula); sonuç, görüntünün
tek parçada işlenmesiyle aynıdır, bellek kullanımı ise görüntü boyundan bağımsızdır.

Model klasörü BIL458_MODEL_KLASORU ortam değişkeniyle değiştirilebilir (varsayılan sonuclar/modeller).
Bu dosya içe aktarıldığında arayüz açılmaz; notebook (Bölüm 10) goruntu_oku ve dosemeli_uygula'yı kullanır.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PILImage
from PIL import ImageOps

KOK = Path(__file__).resolve().parent
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from gurultu.klasik import ayar_yukle, secilen_parametreler, uygula  # noqa: E402
from gurultu.metrik import nicemle, sure_olc  # noqa: E402
from gurultu.model import kayittan_yukle  # noqa: E402

MODEL_KLASORU = Path(os.environ.get("BIL458_MODEL_KLASORU", KOK / "sonuclar" / "modeller"))
KLASIK_AYAR_DOSYASI = KOK / "sonuclar" / "klasik_ayar.json"
ORNEK_KLASORU = KOK / "ornekler"
# Karo kenarı ve karo çevresinde işlenip atılan bağlam (piksel). DnCNN-D'nin alıcı alanı (2D+1)×(2D+1)
# olduğundan bir çıktı pikseli en fazla D piksel uzaktaki girdiye bağlıdır (D = 17 → 17 piksel < 32).
KARO = 512
KENAR = 32
# Arayüzde görünen ad → koşul (DnCNN) ya da klasik yöntem adı
YONTEMLER = {"DnCNN-Gerçek": "Gercek", "DnCNN-PGC": "PGC", "DnCNN-PG": "PG", "DnCNN-GC": "GC",
             "DnCNN-G": "G", "TV (klasik)": "TV", "NLM (klasik)": "NLM", "Wiener (klasik)": "Wiener"}
KLASIKLER = ("Wiener", "TV", "NLM")
# klasik_ayar.json yoksa kullanılan değerler (7 Ara 2026 doğrulama ayarı, TASARIM.md Bölüm 8)
YEDEK_KLASIK = {"Wiener": {"k": 4.0, "w": 11}, "TV": {"k": 8.0}, "NLM": {"k": 3.5}}
BOLGELER = ("Merkez 1024×1024", "Merkez 512×512", "Tam görüntü")


def goruntu_oku(kaynak) -> np.ndarray:
    """Fotoğrafı uint8 RGB [H,W,3] diziye çevirir: dosya yolu (jpg, png, heic/heif, ...) ya da PIL görüntüsü.

    EXIF yönlendirmesi uygulanır (telefonlar fotoğrafı döndürülmüş saklayabilir). HEIC/HEIF için pillow-heif
    gerekir. 16 bit görüntüler 8 bite indirilir, saydamlık kanalı atılır, gri görüntü üç kanala çoğaltılır.
    """
    if not isinstance(kaynak, PILImage.Image):
        yol = Path(kaynak)
        if yol.suffix.lower() in (".heic", ".heif"):
            try:
                from pillow_heif import register_heif_opener
            except ImportError as hata:
                raise ImportError("HEIC/HEIF için pillow-heif gerekli: pip install pillow-heif") from hata
            register_heif_opener()
        kaynak = PILImage.open(yol)
    goruntu = ImageOps.exif_transpose(kaynak)
    if goruntu.mode.startswith("I;16") or goruntu.mode in ("I", "F"):   # 16/32 bit tek kanallı
        dizi = np.asarray(goruntu, dtype=np.float64)
        olcek = 257.0 if goruntu.mode.startswith("I;16") else max(dizi.max() / 255.0, 1.0)
        dizi = np.clip(np.round(dizi / olcek), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(np.repeat(dizi[..., None], 3, axis=-1))
    return np.ascontiguousarray(np.asarray(goruntu.convert("RGB"), dtype=np.uint8))


@torch.no_grad()
def dosemeli_uygula(model: torch.nn.Module, y: np.ndarray, cihaz: str = "cpu", karo: int = KARO,
                    kenar: int = KENAR) -> np.ndarray:
    """(9) x̂ = y − f_θ(y) çıkarımını büyük görüntüde karo karo yapar. y: float [H,W,3] ∈ [0,1].

    Her karo çevresindeki `kenar` piksellik bağlamla birlikte ağa verilir, çıktının yalnız karo içi yazılır.
    Bağlam alıcı alan yarıçapından (DnCNN-D için D piksel) büyük olduğundan sonuç görüntünün tek parçada
    işlenmesiyle aynıdır: iç karolarda karo kenarındaki sıfır dolgunun etkisi atılan bağlamda kalır,
    görüntü kenarında ise ağ tek parça işlemedeki gibi sıfır dolgu görür. Bellek ≈ (karo + 2·kenar)² piksel.
    Dönüş: x̂ float32 [H,W,3], [0,1]'e kırpılmış.
    """
    model.eval()
    H, W, _ = y.shape
    x_hat = np.empty((H, W, 3), np.float32)
    for i in range(0, H, karo):
        for j in range(0, W, karo):
            i0, j0 = max(i - kenar, 0), max(j - kenar, 0)
            i1, j1 = min(i + karo + kenar, H), min(j + karo + kenar, W)
            parca = np.ascontiguousarray(y[i0:i1, j0:j1], dtype=np.float32)
            t = torch.from_numpy(parca).permute(2, 0, 1)[None].to(cihaz)
            cikti = model(t).clamp_(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()
            h, w = min(karo, H - i), min(karo, W - j)
            x_hat[i:i + h, j:j + w] = cikti[i - i0:i - i0 + h, j - j0:j - j0 + w]
    return x_hat


def cihaz_bul(tercih: str | None = None) -> str:
    """Tercih yoksa MPS → CUDA → CPU sırasıyla ilk kullanılabilir cihaz."""
    if tercih:
        return tercih
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def model_dosyasi(kosul: str, derinlik: int = 17) -> Path | None:
    """{kosul}_d{derinlik}_s0.pt; yoksa s1, s2. Hiçbiri yoksa None."""
    for tohum in (0, 1, 2):
        yol = MODEL_KLASORU / f"{kosul}_d{derinlik}_s{tohum}.pt"
        if yol.exists():
            return yol
    return None


@lru_cache(maxsize=8)
def model_getir(kosul: str, cihaz: str):
    """Modeli bir kez yükler ve önbellekte tutar. Dönüş: (model, dosya yolu)."""
    yol = model_dosyasi(kosul)
    if yol is None:
        raise FileNotFoundError(f"{kosul} modeli yok: {MODEL_KLASORU}/{kosul}_d17_s0.pt "
                                "(eğitim: bash betikler/03_kuyruk.sh)")
    return kayittan_yukle(yol, cihaz), yol


def klasik_parametreleri() -> dict:
    """Doğrulamada seçilen klasik yöntem parametreleri (klasik_ayar.json; yoksa 7 Ara ayarı)."""
    if KLASIK_AYAR_DOSYASI.exists():
        return secilen_parametreler(ayar_yukle(KLASIK_AYAR_DOSYASI))
    return dict(YEDEK_KLASIK)


def bolge_sec(goruntu: np.ndarray, bolge: str) -> np.ndarray:
    """'Merkez N×N' seçiliyse görüntünün ortasından N×N (görüntü küçükse tamamı) kırpar."""
    if not bolge.startswith("Merkez"):
        return goruntu
    n = int(bolge.split()[1].split("×")[0])
    H, W = goruntu.shape[:2]
    i, j = max((H - n) // 2, 0), max((W - n) // 2, 0)
    return goruntu[i:i + n, j:j + n]


def gurultu_gider(goruntu: np.ndarray, yontem: str, cihaz: str) -> tuple[np.ndarray, float, str]:
    """Seçilen yöntemle gürültüyü giderir. goruntu: uint8 [H,W,3].

    Dönüş: (uint8 sonuç, süre sn, kısa açıklama). Süre yalnız gürültü gidermeyi kapsar (GPU'da
    eşitlenerek ölçülür); model yükleme ve dosya okuma dahil değildir.
    """
    kod = YONTEMLER[yontem]
    y = goruntu.astype(np.float32) / 255.0
    if kod in KLASIKLER:
        p = klasik_parametreleri()[kod]
        x_hat, ms = sure_olc(uygula, kod, y, p)              # σ̂ kestirimi dahil, CPU
        aciklama = f"{kod}, " + ", ".join(f"{a} = {v}" for a, v in p.items()) + ", CPU"
    else:
        net, yol = model_getir(kod, cihaz)
        x_hat, ms = sure_olc(dosemeli_uygula, net, y, cihaz, cihaz=cihaz)
        karo_sayisi = math.ceil(y.shape[0] / KARO) * math.ceil(y.shape[1] / KARO)
        aciklama = f"{yol.name}, {cihaz}, {karo_sayisi} karo"
    sonuc = np.round(nicemle(x_hat) * 255.0).astype(np.uint8)
    return sonuc, ms / 1000.0, aciklama


def _sn(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def arayuz(cihaz: str):
    """Gradio arayüzünü kurar (gradio yalnız burada içe aktarılır)."""
    import gradio as gr

    ornekler = sorted(ORNEK_KLASORU.glob("*_gurultulu.png"))
    mevcut = [ad for ad, kod in YONTEMLER.items() if kod in KLASIKLER or model_dosyasi(kod) is not None]
    eksik = [ad for ad in YONTEMLER if ad not in mevcut]

    def oku(dosya):
        if dosya is None:
            raise gr.Error("Önce bir fotoğraf yükleyin.")
        try:
            return goruntu_oku(dosya)
        except Exception as hata:  # bozuk ya da desteklenmeyen dosya
            raise gr.Error(f"Görüntü okunamadı: {hata}") from hata

    def onizle(dosya):
        if dosya is None:
            return None, ""
        g = oku(dosya)
        return g, f"Girdi: {g.shape[1]}×{g.shape[0]} piksel ({g.shape[0] * g.shape[1] / 1e6:.1f} MP)".replace(".", ",")

    def tek_yontem(dosya, yontem, bolge):
        girdi = bolge_sec(oku(dosya), bolge)
        try:
            sonuc, sure, aciklama = gurultu_gider(girdi, yontem, cihaz)
        except FileNotFoundError as hata:
            raise gr.Error(str(hata)) from hata
        H, W = girdi.shape[:2]
        bilgi = (f"**{yontem}** · süre **{_sn(sure)} sn** · {W}×{H} piksel ({bolge.lower()}) · {aciklama}\n\n"
                 "Kaydırıcıyı sürükleyerek önceki (sol) ve sonraki (sağ) görüntüyü karşılaştırın.")
        return (girdi, sonuc), bilgi

    def hepsi(dosya, bolge):
        girdi = bolge_sec(oku(dosya), bolge)
        H, W = girdi.shape[:2]
        n = min(384, H, W)
        i, j = (H - n) // 2, (W - n) // 2
        galeri = [(girdi[i:i + n, j:j + n], "Gürültülü girdi")]
        satirlar = ["| Yöntem | Süre (sn) | Ayrıntı |", "|---|---|---|"]
        for yontem in mevcut:
            sonuc, sure, aciklama = gurultu_gider(girdi, yontem, cihaz)
            galeri.append((sonuc[i:i + n, j:j + n], f"{yontem} · {_sn(sure)} sn"))
            satirlar.append(f"| {yontem} | {_sn(sure)} | {aciklama} |")
        bilgi = (f"Bölge: {bolge.lower()} ({W}×{H} piksel). Galeride merkezdeki {n}×{n} piksel 1:1 gösterilir.\n\n"
                 + "\n".join(satirlar))
        return galeri, bilgi

    aciklama = ("Bir telefon fotoğrafı (jpg, png, heic) yükleyin, yöntemi seçin. DnCNN-17 modelleri aynı mimari ve "
                "aynı temiz yamalarla, yalnızca eğitimdeki gürültü modeli farklı olacak biçimde eğitildi: "
                "**G** (Gauss), **GC** (Gauss + ilişkili), **PG** (Poisson-Gauss), **PGC** (Poisson-Gauss + ilişkili), "
                "**Gerçek** (SIDD gerçek çiftleri). Klasik yöntemler doğrulama kümesinde ayarlandı. "
                f"Cihaz: **{cihaz}**.")
    if eksik:
        aciklama += f"\n\nModel dosyası bulunamayan yöntemler listede yok: {', '.join(eksik)}."
    with gr.Blocks(title="BİL458 · Gürültü giderme demosu") as uygulama:
        gr.Markdown("# Sentetikten gerçeğe gürültü giderme\n" + aciklama)
        with gr.Row():
            with gr.Column(scale=1):
                dosya = gr.File(label="Fotoğraf (jpg, png, heic)", file_types=["image", ".heic", ".heif"],
                                type="filepath")
                onizleme = gr.Image(label="Girdi önizleme", interactive=False, height=240, format="png")
                boyut = gr.Markdown()
                yontem = gr.Dropdown(mevcut, value=mevcut[0], label="Yöntem")
                bolge = gr.Radio(list(BOLGELER), value=BOLGELER[0], label="İşlenecek bölge",
                                 info="Tam çözünürlükte klasik yöntemler (özellikle NLM ve TV) yavaştır.")
                calistir = gr.Button("Gürültüyü gider", variant="primary")
                karsilastir = gr.Button("Tüm yöntemlerle karşılaştır")
                if ornekler:
                    gr.Examples([[str(p)] for p in ornekler], inputs=[dosya],
                                label="Örnek: SIDD test sahnesinden 512×512 kırpıntı (düşük ışık, ISO 1600)")
            with gr.Column(scale=2):
                kaydirici = gr.ImageSlider(label="Önce / sonra", type="numpy", format="png", max_height=640)
                bilgi = gr.Markdown()
                galeri = gr.Gallery(label="Yan yana karşılaştırma (merkez, 1:1)", columns=3, format="png",
                                    object_fit="contain", height="auto")
        dosya.change(onizle, dosya, [onizleme, boyut])
        calistir.click(tek_yontem, [dosya, yontem, bolge], [kaydirici, bilgi])
        karsilastir.click(hepsi, [dosya, bolge], [galeri, bilgi])
    return uygulama


def main() -> int:
    ap = argparse.ArgumentParser(description="BİL458 gürültü giderme canlı demosu (Gradio)")
    ap.add_argument("--cihaz", default=None, help="mps / cuda / cpu (varsayılan: kullanılabilir ilk GPU)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--paylas", action="store_true", help="geçici herkese açık Gradio bağlantısı oluştur")
    ap.add_argument("--tarayicisiz", action="store_true", help="tarayıcıyı otomatik açma")
    a = ap.parse_args()
    cihaz = cihaz_bul(a.cihaz)
    bulunan = {kod: model_dosyasi(kod) for kod in YONTEMLER.values() if kod not in KLASIKLER}
    print(f"Cihaz: {cihaz}  |  model klasörü: {MODEL_KLASORU}")
    print("Modeller: " + ", ".join(f"{k}: {p.name if p else 'YOK'}" for k, p in bulunan.items()))
    print("Klasik parametreler: " + json.dumps(klasik_parametreleri(), ensure_ascii=False), flush=True)
    t0 = time.perf_counter()
    arayuz(cihaz).launch(server_name="127.0.0.1", server_port=a.port, share=a.paylas,
                         inbrowser=not a.tarayicisiz, allowed_paths=[str(ORNEK_KLASORU)])
    print(f"Kapatıldı ({(time.perf_counter() - t0) / 60:.1f} dk).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

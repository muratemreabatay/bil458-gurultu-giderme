"""DnCNN eğitim döngüsü (TASARIM.md Bölüm 4).

egit(kosul, derinlik, tohum, adim, ...) tek bir modeli eğitir:
  * eğitim yamaları uint8 torch tensörü olarak CPU belleğinde tutulur (≈0.4–0.8 GB);
    her adımda numpy RNG(tohum) ile B yama seçilir, toplu dizinlenir, cihaza taşınır;
  * sentetik koşullarda (G, GC, PG, PGC) gürültü cihazda, her yamanın KAYNAK görüntüsünün
    parametreleriyle üretilir (σ_i ya da a_i, b_i; gurultu_modeli.sentetik_gurultulu);
    "Gercek" koşulunda kayıtlı SIDD gürültülü yaması kullanılır;
  * gürültülü/temiz çifte aynı rastgele dihedral (8 eleman) artırma cihazda uygulanır
    (sentetikte önce gürültü üretilir, sonra çift birlikte döndürülür → Gercek ile aynı işlem sırası);
  * kayıp (9): MSE(f_θ(y), y − x); Adam (lr 3e-4), CosineAnnealingLR(T_max=adim, eta_min=1e-5);
  * her 50 adımda eğitim kaybı, her `val_her` adımda doğrulama kümesinin sabit 48 bloğunda (256×256)
    PSNR kaydedilir (yalnız öğrenme eğrisi; model seçimi yok, SON ağırlık kaydedilir).
Aynı tohumda tüm koşullar aynı başlangıç ağırlıklarını ve aynı yama/artırma dizisini görür
(gürültü üreticisinin ayrı bir torch.Generator'ı vardır), böylece koşullar yalnız gürültüde ayrışır.
İçe aktarıldığında hiçbir iş yapmaz.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gurultu.gurultu_modeli import (PARAMETRE_DOSYASI, goruntu_parametre_dizileri, kosul_cekirdegi,
                                    parametreleri_yukle, sentetik_gurultulu)
from gurultu.model import DnCNN, parametre_sayisi
from gurultu.veri import SONUC, bloklar, bolunme_yukle, egitim_yamalari

KOSULLAR = ("G", "GC", "PG", "PGC", "Gercek")
# Hız ölçümüyle belirlendi (MacBook Air M4, MPS, torch 2.15, yığın 32, yama 64, ısınma sonrası 200 adım):
#   DnCNN-17: fp32 245 ms (soğuk) / ~316 ms (ısınmış), fp16 autocast ~314–330 ms, channels_last ~490–510 ms
#   DnCNN-8 : fp32 118–127 ms, fp16 autocast 127–133 ms, channels_last ~210–220 ms
# fp16 hızlandırmadığı, channels_last ise ~2 kat yavaşlattığı için varsayılan fp32 + NCHW.
VARSAYILAN_KESINLIK = "fp32"      # "fp32" | "fp16" (fp16 = torch.autocast + GradScaler)
VARSAYILAN_KANALLAR_SON = False   # True → model ve girdiler channels_last bellek düzeninde
# Öğrenme oranı: tasarımdaki 1e-3 yerine 3e-4. Duman testinde (G, DnCNN-17, 300 adım, son katman sıfır
# başlatmalı) lr 1e-3'te ağ kimlik eşlemesinde takıldı (kayıp/kimlik 0.996, doğrulama +0.12 dB);
# 3e-4'te öğrendi (kayıp/kimlik 0.74, doğrulama +1.04 dB; Gercek 1000 adımda 27.54 → 34.08 dB).
VARSAYILAN_LR = 3e-4
VARSAYILAN_ADIM = 8000            # DnCNN-17 ≈ 45 dk (ısınmış MPS ≈ 0.33 sn/adım + doğrulama); 03_kuyruk.sh ile aynı
KAYIP_HER = 50
DOGRULAMA_BLOK = 48


def tohumla(tohum: int) -> None:
    """random, numpy ve torch (CPU + cihaz) tohumlarını ayarlar."""
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)


def kosul_adi(kosul: str, derinlik: int, tohum: int) -> str:
    """Dosya adlarında kullanılan kimlik: {kosul}_d{derinlik}_s{tohum}."""
    return f"{kosul}_d{derinlik}_s{tohum}"


def model_yolu(kosul: str, derinlik: int, tohum: int, klasor: Path | str | None = None) -> Path:
    """sonuclar/modeller/{kosul}_d{derinlik}_s{tohum}.pt"""
    return Path(klasor or SONUC / "modeller") / f"{kosul_adi(kosul, derinlik, tohum)}.pt"


def log_yolu(kosul: str, derinlik: int, tohum: int, klasor: Path | str | None = None) -> Path:
    """sonuclar/loglar/egitim_{kosul}_d{derinlik}_s{tohum}.json"""
    return Path(klasor or SONUC / "loglar") / f"egitim_{kosul_adi(kosul, derinlik, tohum)}.json"


def _esitle(cihaz: torch.device) -> None:
    """Zaman ölçümü için cihaz kuyruğunun bitmesini bekler."""
    if cihaz.type == "mps":
        torch.mps.synchronize()
    elif cihaz.type == "cuda":
        torch.cuda.synchronize()


def dihedral(x: torch.Tensor, kod: torch.Tensor) -> torch.Tensor:
    """Örnek başına dihedral (D4, 8 eleman) dönüşüm. x [B,C,H,H] kare, kod [B] ∈ {0..7} (cihazda).

    bit0: yatay çevirme, bit1: dikey çevirme, bit2: devrik (transpoz). Üçü birlikte 8 dönüşümü üretir.
    """
    b = kod.view(-1, 1, 1, 1)
    x = torch.where((b & 1).bool(), x.flip(-1), x)
    x = torch.where((b & 2).bool(), x.flip(-2), x)
    return torch.where((b & 4).bool(), x.transpose(-1, -2), x)


def dogrulama_secimi(adlar: list[str], adet: int = DOGRULAMA_BLOK) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Doğrulama görüntülerinden sabit `adet` blok seçer (deterministik, dengeli).

    Sıra: her görüntünün 0. bloğu, sonra her görüntünün 1. bloğu, ... `adet` dolana dek.
    Dönüş: (g, t, goruntu_idx) uint8 [adet,256,256,3] ×2 ve int [adet].
    """
    g, t, gi = bloklar(adlar)
    n_img = len(adlar)
    bas = np.searchsorted(gi, np.arange(n_img))
    say = np.bincount(gi, minlength=n_img)
    secim = [bas[i] + j for j in range(int(say.max())) for i in range(n_img) if j < say[i]][:adet]
    secim = np.asarray(secim)
    return g[secim], t[secim], gi[secim]


@torch.no_grad()
def dogrulama_psnr(model: torch.nn.Module, y: torch.Tensor, x: torch.Tensor, yigin: int = 8) -> np.ndarray:
    """Bloklar üzerinde blok başına PSNR (10): x̂ = clip(model(y), 0, 1), PSNR = 10 log10(1/MSE). fp32."""
    egitimde = model.training
    model.eval()
    sonuc = []
    for i in range(0, len(y), yigin):
        xh = model(y[i:i + yigin]).clamp_(0, 1)
        mse = ((xh - x[i:i + yigin]) ** 2).mean(dim=(1, 2, 3))
        sonuc.append(10 * torch.log10(1.0 / mse))
    model.train(egitimde)
    return torch.cat(sonuc).cpu().numpy()


def _u8_nchw(u8: np.ndarray, cihaz: torch.device, bicim) -> torch.Tensor:
    """uint8 [N,H,W,3] → cihazda float32 [N,3,H,W] ∈ [0,1], istenen bellek düzeninde."""
    t = torch.from_numpy(np.ascontiguousarray(u8)).to(cihaz).permute(0, 3, 1, 2).float().div_(255)
    return t.contiguous(memory_format=bicim)


def _json_yaz(veri: dict, yol: Path) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    gecici = yol.with_suffix(".json.tmp")
    with open(gecici, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=1)
    os.replace(gecici, yol)


def egit(kosul: str, derinlik: int = 17, tohum: int = 0, adim: int = VARSAYILAN_ADIM, yigin: int = 32,
         lr: float = VARSAYILAN_LR, cihaz: str = "mps", val_her: int | None = None, eta_min: float = 1e-5,
         kesinlik: str = VARSAYILAN_KESINLIK, kanallar_son: bool = VARSAYILAN_KANALLAR_SON,
         model_klasoru: Path | str | None = None, log_klasoru: Path | str | None = None,
         kaydet: bool = True, bolunme: dict | None = None, parametreler: dict | None = None,
         yamalar: tuple | None = None, ayrintili: bool = True) -> dict:
    """Bir DnCNN modelini verilen gürültü koşuluyla eğitir, kaydeder ve log sözlüğü döndürür.

    kosul ∈ {"G","GC","PG","PGC","Gercek"}; derinlik D (17 ya da 8); tohum; adim (optimizasyon adımı).
    val_her: doğrulama aralığı (None → adim/20, 50'nin katı). kesinlik: "fp32" | "fp16" (MPS autocast).
    model_klasoru / log_klasoru: varsayılan sonuclar/modeller ve sonuclar/loglar (test için değiştirilebilir).
    bolunme / parametreler / yamalar: önceden yüklenmişse yeniden okumamak için verilebilir
    (yamalar = veri.egitim_yamalari(bolunme["egitim"]) çıktısı).
    Dönüş: JSON'a yazılan log sözlüğü + "model" (eğitilmiş DnCNN, eval kipinde, cihazda).
    Dosyalar: önce log JSON, en son .pt yazılır (ikisi de atomik); .pt varlığı eğitimin bittiğini gösterir.
    """
    if kosul not in KOSULLAR:
        raise ValueError(f"Bilinmeyen koşul: {kosul} (seçenekler: {KOSULLAR})")
    cihaz_t = torch.device(cihaz)
    if kesinlik not in ("fp32", "fp16"):
        raise ValueError("kesinlik 'fp32' ya da 'fp16' olmalı.")
    fp16 = kesinlik == "fp16"
    if fp16 and cihaz_t.type not in ("mps", "cuda"):
        print("UYARI: fp16 yalnız MPS/CUDA'da; fp32 ile devam ediliyor.")
        fp16, kesinlik = False, "fp32"
    bicim = torch.channels_last if kanallar_son else torch.contiguous_format
    val_her = val_her or max(KAYIP_HER, (adim // 20) // KAYIP_HER * KAYIP_HER)
    gercek = kosul == "Gercek"
    t_basla = time.perf_counter()
    baslangic = _dt.datetime.now().isoformat(timespec="seconds")

    # --- veri ve parametreler ---
    bolunme = bolunme or bolunme_yukle()
    egitim_adlari, dogrulama_adlari = list(bolunme["egitim"]), list(bolunme["dogrulama"])
    if not gercek:
        parametreler = parametreler or parametreleri_yukle()
        if sorted(parametreler["egitim_adlari"]) != sorted(egitim_adlari):
            raise RuntimeError("Gürültü parametreleri farklı bir eğitim kümesinden kestirilmiş "
                               f"({PARAMETRE_DOSYASI.name}); 02_bolunme_ve_parametreler.py yeniden çalıştırılmalı.")
    g_u8, t_u8, kaynak = yamalar if yamalar is not None else egitim_yamalari(egitim_adlari)
    N = len(t_u8)
    t_bank = torch.from_numpy(t_u8)
    g_bank = torch.from_numpy(g_u8) if gercek else None
    if not gercek and yamalar is None:
        del g_u8  # sentetik koşulda kayıtlı gürültülü yamalar gereksiz

    tohumla(tohum)
    rng = np.random.default_rng(tohum)
    gen = torch.Generator(device=cihaz_t)
    gen.manual_seed(10_000 + tohum)
    if not gercek:
        diz = goruntu_parametre_dizileri(parametreler, egitim_adlari)
        sigma_d = torch.from_numpy(diz["sigma"]).to(cihaz_t)
        a_d = torch.from_numpy(diz["a"]).to(cihaz_t)
        b_d = torch.from_numpy(diz["b"]).to(cihaz_t)
        h_np, L_np = kosul_cekirdegi(parametreler, kosul)
        h_d = None if h_np is None else torch.tensor(h_np, dtype=torch.float32, device=cihaz_t)
        L_d = None if L_np is None else torch.tensor(L_np, dtype=torch.float32, device=cihaz_t)
        kaynak_t = torch.from_numpy(kaynak)

    vg, vt, _ = dogrulama_secimi(dogrulama_adlari, DOGRULAMA_BLOK)
    y_val, x_val = _u8_nchw(vg, cihaz_t, bicim), _u8_nchw(vt, cihaz_t, bicim)
    girdi_psnr = float(np.mean(10 * np.log10(1.0 / ((vg / 255.0 - vt / 255.0) ** 2).mean(axis=(1, 2, 3)))))
    del vg, vt

    # --- model ve optimizasyon (başlatma CPU'da → tohum başına aynı ağırlıklar) ---
    model = DnCNN(derinlik=derinlik).to(cihaz_t).to(memory_format=bicim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    zamanlayici = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adim, eta_min=eta_min)
    olcekleyici = torch.amp.GradScaler(cihaz_t.type, enabled=fp16)
    hazirlik_sn = time.perf_counter() - t_basla
    if ayrintili:
        print(f"[{kosul_adi(kosul, derinlik, tohum)}] {N} yama ({len(egitim_adlari)} görüntü), "
              f"doğrulama {len(y_val)} blok ({len(dogrulama_adlari)} görüntü, girdi PSNR {girdi_psnr:.2f} dB), "
              f"{parametre_sayisi(model):,} parametre, {cihaz_t.type}/{kesinlik}"
              f"{'/channels_last' if kanallar_son else ''}, {adim} adım, hazırlık {hazirlik_sn:.1f} sn", flush=True)

    kayip_egrisi = {"adim": [], "kayip": []}
    dogrulama_egrisi = {"adim": [], "psnr": []}
    hiz_egrisi = {"adim": [], "ms_adim": []}
    kayip_birikim = torch.zeros((), device=cihaz_t)
    val_suresi = 0.0
    _esitle(cihaz_t)
    t_dongu = t_aralik = time.perf_counter()
    val_aralik = 0.0
    model.train()
    for adim_no in range(1, adim + 1):
        secim = torch.from_numpy(rng.integers(0, N, size=yigin))
        kod = torch.from_numpy(rng.integers(0, 8, size=yigin)).to(cihaz_t)
        x = t_bank.index_select(0, secim).to(cihaz_t).permute(0, 3, 1, 2).float().div_(255)
        if gercek:
            y = g_bank.index_select(0, secim).to(cihaz_t).permute(0, 3, 1, 2).float().div_(255)
        else:
            ki = kaynak_t.index_select(0, secim).to(cihaz_t)
            y = sentetik_gurultulu(x, kosul, sigma_d[ki], a_d[ki], b_d[ki], h_d, L_d, gen)
        xy = dihedral(torch.cat([x, y], 1), kod)
        x = xy[:, :3]
        y = xy[:, 3:].contiguous(memory_format=bicim)

        with torch.autocast(device_type=cihaz_t.type, dtype=torch.float16, enabled=fp16):
            r = model.artik(y)
        kayip = F.mse_loss(r.float(), y - x)                       # (9)  ℒ = ‖f_θ(y) − (y − x)‖² / n
        opt.zero_grad(set_to_none=True)
        olcekleyici.scale(kayip).backward()
        olcekleyici.step(opt)
        olcekleyici.update()
        zamanlayici.step()
        kayip_birikim += kayip.detach()

        if adim_no % KAYIP_HER == 0 or adim_no == adim:
            adet = KAYIP_HER if adim_no % KAYIP_HER == 0 else adim_no % KAYIP_HER
            ort = (kayip_birikim / adet).item()                    # eşitleme noktası
            kayip_birikim.zero_()
            if not math.isfinite(ort):
                raise RuntimeError(f"Kayıp sonlu değil (adım {adim_no}): {ort}")
            simdi = time.perf_counter()
            kayip_egrisi["adim"].append(adim_no); kayip_egrisi["kayip"].append(ort)
            hiz_egrisi["adim"].append(adim_no)
            hiz_egrisi["ms_adim"].append(1000 * (simdi - t_aralik - val_aralik) / adet)
            t_aralik, val_aralik = simdi, 0.0

        if adim_no % val_her == 0 or adim_no == adim:
            t_v = time.perf_counter()
            psnr = float(dogrulama_psnr(model, y_val, x_val).mean())
            sure_v = time.perf_counter() - t_v
            val_suresi += sure_v; val_aralik += sure_v
            dogrulama_egrisi["adim"].append(adim_no); dogrulama_egrisi["psnr"].append(psnr)
            if ayrintili:
                gecen = time.perf_counter() - t_dongu
                kalan = gecen / adim_no * (adim - adim_no)
                print(f"  adım {adim_no:6d}/{adim}  kayıp {kayip_egrisi['kayip'][-1]:.3e}  "
                      f"doğrulama PSNR {psnr:6.2f} dB  lr {zamanlayici.get_last_lr()[0]:.1e}  "
                      f"{hiz_egrisi['ms_adim'][-1]:.0f} ms/adım  geçen {gecen / 60:.1f} dk  kalan ~{kalan / 60:.1f} dk",
                      flush=True)
    _esitle(cihaz_t)
    dongu_sn = time.perf_counter() - t_dongu

    model.eval()
    yap = {"kosul": kosul, "derinlik": derinlik, "kanal": model.kanal, "tohum": tohum, "adim": adim,
           "yigin": yigin, "lr": lr, "eta_min": eta_min, "kesinlik": kesinlik, "kanallar_son": kanallar_son,
           "val_her": val_her, "bolunme_kaynagi": bolunme.get("kaynak", "bilinmiyor"),
           "parametre_olusturma": None if gercek else parametreler.get("olusturma"),
           "egitim_goruntu_sayisi": len(egitim_adlari), "egitim_yama_sayisi": N}
    log = {**yap,
           "dogrulama_adlari": dogrulama_adlari, "dogrulama_blok_sayisi": len(y_val),
           "dogrulama_girdi_psnr": girdi_psnr, "son_dogrulama_psnr": dogrulama_egrisi["psnr"][-1],
           "kayip_egrisi": kayip_egrisi, "dogrulama_egrisi": dogrulama_egrisi, "hiz_egrisi": hiz_egrisi,
           "parametre_sayisi": parametre_sayisi(model),
           "hazirlik_sn": hazirlik_sn, "dongu_sn": dongu_sn, "dogrulama_sn": val_suresi,
           "egitim_sn": dongu_sn - val_suresi, "adim_basina_ms": 1000 * (dongu_sn - val_suresi) / adim,
           "toplam_sn": time.perf_counter() - t_basla,
           "cihaz": cihaz_t.type, "torch_surumu": torch.__version__,
           "baslangic": baslangic, "bitis": _dt.datetime.now().isoformat(timespec="seconds")}
    if kaydet:
        _json_yaz(log, log_yolu(kosul, derinlik, tohum, log_klasoru))
        yol = model_yolu(kosul, derinlik, tohum, model_klasoru)
        yol.parent.mkdir(parents=True, exist_ok=True)
        durum = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        gecici = yol.with_suffix(".pt.tmp")
        torch.save({"state_dict": durum, "yapilandirma": yap}, gecici)
        os.replace(gecici, yol)
    if ayrintili:
        print(f"[{kosul_adi(kosul, derinlik, tohum)}] bitti: son doğrulama PSNR {log['son_dogrulama_psnr']:.2f} dB "
              f"(girdi {girdi_psnr:.2f} dB), {log['adim_basina_ms']:.1f} ms/adım, toplam {log['toplam_sn'] / 60:.1f} dk",
              flush=True)
    return {**log, "model": model}

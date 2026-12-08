"""DnCNN gürültü giderici (Zhang ve ark., 2017) — TASARIM.md Denklem (9).

Mimari: Conv(3→64)+ReLU, (D−2)×[Conv(64→64)+BN+ReLU], Conv(64→3); tüm çekirdekler 3×3, dolgu 1.
Ağ f_θ gürültüyü (artığı) tahmin eder; temiz tahmini x̂ = y − f_θ(y).
Başlatma: He (Kaiming), yalnız son evrişim sıfır → eğitim x̂ = y kimlik eşlemesinden başlar.
  * model(y)        → x̂ = y − f_θ(y)   (gürültüsü giderilmiş görüntü; değerlendirmede doğrudan kullanılır)
  * model.artik(y)  → f_θ(y)           (kayıp bunun üzerinden: ℒ = MSE(f_θ(y), y − x))
İçe aktarıldığında hiçbir iş yapmaz.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class DnCNN(nn.Module):
    """DnCNN-D: derinlik D evrişim katmanı, `kanal` öznitelik kanalı, `renk` giriş/çıkış kanalı."""

    def __init__(self, derinlik: int = 17, kanal: int = 64, renk: int = 3):
        super().__init__()
        if derinlik < 3:
            raise ValueError("DnCNN derinliği en az 3 olmalı.")
        self.derinlik, self.kanal, self.renk = derinlik, kanal, renk
        katmanlar: list[nn.Module] = [nn.Conv2d(renk, kanal, 3, padding=1, bias=True), nn.ReLU(inplace=True)]
        for _ in range(derinlik - 2):
            # BN ardından geldiği için sapma (bias) gereksiz
            katmanlar += [nn.Conv2d(kanal, kanal, 3, padding=1, bias=False),
                          nn.BatchNorm2d(kanal), nn.ReLU(inplace=True)]
        katmanlar.append(nn.Conv2d(kanal, renk, 3, padding=1, bias=True))
        self.govde = nn.Sequential(*katmanlar)
        self._baslat()

    def _baslat(self) -> None:
        """He (Kaiming) başlatma; BN ağırlığı 1, sapmalar 0; SON evrişim sıfır.

        Son katman sıfırlanınca başlangıçta f_θ(y) = 0, yani x̂ = y (kimlik) olur. He başlatmalı son katman
        başlangıçta std ≈ 1 mertebesinde artık üretir (gürültü std ≈ 0.04); ağ ilk yüzlerce adımı bunu
        söndürmeye harcar. Duman testinde (300 adım, G, lr 3e-4) He ile doğrulama PSNR'ı girdinin altında
        kaldı (27.40 dB < 27.54), sıfır başlatmayla 28.58 dB oldu. Gradyan ilk adımdan akar
        (∂ℒ/∂W_son = etkinlikler × ∂ℒ/∂çıktı ≠ 0).
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        son = self.govde[-1]
        nn.init.zeros_(son.weight)
        nn.init.zeros_(son.bias)

    def artik(self, y: torch.Tensor) -> torch.Tensor:
        """(9) Tahmin edilen gürültü f_θ(y)."""
        return self.govde(y)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """(9) Artık öğrenme: x̂ = y − f_θ(y)."""
        return y - self.govde(y)


def parametre_sayisi(m: nn.Module) -> int:
    """Eğitilebilir parametre sayısı."""
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def mac_sayisi(derinlik: int = 17, kanal: int = 64, H: int = 256, W: int = 256, renk: int = 3) -> int:
    """Bir ileri geçişteki çarp-topla (MAC) sayısı, analitik: H·W·9·(renk·kanal + (D−2)·kanal² + kanal·renk).

    BN, ReLU ve sapma toplamaları ihmal edilir. Karmaşıklık O(H·W·k²·C²·D).
    """
    return int(H * W * 9 * (renk * kanal + (derinlik - 2) * kanal * kanal + kanal * renk))


def kayittan_yukle(yol: Path | str, cihaz: str = "cpu") -> DnCNN:
    """egitim.egit'in yazdığı .pt dosyasından DnCNN'i kurar, ağırlıkları yükler, eval kipine alır.

    .pt içeriği: {"state_dict": ..., "yapilandirma": {"derinlik", "kanal", ...}}.
    """
    kayit = torch.load(yol, map_location="cpu", weights_only=True)
    yap = kayit["yapilandirma"]
    m = DnCNN(derinlik=yap["derinlik"], kanal=yap.get("kanal", 64))
    m.load_state_dict(kayit["state_dict"])
    return m.to(cihaz).eval()

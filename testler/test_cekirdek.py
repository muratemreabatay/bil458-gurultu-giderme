"""Çekirdek modüllerin birim testleri (pytest). Veri dosyası gerektirmez, CPU'da birkaç saniyede biter.

Çalıştırma (proje/ klasöründen):  ../.venv/bin/python -m pytest -q testler
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gurultu.gurultu_modeli import (cekirdek_ozilinti, cekirdek_tasarla, iliskili_alan, kanal_cholesky,
                                    kanal_korelasyonu, lin_to_srgb, ozilinti, pg_uydur, sentetik_gurultulu,
                                    sentetik_ornek_np, srgb_to_lin)
from gurultu.model import DnCNN, mac_sayisi, parametre_sayisi
from gurultu.egitim import dihedral


def _gauss_cekirdek(k=9, sy=0.8, sx=1.3):
    """Yönsüz olmayan (anizotropik) bilinen bir çekirdek, Σh² = 1."""
    u = np.arange(k) - k // 2
    h = np.exp(-(u[:, None] ** 2) / (2 * sy ** 2) - (u[None, :] ** 2) / (2 * sx ** 2))
    return h / np.sqrt((h ** 2).sum())


# --- (1) sRGB gidiş-dönüş -------------------------------------------------------------
def test_srgb_gidis_donus_numpy():
    x = np.linspace(0, 1, 10001)
    assert np.max(np.abs(lin_to_srgb(srgb_to_lin(x)) - x)) < 1e-9
    l = np.linspace(0, 1, 10001)
    assert np.max(np.abs(srgb_to_lin(lin_to_srgb(l)) - l)) < 1e-9
    # bilinen değerler ve süreklilik
    assert srgb_to_lin(np.array(1.0)) == pytest.approx(1.0)
    assert srgb_to_lin(np.array(0.5)) == pytest.approx(0.21404, abs=1e-4)
    assert np.all(np.diff(srgb_to_lin(x)) >= 0)


def test_srgb_gidis_donus_torch_ve_numpy_uyumu():
    x = torch.linspace(0, 1, 4097, dtype=torch.float32)
    assert torch.max(torch.abs(lin_to_srgb(srgb_to_lin(x)) - x)) < 1e-5
    np.testing.assert_allclose(srgb_to_lin(x).numpy(), srgb_to_lin(x.numpy()), atol=1e-6)
    # dal dışı negatif değerlerde NaN üretmemeli
    assert torch.isfinite(lin_to_srgb(torch.tensor([-0.1, 0.0, 1.2]))).all()


def test_srgb_uint8_reddedilir():
    with pytest.raises(TypeError):
        srgb_to_lin(np.zeros(3, np.uint8))


# --- (6) PG uydurma bilinen a, b'yi geri bulur -------------------------------------------
@pytest.mark.parametrize("a,b", [(0.004, 2e-5), (0.0008, 5e-6), (0.02, 0.0)])
def test_pg_uydurma_bilinen_parametreleri_bulur(a, b):
    rng = np.random.default_rng(0)
    K = 64
    say = np.zeros((3, K)); s1 = np.zeros((3, K)); s2 = np.zeros((3, K)); sx = np.zeros((3, K))
    for c in range(3):
        l = rng.uniform(0, 1, 2_000_000)
        n = rng.normal(0, 1, l.size) * np.sqrt(a * l + b)
        kutu = np.clip((l * K).astype(int), 0, K - 1)
        say[c] = np.bincount(kutu, minlength=K)
        s1[c] = np.bincount(kutu, n, minlength=K)
        s2[c] = np.bincount(kutu, n * n, minlength=K)
        sx[c] = np.bincount(kutu, l, minlength=K)
    sonuc = pg_uydur(say, s1, s2, sx)
    np.testing.assert_allclose(sonuc["a"], a, rtol=0.03)
    assert np.all(np.abs(sonuc["b"] - b) < 0.05 * a + 2e-6)
    assert np.all(sonuc["a"] >= 0) and np.all(sonuc["b"] >= 0)
    if a > 0.001:
        assert np.all(sonuc["r2"] > 0.95)


# --- (7) öz-ilinti kestiricisi ve (8) çekirdek tasarımı ----------------------------------
def test_ozilinti_beyaz_gurultude_delta():
    z = np.random.default_rng(1).normal(size=(200, 64, 64, 3)).astype(np.float32)
    R = ozilinti(z, r=4)
    assert R[4, 4] == pytest.approx(1.0)
    R0 = R.copy(); R0[4, 4] = 0
    assert np.abs(R0).max() < 0.01


def test_tasarlanan_cekirdek_R_yi_yakalar():
    h0 = _gauss_cekirdek()
    R = cekirdek_ozilinti(h0, r=4)                 # hedef öz-ilinti (anizotropik)
    h = cekirdek_tasarla(R, k=9)
    assert np.sum(h ** 2) == pytest.approx(1.0)
    assert np.abs(cekirdek_ozilinti(h, r=4) - R).max() < 0.03


def test_uretilen_iliskili_alanin_olculen_ozilintisi_ve_kanal_korelasyonu():
    h0 = _gauss_cekirdek()
    R_hedef = cekirdek_ozilinti(h0, r=4)
    C = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.5], [0.3, 0.5, 1.0]])
    gen = torch.Generator().manual_seed(0)
    eta = iliskili_alan(256, 64, 64, torch.tensor(h0, dtype=torch.float32),
                        torch.tensor(kanal_cholesky(C), dtype=torch.float32), gen)
    z = eta.permute(0, 2, 3, 1).numpy()
    assert z.var() == pytest.approx(1.0, rel=0.05)              # Σh² = 1, C_cc = 1
    assert np.abs(ozilinti(z, r=4) - R_hedef).max() < 0.03      # ölçülen ≈ kuramsal ρ_h
    assert np.abs(kanal_korelasyonu(z) - C).max() < 0.03        # L Lᵀ = C
    # uçtan uca: ölçülen R'den tasarlanan çekirdek de aynı öz-ilintiyi verir
    h = cekirdek_tasarla(ozilinti(z, r=4))
    assert np.abs(cekirdek_ozilinti(h) - R_hedef).max() < 0.04


def test_maskeli_ozilinti_maskesizle_ayni_beklentide():
    rng = np.random.default_rng(2)
    h0 = _gauss_cekirdek(sy=1.0, sx=1.0)
    gen = torch.Generator().manual_seed(3)
    z = iliskili_alan(128, 64, 64, torch.tensor(h0, dtype=torch.float32), torch.eye(3), gen)
    z = z.permute(0, 2, 3, 1).numpy()
    m = rng.uniform(size=z.shape[:3]) > 0.3                   # pikselerin %30'u geçersiz
    np.testing.assert_allclose(ozilinti(z, 4, m), ozilinti(z, 4), atol=0.03)


# --- (2) G gürültüsünün std'si σ'ya yakın ----------------------------------------------
@pytest.mark.parametrize("kosul", ["G", "GC"])
def test_G_gurultusu_std_sigmaya_yakin(kosul):
    sigma = 0.03
    x = torch.full((64, 3, 64, 64), 0.5)
    h = torch.tensor(_gauss_cekirdek(), dtype=torch.float32)
    L = torch.tensor(kanal_cholesky(np.eye(3) * 0.5 + 0.5), dtype=torch.float32)
    y = sentetik_gurultulu(x, kosul, sigma=torch.full((64,), sigma), h=h, L=L,
                           gen=torch.Generator().manual_seed(0))
    beklenen = np.sqrt(sigma ** 2 + (1 / 255) ** 2 / 12)      # niceleme gürültüsü dahil
    assert float((y - x).std()) == pytest.approx(beklenen, rel=0.03)


# --- (3) PG varyans yasası --------------------------------------------------------------
@pytest.mark.parametrize("kosul", ["PG", "PGC"])
def test_PG_varyans_yasasi(kosul):
    a = torch.tensor([0.005, 0.003, 0.008]); b = torch.tensor([5e-5, 1e-4, 2e-5])
    h = torch.tensor(_gauss_cekirdek(), dtype=torch.float32)
    L = torch.tensor(kanal_cholesky(np.eye(3) * 0.6 + 0.4), dtype=torch.float32)
    for l in (0.1, 0.3, 0.5):
        x = torch.full((48, 3, 64, 64), float(lin_to_srgb(np.array(l))))
        y = sentetik_gurultulu(x, kosul, a=a.expand(48, 3), b=b.expand(48, 3), h=h, L=L,
                               gen=torch.Generator().manual_seed(1))
        fark = srgb_to_lin(y) - srgb_to_lin(x)
        olculen = fark.permute(1, 0, 2, 3).reshape(3, -1).var(1)
        beklenen = a * srgb_to_lin(x[0, :, 0, 0]) + b
        np.testing.assert_allclose(olculen.numpy(), beklenen.numpy(), rtol=0.06)


# --- (5) sentetik üretici [0,1] aralığı ve 8 bit niceleme -----------------------------------
@pytest.mark.parametrize("kosul", ["G", "GC", "PG", "PGC"])
def test_sentetik_aralik_ve_niceleme(kosul):
    rng = np.random.default_rng(0)
    temiz = rng.integers(0, 256, size=(4, 48, 48, 3), dtype=np.uint8)   # uçlar dahil → kırpma devrede
    h = _gauss_cekirdek(); L = kanal_cholesky(np.eye(3) * 0.5 + 0.5)
    y = sentetik_ornek_np(temiz, kosul, sigma=np.full(4, 0.08), a=[0.01, 0.01, 0.01], b=[1e-3] * 3,
                          h=h, L=L, tohum=5)
    assert y.shape == temiz.shape and y.dtype == np.float32
    assert y.min() >= 0.0 and y.max() <= 1.0
    assert np.abs(y * 255 - np.round(y * 255)).max() < 1e-4
    assert y.min() == 0.0 and y.max() == 1.0                   # kırpma gerçekten oluyor
    # aynı tohum aynı sonucu verir
    np.testing.assert_array_equal(y, sentetik_ornek_np(temiz, kosul, sigma=np.full(4, 0.08), a=[0.01] * 3,
                                                       b=[1e-3] * 3, h=h, L=L, tohum=5))


# --- (9) DnCNN ---------------------------------------------------------------------------
@pytest.mark.parametrize("derinlik", [17, 8])
def test_dncnn_cikti_boyutu_ve_parametre_sayisi(derinlik):
    m = DnCNN(derinlik=derinlik).eval()
    y = torch.rand(2, 3, 40, 52)
    with torch.no_grad():
        xh = m(y)
        r = m.artik(y)
    assert xh.shape == y.shape and r.shape == y.shape
    torch.testing.assert_close(xh, y - r)                      # x̂ = y − f_θ(y)
    beklenen = (3 * 64 * 9 + 64) + (derinlik - 2) * (64 * 64 * 9 + 2 * 64) + (64 * 3 * 9 + 3)
    assert parametre_sayisi(m) == beklenen
    assert mac_sayisi(derinlik, 64, 40, 52) == 40 * 52 * 9 * (3 * 64 + (derinlik - 2) * 64 * 64 + 64 * 3)


def test_dncnn_baslangicta_kimlik_ve_gradyan_akar():
    m = DnCNN(derinlik=8)
    y = torch.rand(4, 3, 32, 32)
    torch.testing.assert_close(m.eval()(y), y)                 # son katman sıfır → x̂ = y
    m.train()
    torch.nn.functional.mse_loss(m.artik(y), 0.05 * torch.randn_like(y)).backward()
    assert m.govde[-1].weight.grad.abs().sum() > 0


def test_dihedral_sekiz_farkli_donusum_ve_ciftlere_ayni():
    x = torch.arange(16.0).reshape(1, 1, 4, 4).expand(8, 2, 4, 4).clone()
    d = dihedral(x, torch.arange(8))
    farkli = {tuple(d[i, 0].flatten().tolist()) for i in range(8)}
    assert len(farkli) == 8
    torch.testing.assert_close(d[:, 0], d[:, 1])               # aynı örneğin kanallarına aynı dönüşüm

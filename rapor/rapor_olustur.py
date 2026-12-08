"""BİL458 dönem projesi raporunu hocanın .docx şablonundan üretir.

Kapak doldurulur, şablonun yönerge/örnek gövdesi silinir ve yerine metin/*.md dosyalarındaki
bölümler yazılır. Sayılar yalnızca dosyalardan alınır (veri/, sonuclar/, TASARIM.md, kod sabitleri);
bir sonuç dosyası henüz yoksa ilgili yere göze batan "[SONUÇ BEKLENİYOR: …]" işareti konur.

Kullanım (herhangi bir klasörden):
    ../.venv/bin/python rapor/rapor_olustur.py              # proje/ içinden
    seçenekler: --testsiz (pytest çalıştırma)
                --onizleme-yok (sonuclar/sekiller'de olmayan parametre şekillerini üretme)
Çıktı: rapor/cikti/BIL458_Proje_Raporu.docx  (+ rapor/sekiller/onizleme/*.png)

metin/*.md sözdizimi:
    # / ##  başlık (Heading 1/2);  - madde;  boş satır paragraf ayırır;  <!-- --> yorum (atlanır)
    **kalın**  *italik*  `kod`  $matematik$ (_{alt} ^{üst}, _x ^x)
    $$ … $$ (n)          numaralı denklem (\\ satır kırar); numaralar 1, 2, … sırasıyla denetlenir
    [@anahtar; @a2]      IEEE atıf (ilk atıf sırasına göre numara; kaynaklar.md)
    {sekil:ad} {tablo:ad}  "Şekil n" / "Tablo n" (ilk geçiş sırasına göre)
    {{yuva}}             Veriler sınıfının hesapladığı değer
    [[BEKLENİYOR: …]]    sonuç gelince yazılacak yorum için işaret
    ::tablo ad [g1,g2] | başlık   (ardından | satırları ve ::son; satır yoksa tablo verilerden kurulur)
    ::sekil ad | başlık   ::algoritma … ::son   ::kod dosya:ad[baş..son] | başlık   ::enkotu ETİKET ölçüt   ::sayfa
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # proje klasörlerine __pycache__ yazılmasın

import argparse  # noqa: E402
import ast  # noqa: E402
import copy  # noqa: E402
import datetime as dt  # noqa: E402
import glob  # noqa: E402
import importlib.metadata as im  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import textwrap  # noqa: E402
import unicodedata  # noqa: E402
import warnings  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import docx  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm  # noqa: E402

# ------------------------------------------------------------------------------------ yollar
RAPOR = Path(__file__).resolve().parent
PROJE = RAPOR.parent
KOK = PROJE.parent
SABLON = KOK / "hoca_dosyalari" / "BIL458_Proje_Rapor_Sablonu.docx"
METIN = RAPOR / "metin"
CIKTI = RAPOR / "cikti"
ONIZLEME = RAPOR / "sekiller" / "onizleme"
SONUC = PROJE / "sonuclar"
VERI = PROJE / "veri"
KAYNAKLAR = RAPOR / "kaynaklar.md"
TASARIM = PROJE / "TASARIM.md"
CIKTI_DOCX = CIKTI / "BIL458_Proje_Raporu.docx"
sys.path.insert(0, str(PROJE))

# ------------------------------------------------------------------------- kapak bilgileri
BASLIK = ("Sentetikten Gerçeğe Gürültü Giderme: Gürültü Modelinin Gerçek Telefon "
          "Görüntülerinde Başarıma Etkisi")
EKIP = [("Murat Emre ABATAY", "23120205068", "Veri hattı, gürültü modeli, DnCNN eğitimi, notebook — %50"),
        ("Ahmet Hamza YAVUZ", "23120205059", "Klasik yöntemler, değerlendirme ve istatistik, rapor ve sunum — %50")]
TESLIM = "13.12.2026"
DEPO = "https://github.com/muratemreabatay/bil458-gurultu-giderme"
YAZARLAR = "Murat Emre Abatay; Ahmet Hamza Yavuz"

BOLUMLER = ["00_ozet.md", "01_giris.md", "02_yontem.md", "03_uygulama.md", "04_deneysel_sonuclar.md",
            "05_tartisma.md", "06_test_etik.md", "07_sonuc.md", "#KAYNAKCA", "ek_a_kod.md"]

# Hocanın şablonundaki örnek numaralandırmaya uyum için beklenen sıra (farklıysa uyarı verilir)
BEKLENEN_SEKIL = {"akis": 1, "ogrenme": 2, "nitel": 3, "gurultu": 4, "enkotu": 5}
BEKLENEN_TABLO = {"deney": 1, "ana": 2, "ablasyon": 3, "wilcoxon": 4}  # dagilim: sayfa sınırı, alınmadı

# Şekiller: sonuclar/sekiller'deki dosya öneki (06_sekiller.py numaraları), rapordaki baskı genişliği (cm),
# dosya yoksa yer tutucu kutunun en/boy oranı. Genişlik gurultu/cizim.py DOGAL_GENISLIK_CM'den küçük
# olmamalı (o genişlikte en küçük yazı 7 pt; daha dar basılırsa 7 pt'nin altına iner). Oranlar
# cizim.py figsize + kayıt payından (bbox "tight", 0,04 in) ya da koordinatörün verdiği ölçülerden.
SEKILLER = {
    "akis": {"onek": ["sekil01"], "cm": [15.0], "oran": [8.6 / 14.9]},         # yatay, 14,9 × 8,6 cm
    "ogrenme": {"onek": ["sekil05"], "cm": [14.0], "oran": [2.63 / 5.47]},     # doğal ≥ 13,3 cm
    "nitel": {"onek": ["sekil08"], "cm": [11.5], "oran": [13.3 / 11.4]},       # 11,4 × 13,3 cm
    "parlaklik": {"onek": ["sekil07"], "cm": [15.0], "oran": [2.98 / 5.87]},   # sayfa sınırı: rapora alınmadı
    # sayfa sınırı: öz-ilinti (sekil03, 14,8 cm, kanal ilintisi sütunlu) alınmadı; çekirdek uyumu 3.2'de sayıyla
    "ozilinti": {"onek": ["sekil03"], "cm": [15.0], "oran": [9.14 / 14.79]},   # yalnız tanım, yerleştirilmiyor
    "gurultu": {"onek": ["sekil02"], "cm": [13.0], "oran": [5.69 / 12.42]},    # doğal 12,42 × 5,69 cm
    "enkotu": {"onek": ["sekil09"], "cm": [15.0], "oran": [14.1 / 14.85]},     # 5 sütun × 4 satır
}

TELEFON = {"IP": "iPhone 7", "S6": "Samsung Galaxy S6 Edge", "GP": "Google Pixel",
           "N6": "Motorola Nexus 6", "G4": "LG G4"}
ISIK = {"L": "düşük", "N": "normal", "H": "yüksek"}

# renkler (şablondan)
LACIVERT, IKINCIL, ZEBRA, KENAR, KUTU_KENAR = "1E2761", "5B6A8C", "EEF1F7", "BFC5D6", "C9D1E6"
GENISLIK = 9638  # metin genişliği (dxa)
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"


# ================================================================================= biçim
def sayi(x, b: int = 2) -> str | None:
    """Türkçe sayı: ondalık virgül, ≥ 10.000 için binlik nokta, eksi işareti U+2212."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    s = f"{abs(x):,.{b}f}"
    tam, _, ond = s.partition(".")
    tam = tam.replace(",", ".") if abs(x) >= 10000 else tam.replace(",", "")
    s = tam + ("," + ond if b > 0 else "")
    if x < 0 and float(f"{abs(x):.{b}f}") != 0:
        s = "−" + s
    return s


def kisa(x) -> str | None:
    """4.0 → '4', 3.5 → '3,5' (gereksiz sıfırlar atılır)."""
    s = sayi(x, 3)
    if s and "," in s:
        s = s.rstrip("0").rstrip(",")
    return s


def isaretli(x, b: int = 2) -> str | None:
    """Fark değerleri için işaretli sayı (+0,12 / −0,12)."""
    s = sayi(x, b)
    if s is None:
        return None
    return s if s.startswith("−") or float(x) == 0 else "+" + s


def bilimsel(x: float) -> str:
    """3e-4 → $3·10^{−4}$ (matematik yazımı)."""
    us = math.floor(math.log10(abs(x)))
    m = round(x / 10 ** us, 3)
    ms = kisa(m)
    us_s = f"−{-us}" if us < 0 else str(us)
    return f"${'' if ms == '1' else ms + '·'}10^{{{us_s}}}$"


def p_bicim(p) -> str:
    if p is None or not np.isfinite(p):
        return "–"
    return "< 0,001" if p < 1e-3 else "= " + sayi(p, 3)


def sahne_listesi(sahneler, kisa_bicim: bool = False) -> str:
    """[1,2,3,4,5,9,10] → '1–5, 9 ve 10' (kisa_bicim: '1–5, 9, 10')."""
    s = sorted(int(v) for v in sahneler)
    gruplar, bas = [], 0
    for i in range(1, len(s) + 1):
        if i == len(s) or s[i] != s[i - 1] + 1:
            g = s[bas:i]
            gruplar += [f"{g[0]}–{g[-1]}"] if len(g) >= 3 else [str(v) for v in g]
            bas = i
    if kisa_bicim or len(gruplar) == 1:
        return ", ".join(gruplar)
    return ", ".join(gruplar[:-1]) + " ve " + gruplar[-1]


@dataclass
class Eksik:
    """Henüz üretilmemiş bir sonuç: metinde '[SONUÇ BEKLENİYOR: aciklama]' olarak görünür."""
    aciklama: str


# ================================================================================= veriler
class Veriler:
    """Rapordaki bütün sayıları dosyalardan yükler ve {{yuva}} değerlerini hesaplar."""

    def __init__(self, test_calistir: bool = True):
        self.y: dict[str, str | Eksik] = {}
        self.uyarilar: list[str] = []
        self.kullanilan: set[str] = set()
        self._yukle()
        self._veri()
        self._gurultu_parametreleri()
        self._klasik()
        self._egitim()
        self._model_ve_ortam()
        self._sonuclar()
        self._sizinti()
        self._testler(test_calistir)
        self.y["depo"] = DEPO

    # ------------------------------------------------------------------ yardımcılar
    def uyar(self, m: str) -> None:
        self.uyarilar.append(m)

    @staticmethod
    def _csv(yol: Path) -> pd.DataFrame | None:
        return pd.read_csv(yol, keep_default_na=True) if yol.exists() else None

    @staticmethod
    def _json(yol: Path):
        return json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else None

    def yuva(self, anahtar: str):
        if anahtar not in self.y:
            raise KeyError(f"Bilinmeyen yuva: {{{{{anahtar}}}}}")
        self.kullanilan.add(anahtar)
        return self.y[anahtar]

    def koy(self, anahtar: str, deger, eksik: str) -> None:
        """Değer None ise Eksik işareti koyar."""
        self.y[anahtar] = Eksik(eksik) if deger is None else deger

    # ------------------------------------------------------------------ yükleme
    def _yukle(self) -> None:
        self.meta = pd.read_csv(VERI / "meta.csv", dtype={"ad": str, "telefon": str, "parlaklik": str},
                                keep_default_na=False).set_index("ad")
        self.bolunme = self._json(VERI / "bolunme.json")
        self.param = self._json(VERI / "gurultu_parametreleri.json")
        self.klasik = self._json(SONUC / "klasik_ayar.json")
        tab = SONUC / "tablolar"
        self.ozet = self._csv(tab / "ozet_tablo.csv")
        self.wil = self._csv(tab / "wilcoxon.csv")
        self.acik = self._csv(tab / "acik_kapama.csv")
        self.enkotu = self._csv(tab / "en_kotu_ornekler.csv")
        yol = SONUC / "test_sonuclari.csv"
        self.test_df = (pd.read_csv(yol, dtype={"telefon": str, "parlaklik": str, "kosul": str},
                                    keep_default_na=False) if yol.exists() else None)
        self.pdoku = self._csv(SONUC / "parlaklik_doku.csv")
        self.deg_bilgi = self._json(SONUC / "degerlendirme_bilgi.json")
        self.loglar = [json.loads(Path(p).read_text(encoding="utf-8"))
                       for p in sorted(glob.glob(str(SONUC / "loglar" / "egitim_*.json")))]
        self.tasarim = TASARIM.read_text(encoding="utf-8") if TASARIM.exists() else ""
        from gurultu import analiz, egitim  # torch vb. yükler; dosya yazmaz
        self.analiz, self.egitim = analiz, egitim

    # ------------------------------------------------------------------ veri seti
    def _veri(self) -> None:
        b, m = self.bolunme, self.meta
        adlar = {k: list(b[k]) for k in ("egitim", "dogrulama", "test")}
        tum = sum(adlar.values(), [])
        mt = m.loc[tum]
        self.kume_adlari = adlar
        y = self.y
        y["n_cift"] = str(len(tum))
        y["n_sahne"] = str(mt["sahne"].nunique())
        y["n_telefon"] = str(mt["telefon"].nunique())
        say = mt["telefon"].value_counts()
        y["telefon_dagilimi"] = ", ".join(f"{TELEFON.get(t, t)} ({t}) {n}" for t, n in say.items())
        y["en_cok_telefon"] = f"{TELEFON.get(say.index[0], say.index[0])} ({say.iloc[0]})"
        y["en_az_telefon"] = f"{TELEFON.get(say.index[-1], say.index[-1])} ({say.iloc[-1]})"
        isik = mt["parlaklik"].value_counts()
        parca = [f"{ISIK[k]} ({k}) {int(isik[k])}" for k in ("L", "N", "H") if k in isik]
        y["isik_dagilimi"] = ", ".join(parca[:-1]) + " ve " + parca[-1]
        y["n_isik_H"] = str(int(isik.get("H", 0)))
        y["iso_min"], y["iso_max"] = sayi(mt["iso"].min(), 0), sayi(mt["iso"].max(), 0)
        mp = mt["yukseklik"] * mt["genislik"] / 1e6
        y["mp_min"], y["mp_max"] = sayi(mp.min(), 1), sayi(mp.max(), 1)
        y["girdi_psnr_min"], y["girdi_psnr_max"] = sayi(mt["girdi_psnr"].min()), sayi(mt["girdi_psnr"].max())
        y["girdi_psnr_medyan"] = sayi(mt["girdi_psnr"].median())
        for k, ad in (("egitim", "egitim"), ("dogrulama", "dogrulama"), ("test", "test")):
            y[f"n_{ad}"] = str(len(adlar[k]))
        sah = b["sahneler"]
        y["egitim_sahneleri"] = sahne_listesi(sah["egitim"])
        y["egitim_sahneleri_kisa"] = sahne_listesi(sah["egitim"], True)
        y["dogrulama_sahnesi"] = sahne_listesi(sah["dogrulama"])
        y["test_sahneleri"] = sahne_listesi(sah["test"])
        y["test_sahneleri_kisa"] = sahne_listesi(sah["test"], True)
        for k in ("egitim", "test"):
            iso = m.loc[adlar[k], "iso"]
            y[f"{k}_iso"] = f"{sayi(iso.min(), 0)}–{sayi(iso.max(), 0)}"
        # görüntü başına yama/blok sayısı: bir .npz dosyasından
        with np.load(VERI / "islenmis" / f"{adlar['egitim'][0]}.npz") as z:
            n_yama, yama = z["yama_temiz"].shape[:2]
            n_blok, blok = z["blok_temiz"].shape[:2]
        y["yama_goruntu"], y["yama_boy"] = str(n_yama), str(yama)
        y["blok_goruntu"], y["blok_boy"] = str(n_blok), str(blok)
        self.n_egitim_yama = len(adlar["egitim"]) * n_yama
        y["egitim_yama"] = sayi(self.n_egitim_yama, 0)
        y["dogrulama_blok"] = str(len(adlar["dogrulama"]) * n_blok)
        y["test_blok"] = str(len(adlar["test"]) * n_blok)
        boyut = sum(p.stat().st_size for p in (VERI / "islenmis").glob("*.npz"))
        y["islenmis_gb"] = sayi(boyut / 1e9, 1)
        # Tablo 5: dağılım
        self.dagilim = []
        for etiket, k in (("Eğitim", "egitim"), ("Doğrulama", "dogrulama"), ("Test", "test"), ("Toplam", None)):
            d = mt if k is None else m.loc[adlar[k]]
            sahne = "" if k is None else sahne_listesi(sah[k], True)
            satir = [etiket, sahne, str(len(d))]
            satir += [str(int((d["telefon"] == t).sum())) for t in TELEFON]
            satir += [str(int((d["parlaklik"] == i).sum())) for i in ISIK]
            satir += [f"{sayi(d['iso'].min(), 0)}–{sayi(d['iso'].max(), 0)}"]
            self.dagilim.append(satir)

    # ------------------------------------------------------------------ gürültü parametreleri
    def _gurultu_parametreleri(self) -> None:
        p, y = self.param, self.y
        g = p["goruntuler"]
        sig = np.array([v["sigma"] for v in g.values()]) * 255
        y["sigma_min"], y["sigma_med"], y["sigma_max"] = (sayi(sig.min()), sayi(np.median(sig)), sayi(sig.max()))
        r2 = np.array([v["r2"] for v in g.values()], float).ravel()
        bb = np.array([v["b"] for v in g.values()], float).ravel()
        gecerli = np.isfinite(r2)
        y["r2_med"] = sayi(np.median(r2[gecerli]), 3)
        y["r2_09"] = sayi(100 * np.mean(np.where(gecerli, r2, -1) > 0.9), 1)
        y["r2_07"] = sayi(100 * np.mean(np.where(gecerli, r2, -1) > 0.7), 1)
        y["r2_07_disi"] = sayi(100 * np.mean(~(np.where(gecerli, r2, -1) > 0.7)), 1)
        y["b0_oran"] = sayi(100 * np.mean(bb == 0), 1)
        for alan, on in (("srgb", "R1"), ("lin", "R1L")):
            R = np.asarray(p[f"R_{alan}"])
            r = R.shape[0] // 2
            y[f"{on}_yatay"] = sayi((R[r, r - 1] + R[r, r + 1]) / 2, 3)
            y[f"{on}_dikey"] = sayi((R[r - 1, r] + R[r + 1, r]) / 2, 3)
            y[f"{on}_capraz"] = sayi((R[r - 1, r - 1] + R[r - 1, r + 1] + R[r + 1, r - 1] + R[r + 1, r + 1]) / 4, 3)
        C = np.asarray(p["C_srgb"])
        y["C_RG"], y["C_RB"], y["C_GB"] = sayi(C[0, 1], 3), sayi(C[0, 2], 3), sayi(C[1, 2], 3)
        y["uyum_srgb"] = sayi(p["cekirdek_uyum_hatasi"]["srgb"], 4)
        y["uyum_lin"] = sayi(p["cekirdek_uyum_hatasi"]["lin"], 4)
        for alan in ("srgb", "lin"):
            zv = p["z_varyans"][alan]
            y[f"zvar_{alan}"] = sayi(zv, 3)
            y[f"sigma_fazla_{alan}"] = sayi(100 * (1 / math.sqrt(zv) - 1), 0)
        if sorted(p["egitim_adlari"]) != sorted(self.kume_adlari["egitim"]):
            self.uyar("Gürültü parametreleri bölünmedeki eğitim kümesinden kestirilmemiş!")

    # ------------------------------------------------------------------ klasik ayar
    def _klasik(self) -> None:
        y, k = self.y, self.klasik
        anahtarlar = ["val_blok", "val_girdi_psnr", "sigma_hat_ort", "izgara_genisletme_cumlesi",
                      "tv_altkume_cumlesi"] + [f"{a}_{b}" for a in ("wiener", "tv", "nlm")
                                              for b in ("k", "psnr", "ssim", "ms")] + ["wiener_w"]
        if k is None:
            for a in anahtarlar:
                y[a] = Eksik("klasik yöntem ayarı (sonuclar/klasik_ayar.json)")
            self.klasik_param = {}
            return
        y["val_blok"] = str(k["blok_sayisi"])
        y["val_girdi_psnr"] = sayi(k["girdi_psnr"])
        y["sigma_hat_ort"] = sayi(k["sigma_ort"] * 255)
        dog = self.kume_adlari["dogrulama"]
        y["val_sigma_gercek"] = sayi(self.meta.loc[dog, "srgb_std_tum"].mean() * 255)
        self.klasik_param = {}
        genisletilen = []
        for ad, on in (("Wiener", "wiener"), ("TV", "tv"), ("NLM", "nlm")):
            v = k["yontemler"][ad]
            self.klasik_param[ad] = v["parametreler"]
            y[f"{on}_k"] = kisa(v["parametreler"]["k"])
            if "w" in v["parametreler"]:
                y[f"{on}_w"] = str(v["parametreler"]["w"])
            y[f"{on}_psnr"] = sayi(v["dogrulama_psnr"])
            y[f"{on}_ssim"] = sayi(v["dogrulama_ssim"], 3)
            y[f"{on}_ms"] = sayi(v["ms_blok_sigma_dahil"], 1)
            if v.get("son_izgara") and v["son_izgara"] != k["izgara"][ad]:
                genisletilen.append(ad)
            if v.get("izgara_sinirinda"):
                self.uyar(f"{ad}: seçilen değer genişletilmiş ızgaranın da sınırında: {v['izgara_sinirinda']}")
            if float(v["parametreler"]["k"]) <= 1:
                self.uyar(f"{ad}: k ≤ 1; 3.4'teki 'k değerlerinin 1'den büyük olması' cümlesi gözden geçirilmeli")
        if len(genisletilen) == 3:
            y["izgara_genisletme_cumlesi"] = ("Üç yöntemde de ilk seçilen değer başlangıç ızgarasının üst sınırına "
                                              "düştüğü için genişletilmiş ızgara kullanılmıştır.")
        elif genisletilen:
            y["izgara_genisletme_cumlesi"] = f"Genişletme yalnızca {' ve '.join(genisletilen)} için gerekmiştir."
        else:
            y["izgara_genisletme_cumlesi"] = ""
        alt = k["yontemler"]["TV"].get("alt_kume", {})
        y["tv_altkume_cumlesi"] = (
            f"TV'nin ızgara araması süre sınırı nedeniyle doğrulama bloklarının sabit tohumlu {alt['blok_sayisi']} "
            "bloktan oluşan bir alt kümesinde yapılmış, seçilen değerin başarımı bütün bloklarda ölçülmüştür."
            if alt.get("kullanildi") else "")
        if set(k.get("dogrulama_goruntuleri", [])) != set(dog):
            self.uyar("klasik_ayar.json'daki doğrulama görüntüleri bölünmeyle aynı değil!")

    # ------------------------------------------------------------------ eğitim
    def _egitim(self) -> None:
        y, L, eg = self.y, self.loglar, self.egitim
        import inspect
        imza = inspect.signature(eg.egit).parameters

        def tek(alan, varsayilan):
            degerler = sorted({lg[alan] for lg in L if alan in lg})
            if len(degerler) > 1:
                self.uyar(f"Eğitim loglarında farklı '{alan}' değerleri: {degerler}")
            return degerler[0] if degerler else varsayilan

        adim = int(tek("adim", eg.VARSAYILAN_ADIM))
        yigin = int(tek("yigin", imza["yigin"].default))
        lr = float(tek("lr", eg.VARSAYILAN_LR))
        eta_min = float(tek("eta_min", imza["eta_min"].default))
        val_her = int(tek("val_her", max(eg.KAYIP_HER, (adim // 20) // eg.KAYIP_HER * eg.KAYIP_HER)))
        y["adim"] = sayi(adim, 0)
        y["yigin"] = str(yigin)
        y["lr"] = bilimsel(lr)
        y["eta_min"] = bilimsel(eta_min)
        y["val_her"] = str(val_her)
        y["val_blok_egitim"] = str(eg.DOGRULAMA_BLOK)
        y["donem"] = sayi(adim * yigin / self.n_egitim_yama, 1)
        self.n_model_beklenen = len(self.analiz.BEKLENEN_MODELLER)
        y["n_model_beklenen"] = str(self.n_model_beklenen)
        # TASARIM.md Bölüm 8'deki ön deneme sayıları
        m1 = re.search(r"1e-3 → ([\d.]+) dB, 3e-4 → ([\d.]+) dB", self.tasarim)
        m2 = re.search(r"f\(y\) std ≈ ([\d.]+).*?gerçek gürültü std ≈ ([\d.]+)", self.tasarim)
        self.koy("on_deneme_lr3", sayi(float(m1.group(1))) if m1 else None, "ön deneme sonucu (TASARIM.md Bölüm 8)")
        self.koy("on_deneme_lr4", sayi(float(m1.group(2))) if m1 else None, "ön deneme sonucu (TASARIM.md Bölüm 8)")
        self.koy("he_artik_std", sayi(float(m2.group(1)), 3) if m2 else None, "TASARIM.md Bölüm 8")
        self.koy("gercek_gurultu_std", sayi(float(m2.group(2)), 3) if m2 else None, "TASARIM.md Bölüm 8")
        # loglardan sayılar
        n = len(L)
        if n == 0:
            y["egitim_suresi_cumlesi"] = Eksik("eğitim süreleri (sonuclar/loglar/egitim_*.json)")
        else:
            parca = []
            for d in (17, 8):
                g = [lg for lg in L if int(lg["derinlik"]) == d]
                if g:
                    dk = np.mean([lg["toplam_sn"] for lg in g]) / 60
                    ms = np.mean([lg["adim_basina_ms"] for lg in g])
                    parca.append(f"DnCNN-{d} için ortalama {sayi(dk, 0)} dakika (adım başına {sayi(ms, 0)} ms)")
            saat = sum(lg["toplam_sn"] for lg in L) / 3600
            cihaz = sorted({lg.get("cihaz", "?") for lg in L})
            ek = "" if n >= self.n_model_beklenen else f" (şu ana kadar tamamlanan {n} eğitim)"
            y["egitim_suresi_cumlesi"] = (f"Bir modelin eğitimi {'/'.join(c.upper() for c in cihaz)} üzerinde "
                                          f"{' ve '.join(parca)} sürmüş; {n} eğitimin toplamı {sayi(saat, 1)} "
                                          f"saat olmuştur{ek}.")
            if n != self.n_model_beklenen:
                self.uyar(f"Eğitim logu sayısı {n}, beklenen {self.n_model_beklenen}")
            if n and self.n_egitim_yama != int(tek("egitim_yama_sayisi", self.n_egitim_yama)):
                self.uyar("Loglardaki eğitim yama sayısı veriden hesaplanandan farklı")
        for kosul in ("G", "PGC", "Gercek"):
            g = [lg["son_dogrulama_psnr"] for lg in L if lg["kosul"] == kosul and int(lg["derinlik"]) == 17]
            self.koy(f"val_son_{kosul}", sayi(np.mean(g)) if g else None,
                     f"son doğrulama PSNR'ı, DnCNN-{'Gerçek' if kosul == 'Gercek' else kosul} (eğitim logları)")
        if L:
            dg = [np.ptp(lg["dogrulama_egrisi"]["psnr"][-4:]) for lg in L if len(lg["dogrulama_egrisi"]["psnr"]) >= 4]
            self.koy("val_son_degisim", sayi(max(dg)) if dg else None, "son doğrulama noktaları (eğitim logları)")
        else:
            y["val_son_degisim"] = Eksik("son doğrulama noktalarındaki değişim (eğitim logları)")

    # ------------------------------------------------------------------ model ve ortam
    def _model_ve_ortam(self) -> None:
        from gurultu.model import DnCNN, mac_sayisi, parametre_sayisi
        y = self.y
        for d in (17, 8):
            y[f"param{d}"] = sayi(parametre_sayisi(DnCNN(derinlik=d)), 0)
            y[f"mac{d}"] = sayi(mac_sayisi(d, 64, 256, 256) / 1e9)
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                 text=True).stdout.strip()
            bellek = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
            y["donanim"] = (f"{cpu}, {sayi(bellek / 2 ** 30, 0)} GB bellek; DnCNN eğitimi ve çıkarımı GPU'da "
                            "(PyTorch MPS), klasik yöntemler CPU'da")
        except Exception:  # noqa: BLE001
            y["donanim"] = Eksik("donanım bilgisi")

        def surum(*adlar):
            for a in adlar:
                try:
                    return im.version(a).split("+")[0]
                except im.PackageNotFoundError:
                    continue
            return "?"
        y["surumler"] = (f"Python {platform.python_version()}, PyTorch {surum('torch')}, NumPy {surum('numpy')}, "
                         f"SciPy {surum('scipy')}, scikit-image {surum('scikit-image')}, "
                         f"OpenCV {surum('opencv-python', 'opencv-python-headless', 'opencv-contrib-python')}, "
                         f"pandas {surum('pandas')}, Matplotlib {surum('matplotlib')}")

    # ------------------------------------------------------------------ test sonuçları
    def _sonuclar(self) -> None:
        y, oz = self.y, self.ozet
        ad = self.analiz.gorunen_ad
        self.gorunen_ad = ad
        bilgi = self.deg_bilgi or {}
        self.koy("cihaz_dncnn", str(bilgi["cihaz_dncnn"]).upper() if bilgi.get("cihaz_dncnn") else None,
                 "değerlendirme cihazı")
        self.koy("deg_yigin", str(bilgi["yigin"]) if bilgi.get("yigin") else None, "değerlendirme yığını")
        if bilgi and "blok_sayisi" in bilgi and str(bilgi["blok_sayisi"]) != y["test_blok"]:
            self.uyar(f"Değerlendirilen blok sayısı {bilgi['blok_sayisi']}, beklenen {y['test_blok']}")
        o = oz.set_index("etiket") if oz is not None else None
        self.oz = o

        def ozd(et, sutun, b=2):
            if o is None or et not in o.index:
                return None
            return sayi(o.loc[et, sutun], b)

        for et in ("G", "GC", "PG", "PGC", "Gercek"):
            nm = ad(et)
            self.koy(f"psnr_{et}", ozd(et, "psnr_ort"), f"PSNR {nm}")
            self.koy(f"std_{et}", ozd(et, "psnr_std"), f"std {nm}")
        # klasik temsilci: doğrulamada en iyi klasik yöntem TV (analiz.CIFTLER, 05_degerlendir.py)
        self.koy("psnr_TV", ozd("TV", "psnr_ort"), "PSNR TV (test)")
        kl = [k for k in ("Wiener", "TV", "NLM") if o is not None and k in o.index]
        if len(kl) == 3:
            en = o.loc[kl, "psnr_ort"].idxmax()
            if en != "TV":
                self.uyar(f"Testte en iyi klasik yöntem {en} (TV değil); 4.2'deki 'klasik temsilci TV' "
                          "cümlesine testteki sıralamayı ekle")
        # açık kapama
        a = self.acik.set_index("kosul") if self.acik is not None and len(self.acik) else None
        acik_db = (a["acik_db"].iloc[0] if a is not None else
                   (o.loc["Gercek", "psnr_ort"] - o.loc["G", "psnr_ort"]
                    if o is not None and {"G", "Gercek"} <= set(o.index) else None))
        self.koy("acik_db", sayi(acik_db), "açık (DnCNN-Gerçek − DnCNN-G, dB)")
        for M in ("GC", "PG", "PGC"):
            var = a is not None and M in a.index
            self.koy(f"oran_{M}", sayi(a.loc[M, "oran"]) if var else None, f"açık kapama oranı DnCNN-{M}")
            ga = (f"[{sayi(a.loc[M, 'ga_alt'])}; {sayi(a.loc[M, 'ga_ust'])}]"
                  if var and "ga_alt" in a.columns and np.isfinite(a.loc[M, "ga_alt"]) else None)
            self.koy(f"ga_{M}", ga, f"%95 GA DnCNN-{M}")
        self.koy("oran_PGC_yuzde", f"%{sayi(100 * a.loc['PGC', 'oran'], 0)}" if a is not None and "PGC" in a.index else None,
                 "açık kapama oranı DnCNN-PGC (%)")
        # tohum başına farklar (ablasyon)
        self.tohum_ort = None
        if self.test_df is not None:
            g = (self.test_df.groupby(["etiket", "tohum", "goruntu"])[["psnr", "ssim"]].mean()
                 .groupby(["etiket", "tohum"]).mean())
            self.tohum_ort = g
        for M, ref, anahtar in (("PG", "PGC", "d_PG_PGC"), ("GC", "PGC", "d_GC_PGC"), ("G", "PGC", "d_G_PGC"),
                                ("G_d8", "G", "d_G8"), ("Gercek_d8", "Gercek", "d_Gercek8")):
            d = self.fark(M, ref)
            self.koy(anahtar, d and isaretli(d[0]), f"Δ PSNR {ad(M)} − {ad(ref)}")
        # Wilcoxon
        w = self.wil
        if w is not None:
            gec = w[np.isfinite(w["p"])]
            y["wil_sayi"], y["wil_anlamli"] = str(len(gec)), str(int(gec["anlamli"].astype(bool).sum()))
        else:
            y["wil_sayi"] = Eksik("Wilcoxon karşılaştırma sayısı")
            y["wil_anlamli"] = Eksik("anlamlı karşılaştırma sayısı")
        for a, b in self.analiz.CIFTLER:
            A, B = self.analiz.etiket_normalle(a), self.analiz.etiket_normalle(b)
            y[f"wil_{A}_{B}"] = self.wil_metin(A, B)
        # parlaklık: PG − G en karanlık / en aydınlık iki aralık
        for anahtar, kutular in (("pg_g_karanlik", (0, 1)), ("pg_g_aydinlik", (6, 7))):
            v = self.parlaklik_fark("PG", "G", kutular)
            self.koy(anahtar, isaretli(v) if v is not None else None, "parlaklık kırılımı (parlaklik_doku.csv)")
        self._ek_kirilimlar()

    def fark(self, M: str, ref: str):
        """Aynı tohumdaki PSNR farkı (M − ref): (ortalama, std) ya da None."""
        g = self.tohum_ort
        if g is None:
            return None
        et = set(g.index.get_level_values(0))
        if M not in et or ref not in et:
            return None
        a, b = g.loc[M]["psnr"], g.loc[ref]["psnr"]
        ortak = a.index.intersection(b.index)
        if len(ortak) == 0:
            return None
        d = (a[ortak] - b[ortak]).to_numpy()
        return float(d.mean()), (float(d.std(ddof=1)) if len(d) > 1 else float("nan"))

    def wil_metin(self, A: str, B: str):
        w, ad = self.wil, self.gorunen_ad
        if w is not None:
            s = w[(w["A"] == A) & (w["B"] == B)]
            if len(s) and np.isfinite(s["p"].iloc[0]):
                r = s.iloc[0]
                return (f"medyan fark {isaretli(r['medyan_fark'])} dB, $r$ = {sayi(r['etki_r'])}, "
                        f"düzeltilmiş p {p_bicim(r['p_holm'])}")
            if not len(s):
                return Eksik(f"Wilcoxon {ad(A)} – {ad(B)} (bu çift analiz.CIFTLER'de yok)")
        return Eksik(f"Wilcoxon {ad(A)} – {ad(B)}")

    def _ek_kirilimlar(self) -> None:
        """Tartışma için ek kırılımlar: ISO grupları, parlaklık payları, ablasyon etkileşimi, en kötü bloklar."""
        y = self.y
        # parlaklık: PGC − GC aynı aralıklarda; en aydınlık iki aralığın piksel payı
        for anahtar, kutular in (("pgc_gc_karanlik", (0, 1)), ("pgc_gc_aydinlik", (6, 7))):
            v = self.parlaklik_fark("PGC", "GC", kutular)
            self.koy(anahtar, isaretli(v) if v is not None else None, "parlaklık kırılımı (parlaklik_doku.csv)")
        pay = None
        if self.pdoku is not None:
            t = self.pdoku[(self.pdoku["tur"] == "parlaklik") & (self.pdoku["etiket"] == "Girdi")]
            if not t.empty:
                pay = 100 * t.loc[t["kutu"].isin((6, 7)), "piksel"].sum() / t["piksel"].sum()
                self.koy("karanlik_pay", sayi(100 * t.loc[t["kutu"].isin((0, 1)), "piksel"].sum()
                                              / t["piksel"].sum(), 0), "en karanlık iki aralığın piksel payı")
        self.koy("aydinlik_pay", sayi(pay, 1) if pay is not None else None, "en aydınlık iki aralığın piksel payı")
        # ISO grupları: görüntü başına tohum ortalamalı PSNR farkları
        gruplar = {"dusuk": lambda i: i <= 200, "orta": lambda i: (i > 200) & (i < 1600), "yuksek": lambda i: i >= 1600}
        gt = None
        if self.test_df is not None:
            gt = self.analiz.goruntu_tohum_ortalamasi(self.test_df, "psnr")
            iso = self.test_df.groupby("goruntu")["iso"].first().reindex(gt.index).astype(float)
        for g, f in gruplar.items():
            if gt is None:
                for k in ("n", "Gercek_PGC", "G_TV", "PG_G"):
                    self.koy(f"iso_{g}_{k}", None, "ISO kırılımı (test_sonuclari.csv)")
                continue
            sec = gt[f(iso)]
            isolar = sorted(int(v) for v in iso[f(iso)].unique())
            self.koy(f"iso_{g}_ad", "ISO " + "–".join(str(v) for v in (isolar[0], isolar[-1]) if v is not None)
                     if len(isolar) > 1 else f"ISO {isolar[0]}", "ISO grubu adı")
            self.koy(f"iso_{g}_n", str(len(sec)), "ISO grubu görüntü sayısı")
            for k, (A, B) in {"Gercek_PGC": ("Gercek", "PGC"), "G_TV": ("G", "TV"), "PG_G": ("PG", "G")}.items():
                v = (sec[A] - sec[B]).mean() if A in sec and B in sec else None
                self.koy(f"iso_{g}_{k}", isaretli(v) if v is not None else None, "ISO kırılımı (test_sonuclari.csv)")
        # ablasyon: tek tek kayıpların toplamı ve etkileşim; D = 8'de açık; hız oranı
        d = {k: self.fark(M, "PGC") for k, M in (("PG", "PG"), ("GC", "GC"), ("G", "G"))}
        if all(d.values()):
            toplam = d["PG"][0] + d["GC"][0]
            self.koy("tek_kayip_toplam", isaretli(toplam), "ablasyon toplamı")
            self.koy("etkilesim", sayi(abs(d["G"][0] - toplam), 2), "ablasyon etkileşimi")
        else:
            self.koy("tek_kayip_toplam", None, "ablasyon toplamı")
            self.koy("etkilesim", None, "ablasyon etkileşimi")
        o = self.oz
        if o is not None and {"G_d8", "Gercek_d8", "G"}.issubset(o.index):
            self.koy("acik_d8", sayi(o.loc["Gercek_d8", "psnr_ort"] - o.loc["G_d8", "psnr_ort"]), "D = 8 açığı")
            self.koy("hiz_kat", sayi(o.loc["G", "sure_ms_medyan"] / o.loc["G_d8", "sure_ms_medyan"], 1), "hız oranı")
            self.koy("tv_g_fark", sayi(o.loc["TV", "psnr_ort"] - o.loc["G", "psnr_ort"]), "TV − DnCNN-G")
        else:
            for k in ("acik_d8", "hiz_kat", "tv_g_fark"):
                self.koy(k, None, "özet tablo")
        # en kötü beş blok (DnCNN-PGC): görüntü sayısı, PGC'nin Gerçek'i geçtiği blok sayısı, kazanç aralığı
        ek = self.enkotu
        if ek is not None and self.test_df is not None:
            e = ek[(ek["etiket"] == "PGC") & (ek["olcut"] == "psnr")]
            t = self.test_df[self.test_df["goruntu"].isin(e["goruntu"])]
            b = t.groupby(["etiket", "goruntu", "blok"])["psnr"].mean()
            anahtarlar = list(zip(e["goruntu"], e["blok"]))
            pgc = np.array([b.get(("PGC", g, k), np.nan) for g, k in anahtarlar])
            ger = np.array([b.get(("Gercek", g, k), np.nan) for g, k in anahtarlar])
            tv = np.array([b.get(("TV", g, k), np.nan) for g, k in anahtarlar])
            self.koy("enkotu_goruntu", str(e["goruntu"].nunique()), "en kötü blokların görüntü sayısı")
            self.koy("enkotu_pgc_ustun", str(int((pgc > ger).sum())), "PGC > Gerçek blok sayısı")
            self.koy("enkotu_girdi_min", sayi(e["girdi_psnr"].min()), "en kötü bloklarda girdi PSNR")
            self.koy("enkotu_girdi_max", sayi(e["girdi_psnr"].max()), "en kötü bloklarda girdi PSNR")
            self.koy("enkotu_kazanc_min", sayi(e["kazanc"].min(), 1), "en kötü bloklarda kazanç")
            self.koy("enkotu_kazanc_max", sayi(e["kazanc"].max(), 1), "en kötü bloklarda kazanç")
            self.koy("enkotu_tv_geride", sayi(np.nanmean(pgc - tv), 1), "en kötü bloklarda PGC − TV")
            k = ek[(ek["etiket"] == "PGC") & (ek["olcut"] == "kazanc")]
            self.koy("dusukkazanc_iso", "ISO " + ", ".join(str(int(v)) for v in sorted(k["iso"].unique())),
                     "en düşük kazançlı blokların ISO değerleri")
            self.koy("dusukkazanc_max", sayi(k["kazanc"].max(), 1), "en düşük kazançlar")
        else:
            for kk in ("enkotu_goruntu", "enkotu_pgc_ustun", "enkotu_girdi_min", "enkotu_girdi_max", "enkotu_kazanc_min",
                       "enkotu_kazanc_max", "enkotu_tv_geride", "dusukkazanc_iso", "dusukkazanc_max"):
                self.koy(kk, None, "en_kotu_ornekler.csv")

    def parlaklik_fark(self, A: str, B: str, kutular) -> float | None:
        t = self.pdoku
        if t is None:
            return None
        t = t[(t["tur"] == "parlaklik") & (t["kutu"].isin(kutular))]

        def psnr(et):
            s = t[t["etiket"] == et]
            if s.empty:
                return None
            v = []
            for _, grup in s.groupby("tohum"):
                mse = (grup["mse"] * grup["piksel"]).sum() / grup["piksel"].sum()
                v.append(10 * np.log10(1 / mse))
            return float(np.mean(v))
        a, b = psnr(A), psnr(B)
        return None if a is None or b is None else a - b

    # ------------------------------------------------------------------ sızıntı denetimi
    def _sizinti(self) -> None:
        y, k, m = self.y, self.kume_adlari, self.meta
        sahne = {ad: set(m.loc[v, "sahne"]) for ad, v in k.items()}
        ortak_sahne = (sahne["egitim"] & sahne["dogrulama"]) | (sahne["egitim"] & sahne["test"]) | \
                      (sahne["dogrulama"] & sahne["test"])
        kum = {ad: set(v) for ad, v in k.items()}
        ortak_g = (kum["egitim"] & kum["dogrulama"]) | (kum["egitim"] & kum["test"]) | (kum["dogrulama"] & kum["test"])
        y["sizinti_sahne"], y["sizinti_goruntu"] = str(len(ortak_sahne)), str(len(ortak_g))
        if ortak_sahne or ortak_g:
            self.uyar(f"SIZINTI: ortak sahne {ortak_sahne}, ortak görüntü {len(ortak_g)}")
        ayni = sorted(self.param["egitim_adlari"]) == sorted(k["egitim"])
        y["sizinti_parametre"] = "aynıdır" if ayni else "FARKLIDIR"
        if self.klasik is not None:
            kd = self.klasik.get("dogrulama_goruntuleri", [])
            tamam = set(kd) == kum["dogrulama"]
            y["sizinti_klasik"] = (f"ayar dosyasındaki {len(kd)} görüntünün tamamı doğrulama kümesindendir" if tamam
                                   else "AYAR DOSYASINDAKİ GÖRÜNTÜLER DOĞRULAMA KÜMESİYLE UYUŞMUYOR")
        else:
            y["sizinti_klasik"] = Eksik("klasik ayar dosyası")

    # ------------------------------------------------------------------ birim testleri
    def _testler(self, calistir: bool) -> None:
        y = self.y
        anahtarlar = ("test_sayisi", "test_gecen", "test_atlanan", "test_basarisiz")
        y["test_atlanan_cumlesi"] = ""
        if not calistir:
            for a in anahtarlar:
                y[a] = Eksik("birim test sonuçları (--testsiz verildi)")
            return
        ortam = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        s = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", "testler"],
                           cwd=PROJE, env=ortam, capture_output=True, text=True, timeout=600)
        cikti = s.stdout + s.stderr
        say = {k: int(v) for v, k in re.findall(r"(\d+) (passed|skipped|failed|errors?)", cikti)}
        gecen, atlanan = say.get("passed", 0), say.get("skipped", 0)
        basarisiz = say.get("failed", 0) + say.get("error", 0) + say.get("errors", 0)
        y["test_sayisi"] = str(gecen + atlanan + basarisiz)
        y["test_gecen"], y["test_atlanan"], y["test_basarisiz"] = str(gecen), str(atlanan), str(basarisiz)
        self.test_ozeti = cikti.strip().splitlines()[-1] if cikti.strip() else "?"
        if basarisiz:
            self.uyar(f"Birim testlerinde başarısızlık var: {self.test_ozeti}")
        nedenler = re.findall(r"SKIPPED \[\d+\] [^:]+:\d+: (.+)", cikti)
        if atlanan:
            if all("PyWavelets" in n for n in nedenler) and nedenler:
                y["test_atlanan_cumlesi"] = ("Atlanan test, NumPy ile yazılan $σ̂$ kestiriminin skimage ile birebir "
                                             "aynı sonucu verdiğini sınar; ortamda PyWavelets kurulu olmadığı için "
                                             "çalıştırılamamıştır.")
            else:
                y["test_atlanan_cumlesi"] = "Atlanma nedenleri: " + "; ".join(sorted(set(nedenler))) + "."

    # ------------------------------------------------------------------ tablolar
    def tablo(self, ad: str) -> tuple[list[list[str]], list[int], list[str]]:
        """Veriden kurulan tablolar: (satırlar [başlık dahil], sütun genişlikleri, hizalama)."""
        return getattr(self, f"_tablo_{ad}")()

    def _hucre(self, et, sutun, b=2, std=True):
        o = self.oz
        if o is None or et not in o.index:
            return "[SONUÇ BEKLENİYOR]"
        r = o.loc[et]
        m = sayi(r[f"{sutun}_ort"], b)
        if bool(r.get("deterministik", False)):
            return f"{m} †"
        s = sayi(r[f"{sutun}_std"], b)
        return f"{m} ± {s if s is not None else '–'}" if std else m

    def _sure(self, et):
        o = self.oz
        if o is None or et not in o.index:
            return "[SONUÇ BEKLENİYOR]"
        if et == "Girdi":
            return "—"
        r = o.loc[et]
        return sayi(r.get("sure_ms_medyan", r["sure_ms_ort"]), 1)

    def _tablo_ana(self):
        ad = self.gorunen_ad
        bas = ["Yöntem", "PSNR (dB) ↑", "SSIM ↑", "Kazanç (dB) ↑", "Süre (ms/blok) ↓"]
        satirlar = [bas]
        for et in ("Girdi", "Wiener", "TV", "NLM", "G", "GC", "PG", "PGC", "Gercek"):
            o = self.oz
            kaz = ("[SONUÇ BEKLENİYOR]" if o is None or et not in o.index else
                   ("—" if et == "Girdi" else isaretli(o.loc[et, "kazanc_db"])))
            satirlar.append([ad(et), self._hucre(et, "psnr"), self._hucre(et, "ssim", 3), kaz, self._sure(et)])
        return satirlar, [2700, 1950, 1750, 1550, 1688], ["sol", "orta", "orta", "orta", "orta"]

    def _tablo_ablasyon(self):
        ad = self.gorunen_ad
        bas = ["Ablasyon", "Model", "PSNR (dB) ↑", "SSIM ↑", "Δ PSNR (dB)"]
        satirlar = [bas]
        for etiket, et, ref in (("Tam gürültü modeli", "PGC", None),
                                ("– uzamsal/kanal ilintisi", "PG", "PGC"),
                                ("– sinyale bağlı varyans", "GC", "PGC"),
                                ("– ikisi birden", "G", "PGC"),
                                ("Derinlik 17 → 8", "G_d8", "G"),
                                ("Derinlik 17 → 8", "Gercek_d8", "Gercek")):
            if ref is None:
                dcell = "—"
            else:
                d = self.fark(et, ref)
                dcell = "[SONUÇ BEKLENİYOR]" if d is None else f"{isaretli(d[0])} ± {sayi(d[1]) or '–'}"
            satirlar.append([etiket, ad(et), self._hucre(et, "psnr"), self._hucre(et, "ssim", 3), dcell])
        return satirlar, [2550, 2350, 1650, 1450, 1638], ["sol", "sol", "orta", "orta", "orta"]

    def _tablo_wilcoxon(self):
        ad = self.gorunen_ad
        bas = ["Karşılaştırma (A – B)", "Medyan fark (dB)", "A daha iyi", "$r$", "p (Holm)", "Anlamlı"]
        satirlar = [bas]
        w = self.wil
        if w is None:
            for a, b in self.analiz.CIFTLER:
                A, B = self.analiz.etiket_normalle(a), self.analiz.etiket_normalle(b)
                satirlar.append([f"{ad(A)} – {ad(B)}"] + ["[SONUÇ BEKLENİYOR]"] * 5)
        else:
            for _, r in w.iterrows():
                n = int(r["n"]) if np.isfinite(r["n"]) else 0
                gecerli = np.isfinite(r["p"])
                satirlar.append([f"{r['ad_A']} – {r['ad_B']}",
                                 isaretli(r["medyan_fark"]) if gecerli else "–",
                                 f"{int(r['A_daha_iyi'])}/{n}" if gecerli else "–",
                                 sayi(r["etki_r"]) if gecerli else "–",
                                 p_bicim(r["p_holm"]).replace("= ", ""),
                                 ("evet" if bool(r["anlamli"]) else "hayır") if gecerli else "–"])
        return satirlar, [3450, 1500, 1150, 900, 1400, 1238], ["sol"] + ["orta"] * 5

    def _tablo_dagilim(self):
        bas = ["Küme", "Sahne", "Çift"] + list(TELEFON) + list(ISIK) + ["ISO"]
        return ([bas] + self.dagilim, [1250, 1050, 650] + [610] * 5 + [560] * 3 + [1958],
                ["sol"] + ["orta"] * 11)

    def enkotu_satirlari(self, etiket: str, olcut: str) -> list[str] | None:
        e = self.enkotu
        if e is None:
            return None
        s = e[(e["etiket"] == etiket) & (e["olcut"] == olcut)]
        if s.empty:
            return None
        # aynı blokta karşılaştırma: DnCNN-Gerçek ve klasik temsilci TV (tohum ortalamalı PSNR)
        kars = {}
        if self.test_df is not None:
            t = self.test_df[self.test_df["etiket"].isin([k for k in ("Gercek", "TV") if k != etiket])]
            kars = t.groupby(["etiket", "goruntu", "blok"])["psnr"].mean().to_dict()
        satirlar = []
        for _, r in s.iterrows():
            ornek = int(self.meta.loc[r["goruntu"], "ornek"]) if r["goruntu"] in self.meta.index else r["goruntu"]
            ayni = [f"{self.gorunen_ad(k)} {sayi(kars[(k, r['goruntu'], int(r['blok']))])} dB"
                    for k in ("Gercek", "TV") if (k, r["goruntu"], int(r["blok"])) in kars]
            satirlar.append(
                f"Örnek {ornek} (sahne {int(r['sahne'])}, {TELEFON.get(r['telefon'], r['telefon'])}, "
                f"ISO {sayi(r['iso'], 0)}, {ISIK.get(r['parlaklik'], r['parlaklik'])} ışık), blok {int(r['blok'])}: "
                f"girdi {sayi(r['girdi_psnr'])} dB → {sayi(r['psnr'])} dB (kazanç {isaretli(r['kazanc'])} dB, "
                f"SSIM {sayi(r['ssim'], 3)})" + (f"; aynı blokta {', '.join(ayni)}." if ayni else "."))
        return satirlar


# ================================================================================= kaynakça
def kaynaklari_oku() -> dict[str, str]:
    """kaynaklar.md'deki '- ' girdileri → {anahtar: metin}. Anahtar: <!-- anahtar: x --> ya da soyad+yıl."""
    girdiler = {}
    for satir in KAYNAKLAR.read_text(encoding="utf-8").splitlines():
        if not satir.startswith("- "):
            continue
        m = re.search(r"<!--\s*anahtar:\s*(\w+)\s*-->", satir)
        metin = re.sub(r"<!--.*?-->", "", satir[2:]).strip()
        metin = re.sub(r"^✓(\([^)]*\))?\s*", "", metin)
        if m:
            anahtar = m.group(1)
        else:
            yazar = re.split(r",| and | et al\.", metin)[0]
            soyad = " ".join(t for t in yazar.split() if not t.endswith("."))
            soyad = unicodedata.normalize("NFKD", soyad).encode("ascii", "ignore").decode().lower()
            soyad = re.sub(r"[^a-z]", "", soyad)
            govde = metin.split("doi:")[0]
            yillar = [int(v) for v in re.findall(r"\b(1[89]\d\d|20\d\d)\b", govde) if int(v) <= 2026]
            anahtar = f"{soyad}{yillar[-1] if yillar else ''}"
        if anahtar in girdiler:
            raise ValueError(f"Yinelenen kaynak anahtarı: {anahtar}")
        girdiler[anahtar] = metin
    return girdiler


def kaynak_parcalari(metin: str) -> list[tuple[str, bool]]:
    """IEEE girdisini (metin, italik) parçalarına ayırır; düz tırnakları kıvrık yapar."""
    m = re.match(r'^(.*?)"(.+?),"\s*(.*)$', metin)
    if not m:
        return [(metin, False)]
    yazar, baslik, kalan = m.groups()
    bas = f"{yazar}“{baslik},” "
    if re.search(r"web page|repository", kalan):
        return [(bas + kalan, False)]
    on = ""
    if kalan.startswith("in "):
        on, kalan = "in ", kalan[3:]
    k = re.search(r",\s*(vol\.|no\.|pp\.|p\.\s|\d{4}\b|doi)", kalan)
    if not k:
        return [(bas + on, False), (kalan, True)]
    return [(bas + on, False), (kalan[:k.start()], True), (kalan[k.start():], False)]


# ================================================================================= XML yardımcıları
def E(etiket: str, **nitelik) -> OxmlElement:
    el = OxmlElement(etiket)
    for k, v in nitelik.items():
        el.set(qn("w:" + k), str(v))
    return el


def alt(ust, etiket: str, **nitelik):
    el = E(etiket, **nitelik)
    ust.append(el)
    return el


def kosu(metin: str, b=False, i=False, mat=False, kod=False, dikey=None, renk=None, boy=None,
         isaret=False, font=None):
    r = E("w:r")
    rpr = alt(r, "w:rPr")
    yazi = "Cambria Math" if mat else ("Consolas" if kod else font)
    if yazi:
        alt(rpr, "w:rFonts", ascii=yazi, hAnsi=yazi, cs=yazi)
    if b or isaret:
        alt(rpr, "w:b")
    if i:
        alt(rpr, "w:i")
    if isaret:
        renk = "C00000"
    if renk:
        alt(rpr, "w:color", val=renk)
    if boy:
        alt(rpr, "w:sz", val=boy)
        alt(rpr, "w:szCs", val=boy)
    if isaret:
        alt(rpr, "w:highlight", val="yellow")
    if dikey:
        alt(rpr, "w:vertAlign", val=dikey)
    t = alt(r, "w:t")
    t.text = metin
    t.set(XML_SPACE, "preserve")
    return r


def paragraf(kosular=(), stil=None, jc=None, onceki=None, sonraki=None, satir=None, kural=None,
             sonrakiyle=False, ind_sol=None, golge=None, sol_kenar=None):
    p = E("w:p")
    ppr = alt(p, "w:pPr")
    if stil:
        alt(ppr, "w:pStyle", val=stil)
    if sonrakiyle:
        alt(ppr, "w:keepNext")
    if sol_kenar:
        bdr = alt(ppr, "w:pBdr")
        alt(bdr, "w:left", val="single", sz=sol_kenar[1], space="6", color=sol_kenar[0])
    if golge:
        alt(ppr, "w:shd", val="clear", color="auto", fill=golge)
    if onceki is not None or sonraki is not None or satir is not None:
        sp = alt(ppr, "w:spacing")
        if onceki is not None:
            sp.set(qn("w:before"), str(onceki))
        if sonraki is not None:
            sp.set(qn("w:after"), str(sonraki))
        if satir is not None:
            sp.set(qn("w:line"), str(satir))
            sp.set(qn("w:lineRule"), kural or "auto")
    if ind_sol is not None:
        alt(ppr, "w:ind", left=ind_sol)
    if jc:
        alt(ppr, "w:jc", val=jc)
    for k in kosular:
        p.append(k)
    return p


def sayfa_sonu():
    p = E("w:p")
    r = alt(p, "w:r")
    alt(r, "w:br", type="page")
    return p


def tablo_xml(satirlar, genislikler, hizalama=None, boy=19, baslik_var=True, kenar=KENAR,
              hucre_isle=None):
    """Şablonun tablo biçimi: lacivert başlık satırı, zebra gövde, ince mavi-gri kenarlık."""
    tbl = E("w:tbl")
    tpr = alt(tbl, "w:tblPr")
    alt(tpr, "w:tblW", type="dxa", w=sum(genislikler))
    alt(tpr, "w:jc", val="center")
    br = alt(tpr, "w:tblBorders")
    for k in ("top", "left", "bottom", "right", "insideH", "insideV"):
        alt(br, f"w:{k}", val="single", sz="4", color=kenar)
    alt(tpr, "w:tblLayout", type="fixed")
    alt(tpr, "w:tblLook", firstColumn="1", firstRow="1", lastColumn="0", lastRow="0", noHBand="0",
        noVBand="1", val="04A0")
    grid = alt(tbl, "w:tblGrid")
    for g in genislikler:
        alt(grid, "w:gridCol", w=g)
    hizalama = hizalama or ["sol"] * len(genislikler)
    for si, satir in enumerate(satirlar):
        tr = alt(tbl, "w:tr")
        trpr = alt(tr, "w:trPr")
        alt(trpr, "w:cantSplit")
        baslik = baslik_var and si == 0
        if baslik:
            alt(trpr, "w:tblHeader")
        for ci, (hucre, g) in enumerate(zip(satir, genislikler)):
            tc = alt(tr, "w:tc")
            tcpr = alt(tc, "w:tcPr")
            alt(tcpr, "w:tcW", type="dxa", w=g)
            if baslik:
                alt(tcpr, "w:shd", val="clear", color="auto", fill=LACIVERT)
            elif baslik_var and si % 2 == 0:
                alt(tcpr, "w:shd", val="clear", color="auto", fill=ZEBRA)
            alt(tcpr, "w:vAlign", val="center")
            jc = "center" if baslik or hizalama[ci] == "orta" else None
            taban = {"b": True, "renk": "FFFFFF", "boy": boy} if baslik else {"boy": boy}
            tc.append(paragraf(hucre_isle(hucre, taban), jc=jc, sonraki=20, sonrakiyle=True))
    return tbl


# ================================================================================= markdown → blok
@dataclass
class Blok:
    tur: str
    metin: str = ""
    ek: object = None


def md_oku(yol: Path) -> list[Blok]:
    ham = re.sub(r"<!--.*?-->", "", yol.read_text(encoding="utf-8"), flags=re.S)
    satirlar = ham.splitlines()
    bloklar, para = [], []

    def bitir():
        if para:
            bloklar.append(Blok("p", " ".join(s.strip() for s in para)))
            para.clear()

    i = 0
    while i < len(satirlar):
        s = satirlar[i].rstrip()
        if not s.strip():
            bitir()
        elif s.startswith("## "):
            bitir(); bloklar.append(Blok("h2", s[3:].strip()))
        elif s.startswith("# "):
            bitir(); bloklar.append(Blok("h1", s[2:].strip()))
        elif s.startswith("- "):
            bitir(); bloklar.append(Blok("madde", s[2:].strip()))
        elif re.match(r"^\$\$.+\$\$\s*\(\d+\)\s*$", s):
            bitir()
            m = re.match(r"^\$\$(.+)\$\$\s*\((\d+)\)\s*$", s)
            bloklar.append(Blok("denklem", m.group(1).strip(), int(m.group(2))))
        elif s.startswith("::algoritma"):
            bitir()
            j = i + 1
            while not satirlar[j].startswith("::son"):
                j += 1
            bloklar.append(Blok("algoritma", ek=satirlar[i + 1:j]))
            i = j
        elif s.startswith("::tablo"):
            bitir()
            m = re.match(r"^::tablo\s+(\w+)\s*(\[[\d,\s]+\])?\s*\|\s*(.+)$", s)
            ad, gen, baslik = m.group(1), m.group(2), m.group(3).strip()
            satirlar_t = None
            j = i + 1
            while j < len(satirlar) and not satirlar[j].strip():
                j += 1
            if j < len(satirlar) and satirlar[j].startswith("|"):
                satirlar_t = []
                while not satirlar[j].startswith("::son"):
                    if satirlar[j].startswith("|"):
                        satirlar_t.append([h.strip() for h in satirlar[j].strip().strip("|").split(" | ")])
                    j += 1
                i = j
            genis = [int(v) for v in gen.strip("[]").split(",")] if gen else None
            bloklar.append(Blok("tablo", baslik, {"ad": ad, "genislik": genis, "satirlar": satirlar_t}))
        elif s.startswith("::sekil"):
            bitir()
            m = re.match(r"^::sekil\s+(\w+)\s*\|\s*(.+)$", s)
            bloklar.append(Blok("sekil", m.group(2).strip(), m.group(1)))
        elif s.startswith("::kod"):
            bitir()
            m = re.match(r"^::kod\s+(\S+?)(\[.+?\])?\s*\|\s*(.+)$", s)
            bloklar.append(Blok("kod", m.group(3).strip(), (m.group(1), m.group(2))))
        elif s.startswith("::enkotu"):
            bitir()
            _, et, olcut = s.split()
            bloklar.append(Blok("enkotu", ek=(et, olcut)))
        elif s.startswith("::sayfa"):
            bitir(); bloklar.append(Blok("sayfa"))
        else:
            para.append(s)
        i += 1
    bitir()
    return bloklar


# ================================================================================= Ek A: kod
def kod_cikar(belirtim: str, dilim: str | None) -> list[str]:
    """dosya:ad → fonksiyon/sınıf kaynağı (docstring'ler atılmış); dilim '[baş..son]' satır desenleri."""
    dosya, ad = belirtim.split(":")
    kaynak = (PROJE / dosya).read_text(encoding="utf-8")
    agac = ast.parse(kaynak)
    dugum = next(n for n in agac.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == ad)
    satirlar = kaynak.splitlines()
    bas = min([dugum.lineno] + [d.lineno for d in dugum.decorator_list])
    atla = set()
    for n in ast.walk(dugum):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body:
            ilk = n.body[0]
            if isinstance(ilk, ast.Expr) and isinstance(getattr(ilk, "value", None), ast.Constant) \
                    and isinstance(ilk.value.value, str):
                atla.update(range(ilk.lineno, ilk.end_lineno + 1))
    secili = [satirlar[k - 1] for k in range(bas, dugum.end_lineno + 1) if k not in atla]
    if dilim:
        bd, sd = dilim.strip("[]").split("..")
        i = next(k for k, s in enumerate(secili) if bd.strip() in s)
        j = next(k for k in range(i, len(secili)) if sd.strip() in secili[k])
        secili = secili[i:j + 1]
    return textwrap.dedent("\n".join(secili)).splitlines()


_CONSOLAS: set | None = None


def kod_parcala(satir: str) -> list[tuple[str, bool]]:
    """Kod satırını Consolas'ta glifi olan/olmayan parçalara böler (olmayanlar Cambria Math ile yazılır)."""
    global _CONSOLAS
    if _CONSOLAS is None:
        try:
            from fontTools.ttLib import TTFont
            _CONSOLAS = set(TTFont("/Applications/Microsoft Word.app/Contents/Resources/DFonts/Consola.ttf")
                            .getBestCmap())
        except Exception:  # noqa: BLE001 — yazı tipi yoksa bölme yapılmaz
            _CONSOLAS = set()
    if not _CONSOLAS:
        return [(satir, False)]
    parcalar: list[tuple[str, bool]] = []
    for c in satir:
        eksik = ord(c) not in _CONSOLAS and not c.isspace()
        if parcalar and parcalar[-1][1] == eksik:
            parcalar[-1] = (parcalar[-1][0] + c, eksik)
        else:
            parcalar.append((c, eksik))
    return parcalar


# ================================================================================= rapor yazıcı
class Yazici:
    def __init__(self, v: Veriler, onizleme: bool):
        self.v = v
        self.onizleme = onizleme
        self.doc = docx.Document(SABLON)
        self.govde = self.doc.element.body
        self.sect = self.govde[-1]
        self.kaynaklar = kaynaklari_oku()
        self.atif_no: dict[str, int] = {}
        self.sekil_no: dict[str, int] = {}
        self.tablo_no: dict[str, int] = {}
        self.sekil_atif: set[str] = set()
        self.tablo_atif: set[str] = set()
        self.yerlesen_sekil: set[str] = set()
        self.yerlesen_tablo: set[str] = set()
        self.denklem_sira = 0
        self.isaret_sayisi = 0
        self.isaretler: list[str] = []
        self.sekil_kaynaklari: dict[str, list[str]] = {}

    # ------------------------------------------------------------------ ekleme
    def ekle(self, el) -> None:
        self.sect.addprevious(el)

    # ------------------------------------------------------------------ satır içi
    def numara(self, tur: str, ad: str) -> int:
        sozluk = self.sekil_no if tur == "sekil" else self.tablo_no
        if ad not in sozluk:
            sozluk[ad] = len(sozluk) + 1
        return sozluk[ad]

    def ic(self, metin: str, taban: dict | None = None) -> list:
        """Satır içi md → w:r listesi."""
        taban = dict(taban or {})
        isaretler: list[str] = []

        def isaret(aciklama):
            isaretler.append(f"[SONUÇ BEKLENİYOR: {aciklama}]")
            return f"\x00{len(isaretler) - 1}\x00"

        def yuva(m):
            d = self.v.yuva(m.group(1))
            return isaret(d.aciklama) if isinstance(d, Eksik) else str(d)

        metin = re.sub(r"\{\{(\w+)\}\}", yuva, metin)
        metin = re.sub(r"\[\[BEKLENİYOR:\s*(.+?)\]\]", lambda m: isaret(m.group(1)), metin)

        def ref(m):
            tur, ad = m.group(1), m.group(2)
            (self.sekil_atif if tur == "sekil" else self.tablo_atif).add(ad)
            return f"{'Şekil' if tur == 'sekil' else 'Tablo'} {self.numara(tur, ad)}"

        metin = re.sub(r"\{(sekil|tablo):(\w+)\}", ref, metin)
        metin = re.sub(r"\[(@[^\]]+)\]", lambda m: self.atif(m.group(1)), metin)
        kosular = []
        desen = re.compile(r"(\x00\d+\x00|\[SONUÇ BEKLENİYOR\]|\*\*.+?\*\*|`[^`]+`|\$[^$]+\$|"
                           r"(?<![\w*])\*[^*\s][^*]*?\*(?![\w*]))")
        for parca in desen.split(metin):
            if not parca:
                continue
            if parca.startswith("\x00"):
                kosular.append(self._isaret_kosu(isaretler[int(parca.strip("\x00"))], taban))
            elif parca == "[SONUÇ BEKLENİYOR]":
                kosular.append(self._isaret_kosu(parca, taban))
            elif parca.startswith("**") and parca.endswith("**") and len(parca) > 4:
                kosular += self.ic_duz(parca[2:-2], {**taban, "b": True})
            elif parca.startswith("`") and parca.endswith("`"):
                kosular.append(kosu(parca[1:-1], kod=True, **{k: v for k, v in taban.items() if k != "b"}))
            elif parca.startswith("$") and parca.endswith("$") and len(parca) > 2:
                kosular += self.matematik(parca[1:-1], taban)
            elif parca.startswith("*") and parca.endswith("*") and len(parca) > 2:
                kosular += self.ic_duz(parca[1:-1], {**taban, "i": True})
            else:
                kosular.append(kosu(parca, **taban))
        return kosular

    def ic_duz(self, metin: str, taban: dict) -> list:
        """Kalın/italik içinde yalnızca $matematik$ çözülür."""
        out = []
        for parca in re.split(r"(\$[^$]+\$)", metin):
            if not parca:
                continue
            if parca.startswith("$") and parca.endswith("$") and len(parca) > 2:
                out += self.matematik(parca[1:-1], taban)
            else:
                out.append(kosu(parca, **taban))
        return out

    def _isaret_kosu(self, metin: str, taban: dict):
        self.isaret_sayisi += 1
        self.isaretler.append(metin)
        return kosu(metin, isaret=True, boy=taban.get("boy"))

    @staticmethod
    def matematik(s: str, taban: dict) -> list:
        """_{..} ^{..} _x ^x → alt/üst simge; Cambria Math."""
        taban = {k: v for k, v in taban.items() if k in ("b", "renk", "boy")}
        out, buf, i = [], "", 0

        def bosalt():
            nonlocal buf
            if buf:
                out.append(kosu(buf, mat=True, **taban))
                buf = ""
        while i < len(s):
            c = s[i]
            if c in "_^" and i + 1 < len(s):
                bosalt()
                if s[i + 1] == "{":
                    j = s.index("}", i + 2)
                    grup, i = s[i + 2:j], j + 1
                else:
                    j = i + 2
                    while j < len(s) and unicodedata.combining(s[j]):
                        j += 1
                    grup, i = s[i + 1:j], j
                out.append(kosu(grup, mat=True, dikey="subscript" if c == "_" else "superscript", **taban))
            else:
                buf += c
                i += 1
        bosalt()
        return out

    def atif(self, icerik: str) -> str:
        anahtarlar = [a.strip().lstrip("@") for a in icerik.split(";")]
        nolar = []
        for a in anahtarlar:
            if a not in self.kaynaklar:
                raise KeyError(f"kaynaklar.md'de olmayan atıf: {a}")
            if a not in self.atif_no:
                self.atif_no[a] = len(self.atif_no) + 1
            nolar.append(self.atif_no[a])
        nolar = sorted(set(nolar))
        gruplar, bas = [], 0
        for i in range(1, len(nolar) + 1):
            if i == len(nolar) or nolar[i] != nolar[i - 1] + 1:
                g = nolar[bas:i]
                gruplar.append(f"[{g[0]}]–[{g[-1]}]" if len(g) >= 3 else ", ".join(f"[{n}]" for n in g))
                bas = i
        return ", ".join(gruplar)

    # ------------------------------------------------------------------ bloklar
    def blok(self, b: Blok) -> None:
        tur = b.tur
        if tur == "h1":
            self.ekle(paragraf([kosu(b.metin)], stil="Heading1"))
        elif tur == "h2":
            self.ekle(paragraf([kosu(b.metin)], stil="Heading2"))
        elif tur == "p":
            self.ekle(paragraf(self.ic(b.metin), jc="both"))
        elif tur == "madde":
            self.ekle(paragraf(self.ic(b.metin), stil="ListBullet", jc="both"))
        elif tur == "denklem":
            self.denklem(b)
        elif tur == "algoritma":
            self.algoritma(b.ek)
        elif tur == "tablo":
            self.tablo(b)
        elif tur == "sekil":
            self.sekil(b.ek, b.metin)
        elif tur == "kod":
            self.kod(b)
        elif tur == "enkotu":
            satirlar = self.v.enkotu_satirlari(*b.ek)
            if satirlar is None:
                satirlar = ["[[BEKLENİYOR: en kötü beş blok (sonuclar/tablolar/en_kotu_ornekler.csv)]]"]
            for s in satirlar:
                self.ekle(paragraf(self.ic(s), stil="ListBullet", jc="both"))
        elif tur == "sayfa":
            self.ekle(sayfa_sonu())

    def denklem(self, b: Blok) -> None:
        self.denklem_sira += 1
        if b.ek != self.denklem_sira:
            raise ValueError(f"Denklem numarası sırası bozuk: ({b.ek}) beklenen ({self.denklem_sira})")
        kosular = []
        for k, satir in enumerate(b.metin.split(r"\\")):
            if k:
                r = E("w:r"); alt(r, "w:br"); kosular.append(r)
            kosular += self.matematik(satir.strip(), {"boy": 23})
        kosular.append(kosu(f"    ({b.ek})", renk=IKINCIL, boy=23))
        self.ekle(paragraf(kosular, jc="center", onceki=60, sonraki=100))

    def algoritma(self, satirlar: list[str]) -> None:
        tbl = E("w:tbl")
        tpr = alt(tbl, "w:tblPr")
        alt(tpr, "w:tblW", type="dxa", w=GENISLIK)
        alt(tpr, "w:jc", val="center")
        alt(tpr, "w:tblLook", firstColumn="1", firstRow="1", lastColumn="0", lastRow="0", noHBand="0",
            noVBand="1", val="04A0")
        br = alt(tpr, "w:tblBorders")
        for k in ("top", "bottom", "right", "insideH", "insideV"):
            alt(br, f"w:{k}", val="single", sz="4", color=KUTU_KENAR)
        alt(br, "w:left", val="single", sz="24", color=LACIVERT)
        # şemadaki sıra: top, left, bottom, right, insideH, insideV
        sol = br.find(qn("w:left")); br.remove(sol); br.insert(1, sol)
        grid = alt(tbl, "w:tblGrid")
        alt(grid, "w:gridCol", w=GENISLIK)
        tr = alt(tbl, "w:tr")
        alt(alt(tr, "w:trPr"), "w:cantSplit")
        tc = alt(tr, "w:tc")
        tcpr = alt(tc, "w:tcPr")
        alt(tcpr, "w:tcW", type="dxa", w=GENISLIK)
        alt(tcpr, "w:shd", val="clear", color="auto", fill=ZEBRA)
        satirlar = [s for s in satirlar if s.strip()]
        tc.append(paragraf(self.ic(satirlar[0], {"b": True, "renk": LACIVERT, "boy": 20}), sonrakiyle=True))
        for i, s in enumerate(satirlar[1:], 2):
            # son satırda keepNext yok: kutu (tek satır, cantSplit) sonraki şekle zincirlenip boşluk bırakmasın
            tc.append(paragraf(self.ic(s, {"boy": 20}), sonraki=40, sonrakiyle=i < len(satirlar)))
        self.ekle(tbl)
        self.ekle(paragraf(sonraki=0, satir=120, kural="exact"))  # tablo ile şekil arasında 6 pt ayraç

    def tablo(self, b: Blok) -> None:
        ad = b.ek["ad"]
        no = self.numara("tablo", ad)
        self.yerlesen_tablo.add(ad)
        if b.ek["satirlar"] is not None:
            satirlar = b.ek["satirlar"]
            gen = b.ek["genislik"] or [GENISLIK // len(satirlar[0])] * len(satirlar[0])
            hiz = ["sol"] * len(gen)
        else:
            satirlar, gen, hiz = self.v.tablo(ad)
        self.ekle(tablo_xml(satirlar, gen, hiz, hucre_isle=self.ic))
        self.ekle(paragraf(sonrakiyle=True, sonraki=0))
        self.ekle(paragraf(self.ic(f"Tablo {no}: {b.metin}", {"renk": IKINCIL, "boy": 19}), jc="center",
                           sonraki=160))

    def sekil_dosyalari(self, ad: str) -> list[Path | None]:
        """Her alt şekil için dosya: önce sonuclar/sekiller, yoksa (parametre şekilleri) önizleme."""
        tanim = SEKILLER[ad]
        dosyalar = []
        for onek in tanim["onek"]:
            bulunan = sorted((SONUC / "sekiller").glob(f"{onek}_*.png"))
            if bulunan:
                dosyalar.append(bulunan[0])
                continue
            onz = sorted(ONIZLEME.glob(f"{onek}_*.png"))
            dosyalar.append(onz[0] if onz else None)
        return dosyalar

    def sekil(self, ad: str, baslik: str) -> None:
        no = self.numara("sekil", ad)
        self.yerlesen_sekil.add(ad)
        tanim = SEKILLER[ad]
        dosyalar = self.sekil_dosyalari(ad)
        self.sekil_kaynaklari[ad] = [str(d.relative_to(PROJE)) if d else "YOK" for d in dosyalar]
        for k, (d, cm, oran) in enumerate(zip(dosyalar, tanim["cm"], tanim["oran"])):
            if d is not None and d.exists():
                p = paragraf(jc="center", sonrakiyle=True, sonraki=40, onceki=80 if k == 0 else 0, satir=240)
                inline = self.doc.part.new_pic_inline(str(d), width=Cm(cm))
                r = alt(p, "w:r")
                alt(r, "w:drawing").append(inline)
                self.ekle(p)
            else:
                yer = f"sonuclar/sekiller/{tanim['onek'][k]}_*.png"
                self.ekle(self.sekil_yer_tutucu(no, yer, cm, oran))
        self.ekle(paragraf(self.ic(f"Şekil {no}: {baslik}", {"renk": IKINCIL, "boy": 19}), jc="center",
                           sonraki=160))

    def sekil_yer_tutucu(self, no: int, yer: str, cm: float, oran: float):
        g = int(cm / 2.54 * 1440)
        h = int(g * oran)
        tbl = tablo_xml([[f"[[BEKLENİYOR: Şekil {no} — {yer}]]"]], [g], ["orta"], baslik_var=False,
                        kenar="A6A6A6", hucre_isle=self.ic)
        tr = tbl.find(qn("w:tr"))
        alt(tr.find(qn("w:trPr")), "w:trHeight", val=h, hRule="exact")
        return tbl

    def kod(self, b: Blok) -> None:
        (belirtim, dilim), baslik = b.ek, b.metin
        satirlar = kod_cikar(belirtim, dilim)
        self.kod_satir_sayisi = getattr(self, "kod_satir_sayisi", 0) + len(satirlar)
        self.ekle(paragraf(self.ic(baslik, {"b": True, "renk": LACIVERT, "boy": 19}), sonrakiyle=True,
                           onceki=100, sonraki=30))
        for k, s in enumerate(satirlar):
            kosular = [kosu(parca, kod=not eksik, mat=eksik, boy=15) for parca, eksik in kod_parcala(s or " ")]
            self.ekle(paragraf(kosular, sonraki=0, satir=170, kural="exact",
                               golge=ZEBRA, sol_kenar=(LACIVERT, 12), sonrakiyle=k < 2))

    def kaynakca(self) -> None:
        self.ekle(paragraf([kosu("Kaynakça")], stil="Heading1"))
        for anahtar, no in sorted(self.atif_no.items(), key=lambda kv: kv[1]):
            kos = [kosu(f"[{no}] ", boy=20)]
            for metin, italik in kaynak_parcalari(self.kaynaklar[anahtar]):
                kos.append(kosu(metin, i=italik, boy=20))
            self.ekle(paragraf(kos, sonraki=60, ind_sol=None))

    # ------------------------------------------------------------------ kapak
    def kapak(self) -> None:
        el = list(self.govde)

        def metni_degistir(p, beklenen, yeni):
            metin = "".join(t.text or "" for t in p.iter(qn("w:t")))
            if not metin.startswith(beklenen):
                raise RuntimeError(f"Şablon beklenenden farklı: '{metin[:40]}'")
            rler = p.findall(qn("w:r"))
            ts = rler[0].findall(qn("w:t"))
            ts[0].text = yeni
            ts[0].set(XML_SPACE, "preserve")
            for t in ts[1:]:
                rler[0].remove(t)
            for r in rler[1:]:
                p.remove(r)

        metni_degistir(el[8], "[PROJE BAŞLIĞI", BASLIK)
        metni_degistir(el[13], "Teslim tarihi:", f"Teslim tarihi: {TESLIM}")
        metni_degistir(el[14], "Notebook / kod deposu", f"Notebook / kod deposu bağlantısı: {DEPO}")
        tbl = el[10]
        satirlar = tbl.findall(qn("w:tr"))
        for tr, kisi in zip(satirlar[1:], EKIP):
            for tc, deger in zip(tr.findall(qn("w:tc")), kisi):
                p = tc.find(qn("w:p"))
                metni_degistir(p, "[", deger)
        # şablonun yönerge gövdesini sil (Özet başlığından sectPr'a kadar)
        if "".join(t.text or "" for t in el[16].iter(qn("w:t"))) != "Özet":
            raise RuntimeError("Şablonda 16. öğe 'Özet' başlığı değil")
        for e in el[16:-1]:
            self.govde.remove(e)

    # ------------------------------------------------------------------ ana akış
    def yaz(self) -> Path:
        self.parametre_sekilleri()
        self.kapak()
        for ad in BOLUMLER:
            if ad == "#KAYNAKCA":
                self.kaynakca()
                continue
            for b in md_oku(METIN / ad):
                self.blok(b)
        self.denetle()
        cp = self.doc.core_properties
        cp.author, cp.title = YAZARLAR, BASLIK
        cp.subject = "BİL458 Bilgisayarlı Görme — Dönem Projesi Raporu"
        cp.keywords = "gürültü giderme; gerçek kamera gürültüsü; Poisson–Gauss; uzamsal ilintili gürültü; DnCNN"
        cp.comments, cp.category, cp.last_modified_by = "", "", YAZARLAR.split(";")[0]
        cp.revision = 1
        simdi = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, microsecond=0)
        cp.created = cp.modified = simdi
        CIKTI.mkdir(parents=True, exist_ok=True)
        self.doc.save(CIKTI_DOCX)
        return CIKTI_DOCX

    def parametre_sekilleri(self) -> None:
        """sonuclar/sekiller'de yoksa yalnız parametrelere dayanan şekilleri (1, 2, 3) önizleme olarak çizer."""
        if not self.onizleme:
            return
        ONIZLEME.mkdir(parents=True, exist_ok=True)
        eksik = [o for o in ("sekil01", "sekil02", "sekil03")
                 if not list((SONUC / "sekiller").glob(f"{o}_*.png"))]
        if not eksik:
            return
        spec = importlib.util.spec_from_file_location("sekiller06", PROJE / "betikler" / "06_sekiller.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        from gurultu import cizim
        from gurultu.gurultu_modeli import parametreleri_yukle
        p = parametreleri_yukle(VERI / "gurultu_parametreleri.json")
        if "sekil01" in eksik:
            cizim.sekil_akis_diyagrami(ONIZLEME)
        if "sekil02" in eksik:
            mod.sekil2(p, self.v.meta, ONIZLEME)
        if "sekil03" in eksik:
            mod.sekil3(p, ONIZLEME)

    # ------------------------------------------------------------------ denetim
    def denetle(self) -> None:
        u = self.v.uyarilar
        for ad, no in self.sekil_no.items():
            if BEKLENEN_SEKIL.get(ad) != no:
                u.append(f"Şekil numarası: '{ad}' = {no}, beklenen {BEKLENEN_SEKIL.get(ad)}")
        for ad, no in self.tablo_no.items():
            if BEKLENEN_TABLO.get(ad) != no:
                u.append(f"Tablo numarası: '{ad}' = {no}, beklenen {BEKLENEN_TABLO.get(ad)}")
        for ad in self.yerlesen_sekil - self.sekil_atif:
            u.append(f"Şekil '{ad}' metinde anılmıyor")
        for ad in self.sekil_atif - self.yerlesen_sekil:
            u.append(f"Şekil '{ad}' anılıyor ama yerleştirilmemiş")
        for ad in self.yerlesen_tablo - self.tablo_atif:
            u.append(f"Tablo '{ad}' metinde anılmıyor")
        for ad in self.tablo_atif - self.yerlesen_tablo:
            u.append(f"Tablo '{ad}' anılıyor ama yerleştirilmemiş")
        if self.denklem_sira != 12:
            u.append(f"Denklem sayısı {self.denklem_sira} (beklenen 12)")
        kullanilmayan = set(self.v.y) - self.v.kullanilan
        if kullanilmayan:
            u.append(f"Kullanılmayan yuvalar (bilgi): {sorted(kullanilmayan)}")


# ================================================================================= artık taraması
def artik_tara(yol: Path) -> dict:
    """Üretilen belgede şablon artığı ve işaret sayımı."""
    d = docx.Document(yol)
    metinler = []
    for p in d.element.body.iter(qn("w:p")):
        metinler.append("".join(t.text or "" for t in p.iter(qn("w:t"))))
    tum = "\n".join(metinler)
    desenler = ["[Yönerge]", "Yönerge", "[Ad SOYAD]", "[…]", "GG.AA", "[PROJE BAŞLIĞI", "Dice", "U-Net",
                "Ronneberger", "Otsu", "CLAHE", "0,xx", "[Katkı", "[ör.", "[problem]", "[Yöntem]",
                "[veri seti]", "[3–5 terim", "Classroom’a yüklenen"]
    artik = {d_: tum.count(d_) for d_ in desenler if d_ in tum}
    isaret = len(re.findall(r"\[SONUÇ BEKLENİYOR", tum))
    ozet = re.search(r"\nÖzet\n(.+?)\n", tum)
    return {"sablon_artigi": artik, "isaret": isaret,
            "ozet_kelime": len(ozet.group(1).split()) if ozet else None}


def glif_denetle(yol: Path) -> list[str]:
    """Calibri / Cambria Math / Consolas'ta bulunmayan karakterler (Word paketindeki yazı tipleri)."""
    try:
        from fontTools.ttLib import TTCollection, TTFont
    except ImportError:
        return ["fontTools yok, glif denetimi atlandı"]
    kok = Path("/Applications/Microsoft Word.app/Contents/Resources/DFonts")
    if not kok.exists():
        return ["Word yazı tipleri bulunamadı, glif denetimi atlandı"]
    cmap = {}
    cmap["Calibri"] = set(TTFont(kok / "Calibri.ttf").getBestCmap())
    cmap["Consolas"] = set(TTFont(kok / "Consola.ttf").getBestCmap())
    for f in TTCollection(kok / "Cambria.ttc").fonts:
        if "Math" in f["name"].getDebugName(1):
            cmap["Cambria Math"] = set(f.getBestCmap())
    d = docx.Document(yol)
    eksik = {}
    for r in d.element.body.iter(qn("w:r")):
        rf = r.find(qn("w:rPr") + "/" + qn("w:rFonts"))
        yazi = rf.get(qn("w:ascii")) if rf is not None else "Calibri"
        if yazi not in cmap:
            yazi = "Calibri"
        for t in r.iter(qn("w:t")):
            for c in t.text or "":
                if ord(c) not in cmap[yazi] and not c.isspace():
                    eksik.setdefault(yazi, set()).add(c)
    return [f"{y}: {''.join(sorted(k))} ({', '.join(f'U+{ord(c):04X}' for c in sorted(k))})"
            for y, k in eksik.items()]


# ================================================================================= ana
def main() -> int:
    ap = argparse.ArgumentParser(description="BİL458 proje raporunu şablondan üretir")
    ap.add_argument("--testsiz", action="store_true", help="birim testlerini çalıştırma")
    ap.add_argument("--onizleme-yok", action="store_true",
                    help="sonuclar/sekiller'de olmayan parametre şekillerini (1–3) önizleme olarak çizme")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    v = Veriler(test_calistir=not a.testsiz)
    y = Yazici(v, onizleme=not a.onizleme_yok)
    yol = y.yaz()
    tarama = artik_tara(yol)
    print(f"Yazıldı: {yol}")
    print(f"Atıf: {len(y.atif_no)} kaynak; şekil: {dict(sorted(y.sekil_no.items(), key=lambda kv: kv[1]))}; "
          f"tablo: {dict(sorted(y.tablo_no.items(), key=lambda kv: kv[1]))}; denklem: {y.denklem_sira}")
    print(f"Şekil dosyaları: {y.sekil_kaynaklari}")
    print(f"Ek A kod satırı: {getattr(y, 'kod_satir_sayisi', 0)}")
    print(f"Birim testleri: {getattr(v, 'test_ozeti', 'çalıştırılmadı')}")
    print(f"[SONUÇ BEKLENİYOR] işareti: {tarama['isaret']}")
    for m in sorted(set(y.isaretler)):
        print(f"   - {m}")
    print(f"Şablon artığı: {tarama['sablon_artigi'] or 'yok'}")
    if tarama["ozet_kelime"]:
        print(f"Özet kelime sayısı: {tarama['ozet_kelime']}")
    for g in glif_denetle(yol):
        print(f"UYARI (glif): {g}")
    for m in v.uyarilar:
        print(f"UYARI: {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

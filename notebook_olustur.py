"""BIL458_Proje_Notebook.ipynb üretici.

Notebook elle yazılmaz; bu betik hocanın şablonundaki başlıkları ve sırasını (0–10) koruyarak hücreleri kurar.
Yöntemin kodu (Denklem 1–12) hücrelere `gurultu/` modüllerinden ve `demo_app.py`'den, dosyadaki hâliyle
(AST ile bulunan satır aralıkları) kopyalanır. Notebook çalışırken her gömülü tanımın kaynağını deneylerde
kullanılan modüldekiyle karşılaştırır (`modulle_ayni`, assert). Modül değişip notebook yeniden üretilmezse
bu doğrulama hata verir; yani notebook'taki kod ile deney kodu ayrışamaz.

Kullanım (proje/ klasöründen):
    python notebook_olustur.py          # BIL458_Proje_Notebook.ipynb'yi çıktısız yazar
    jupyter nbconvert --to notebook --execute --inplace BIL458_Proje_Notebook.ipynb
"""
from __future__ import annotations

import ast
import pprint
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "BIL458_Proje_Notebook.ipynb"


# --------------------------------------------------------------------------- kaynak kopyalama
def _tanim_araliklari(dosya: Path) -> dict[str, tuple[int, int]]:
    """Dosyadaki üst düzey tanımların adı → (ilk, son) satır (1 tabanlı; dekoratörler ve hemen üstündeki
    yorum satırları dahil). Fonksiyon, sınıf, atama ve atama içeren try blokları desteklenir."""
    metin = dosya.read_text(encoding="utf-8")
    satirlar = metin.splitlines()
    araliklar: dict[str, tuple[int, int]] = {}
    for dugum in ast.parse(metin).body:
        bas = min([dugum.lineno] + [d.lineno for d in getattr(dugum, "decorator_list", [])])
        while bas > 1 and satirlar[bas - 2].lstrip().startswith("#"):  # hemen üstteki yorum bloğu
            bas -= 1
        adlar: list[str] = []
        if isinstance(dugum, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            adlar = [dugum.name]
        elif isinstance(dugum, (ast.Assign, ast.AnnAssign, ast.Try)):
            for alt in ast.walk(dugum):
                hedefler = alt.targets if isinstance(alt, ast.Assign) else (
                    [alt.target] if isinstance(alt, ast.AnnAssign) else [])
                adlar += [h.id for h in hedefler if isinstance(h, ast.Name)]
        for ad in adlar:
            araliklar.setdefault(ad, (bas, dugum.end_lineno))
    return araliklar


def kaynak(dosya: str, adlar: list[str], denklem: dict[str, str] | None = None) -> str:
    """`dosya` (proje köküne göre) içindeki tanımların kaynak metni, verilen sırayla.

    denklem: {ad: açıklama} → tanımın üstüne '# açıklama' satırı eklenir (rapordaki denklem numarası).
    Yorum satırı inspect.getsource'un döndürdüğü metne girmez; modül–notebook karşılaştırmasını etkilemez.
    """
    yol = KOK / dosya
    satirlar = yol.read_text(encoding="utf-8").splitlines()
    araliklar = _tanim_araliklari(yol)
    parcalar, gorulen = [], set()
    for ad in adlar:
        if ad not in araliklar:
            raise KeyError(f"{dosya}: '{ad}' bulunamadı")
        aralik = araliklar[ad]
        if aralik in gorulen:          # aynı try bloğu birden çok ad tanımlayabilir
            continue
        gorulen.add(aralik)
        bas, son = aralik
        govde = satirlar[bas - 1:son]
        if denklem and ad in denklem:      # denklem yorumu, tanımın (dekoratörün) hemen üstüne
            i = next(j for j, s in enumerate(govde) if not s.lstrip().startswith("#"))
            govde = govde[:i] + [f"# {denklem[ad]}"] + govde[i:]
        parcalar.append("\n".join(govde))
    # PEP 8 düzeni: fonksiyon/sınıf tanımlarının önünde ve ardında iki boş satır, sabitler arka arkaya
    metin = ""
    for parca in parcalar:
        tanim = any(s.startswith(("def ", "class ", "@")) for s in parca.splitlines())
        metin += ("\n\n\n" if metin and tanim else ("\n" if metin else "")) + parca
        if tanim:
            metin += "\n"
    return metin.rstrip() + "\n"


def gomulu(baslik: str, ithal: str, gruplar: list[tuple[str, str, list[str], dict[str, str]]], son: str = "") -> str:
    """Gömülü kod hücresi: başlık yorumu + içe aktarmalar + kaynaklar + modulle_ayni doğrulaması.

    gruplar: [(dosya, modül değişkeni, adlar, denklem yorumları)].
    """
    parcalar = [f"# {baslik}", "# Bu hücredeki tanımlar notebook_olustur.py ile aşağıdaki dosyalardan aynen kopyalandı:",
                "#   " + ", ".join(sorted({g[0] for g in gruplar})) + "; hücre sonundaki modulle_ayni bunu doğrular.",
                ithal.strip(), ""]
    for dosya, _, adlar, denklem in gruplar:
        parcalar.append("\n" + kaynak(dosya, adlar, denklem))
    parcalar.append("")
    parcalar.append("# Doğrulama: yukarıdaki tanımlar deneylerde kullanılan modüldekilerle birebir aynı")
    for _, modul, adlar, _ in gruplar:
        parcalar.append(f"modulle_ayni({modul}, " + pprint.pformat(adlar, width=110, compact=True) + ")")
    if son:
        parcalar.append(son.strip())
    return "\n".join(parcalar).replace("\n\n\n\n", "\n\n\n").strip() + "\n"


# --------------------------------------------------------------------------- hücreler
H: list = []


def md(metin: str) -> None:
    H.append(new_markdown_cell(metin.strip("\n")))


def kod(metin: str) -> None:
    H.append(new_code_cell(metin.strip("\n")))


# =============================================================================== Başlık
md(r'''
# BİL458 Bilgisayarlı Görme — Dönem Projesi
**Proje başlığı:** Sentetikten Gerçeğe Gürültü Giderme: Gürültü Modelinin Gerçek Telefon Görüntülerinde Başarıma Etkisi
**Ekip:** Murat Emre Abatay (23120205068), Ahmet Hamza Yavuz (23120205059)
**Dersi veren:** Doç. Dr. Murat GEZER
**Kod deposu:** https://github.com/muratemreabatay/bil458-gurultu-giderme
**Yapay zekâ kullanımı:** Kod, analiz, rapor ve sunumun hazırlanmasında Claude (Anthropic) kullanılmıştır; ayrıntılar raporun 6. bölümünde.

> Teslimden önce: *Kernel → Restart & Run All* ile baştan sona hatasız çalıştığını doğrulayın. Bu notebook HIZLI kipte
> (varsayılan) yaklaşık 3–5 dakikada, yalnız CPU ile baştan sona çalışır; son hücre toplam süreyi ve ortamı yazdırır.

**Araştırma sorusu.** Yapay gürültüyle eğitilen bir gürültü giderici gerçek akıllı telefon gürültüsünde neden başarısız olur ve
bu açığın ne kadarı gürültü modeliyle kapanır? Aynı DnCNN, aynı temiz yamalarla, yalnız eğitimdeki gürültü farklı olacak biçimde
beş koşulda eğitilir: **G** (Gauss), **GC** (Gauss + ilişkili), **PG** (Poisson-Gauss), **PGC** (Poisson-Gauss + ilişkili) ve
**Gerçek** (SIDD gerçek çiftleri). Klasik Wiener, TV ve NLM temel çizgidir. **Hipotez:** Gauss ile eğitilen model gerçek gürültüde
NLM'nin bile gerisinde kalır; gürültü modeline sinyal bağımlılığı ve uzamsal ilişki eklendikçe başarım gerçek veriyle eğitilen
modele yaklaşır.

**Nasıl çalıştırılır.** Proje klasöründe (`proje/`) Jupyter'i açıp *Restart & Run All* yeterlidir. İlk kod hücresindeki `HIZLI`
bayrağı kipi seçer: `True` hazır veriyi, eğitilmiş 21 modeli ve değerlendirme çıktılarını kullanır; `False` (TAM kip) eksik olan her
şeyi baştan üretir (veri indirme, 21 eğitim, değerlendirme; ≈ 14 saat, GPU önerilir). Komut satırından:
`jupyter nbconvert --to notebook --execute --inplace BIL458_Proje_Notebook.ipynb`.
''')

# =============================================================================== 0
md(r'''
## 0. Ortam ve tekrar üretilebilirlik
* **Kip:** `HIZLI = True` (varsayılan) ya da `False` (TAM). Ortam değişkeni `BIL458_KIP=TAM` da TAM kipi seçer.
* **Tohum:** `SEED = 0`; Python, NumPy ve PyTorch üreteçleri sabitlenir. Her DnCNN eğitimi kendi tohumunu (0, 1, 2) `egit()` içinde
  ayrıca sabitler; aynı tohumda beş koşul aynı başlangıç ağırlıklarını ve aynı yama/artırma sırasını görür, yalnız gürültü değişir.
  Klasik yöntemler deterministiktir.
* **Cihaz:** HIZLI kipte bütün hesap CPU'da yapılır (sonuçlar GPU'suz bir makinede de aynı çıkar). TAM kip eğitim ve değerlendirme
  için varsa GPU (Apple MPS ya da CUDA) kullanır. `BIL458_CIHAZ=cpu|mps|cuda` ile değiştirilebilir.
* **Kod–notebook eşliği:** Yöntemin kodu `gurultu/` paketindedir ve deneyler (betikler) bu paketi çağırır. Notebook'taki yöntem
  hücreleri bu modüllerden `notebook_olustur.py` ile aynen kopyalanmıştır; her hücrenin sonundaki `modulle_ayni(...)` çağrısı,
  hücrede tanımlanan her fonksiyon/sınıfın kaynak metninin modüldekiyle birebir aynı olduğunu `assert` ile doğrular.
''')

kod(r'''
HIZLI = True   # True: HIZLI kip (hazır veri, model ve sonuçlar). False: TAM kip (eksik her şey baştan üretilir).

# HIZLI (≈ 3–5 dk, yalnız CPU): veri/islenmis/ verisi, sonuclar/modeller/ altındaki 21 model ve sonuclar/ altındaki
#   değerlendirme çıktıları okunur. Sonuçların bir kısmı notebook koduyla yeniden hesaplanıp kayıtlı değerlerle aynı
#   olduğu assert ile gösterilir; eğitim döngüsü kısa bir CPU eğitimiyle (100 adım) çalıştırılır.
# TAM (≈ 14 saat, GPU önerilir): veri yoksa indirilir (betikler/01_veri_hazirla.py), eksik gürültü parametreleri ve
#   klasik yöntem ayarı hesaplanır, eksik DnCNN modelleri eğitilir (21 × 8000 adım), test değerlendirmesi yapılır.
#   Var olan model ve sonuç dosyaları yeniden üretilmez.

import ast
import datetime as _dt
import importlib.util
import inspect
import io
import json
import linecache
import math
import os
import platform
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
import scipy
import skimage
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import Image as IPyGoruntu
from IPython.display import Markdown, display

if os.environ.get("BIL458_KIP", "").upper() == "TAM":
    HIZLI = False
NOTEBOOK_BASLANGIC = time.perf_counter()

# Proje kökü: bu notebook'un bulunduğu proje/ klasörü (gurultu/ paketini içerir)
for _aday in [Path.cwd(), *Path.cwd().parents]:
    if (_aday / "gurultu" / "model.py").exists():
        KOK = _aday
        break
else:
    raise RuntimeError("Proje kökü bulunamadı: notebook'u proje/ klasöründen (gurultu/ paketinin yanından) açın.")
os.chdir(KOK)
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

# Sonuç klasörleri (BIL458_SONUC ile başka bir klasör gösterilebilir; varsayılan proje/sonuclar)
SONUC_KLASORU = Path(os.environ.get("BIL458_SONUC", KOK / "sonuclar"))
MODEL_KLASORU = SONUC_KLASORU / "modeller"
LOG_KLASORU = SONUC_KLASORU / "loglar"
TABLO_KLASORU = SONUC_KLASORU / "tablolar"
NB_SEKIL = SONUC_KLASORU / "notebook_sekilleri"   # bu notebook'un ürettiği şekiller

SEED = 0
def set_seed(s):
    """Python, NumPy ve PyTorch (CPU ve GPU) rastgele sayı üreteçlerini sabitler."""
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s)   # torch 2.x: CPU, CUDA ve MPS üreteçlerinin hepsini tohumlar
set_seed(SEED)

from gurultu.analiz import cihaz_sec
CIHAZ = os.environ.get("BIL458_CIHAZ") or ("cpu" if HIZLI else cihaz_sec())

print(f"Kip: {'HIZLI' if HIZLI else 'TAM'}  |  hesap cihazı: {CIHAZ}  |  SEED = {SEED}  |  proje kökü: {KOK.name}/")
print(f"Python {platform.python_version()}  |  {platform.platform()}  |  {os.cpu_count()} çekirdek, "
      f"torch {torch.get_num_threads()} iş parçacığı")
print(f"GPU: MPS {'var' if torch.backends.mps.is_available() else 'yok'}, "
      f"CUDA {'var' if torch.cuda.is_available() else 'yok'}")
SURUMLER = {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-image": skimage.__version__,
            "opencv": cv2.__version__, "torch": torch.__version__, "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__, "pillow": PIL.__version__}
print("Paketler: " + ", ".join(f"{k} {v}" for k, v in SURUMLER.items()))
''')

kod(r'''
# --- Yardımcılar: kod eşliği denetimi, tablo ve şekil gösterimi, eksik girdi mesajı ---------------------------------

def tanim_kaynagi(nesne) -> str:
    """Fonksiyonun ya da sınıfın kaynak metni (dekoratörler dahil).

    Notebook hücresinde tanımlı sınıflarda inspect.getsource (Python 3.11) çalışmadığı için sınıfın kaynağı,
    yöntemlerinin derlendiği dosyadan (hücre metni, linecache) AST ile bulunur.
    """
    nesne = inspect.unwrap(nesne)
    if inspect.isclass(nesne):
        yontem = next(v for v in vars(nesne).values() if inspect.isfunction(v))
        satirlar = linecache.getlines(yontem.__code__.co_filename)
        for d in ast.walk(ast.parse("".join(satirlar))):
            if isinstance(d, ast.ClassDef) and d.name == nesne.__name__:
                bas = min([d.lineno] + [x.lineno for x in d.decorator_list])
                return "".join(satirlar[bas - 1:d.end_lineno])
        raise LookupError(f"{nesne.__name__} sınıfının kaynağı bulunamadı")
    return inspect.getsource(nesne)


def _esit(a, b) -> bool:
    """Sabitlerin (sayı, dizi, sözlük, liste) değer eşitliği; fonksiyon değerlerinde kaynak metin eşitliği."""
    if inspect.isfunction(a) and inspect.isfunction(b):
        return tanim_kaynagi(a) == tanim_kaynagi(b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_esit(a[k], b[k]) for k in a)
    return a == b


def modulle_ayni(modul, adlar) -> None:
    """Notebook'ta tanımlanan `adlar`ın deneylerde kullanılan modüldeki tanımlarla birebir aynı olduğunu doğrular.

    Fonksiyon ve sınıflarda kaynak metinleri, sabitlerde değerleri karşılaştırılır. Tanımın modülden içe aktarılmış
    değil, gerçekten bu notebook'ta tanımlanmış olduğu da denetlenir.
    """
    g = globals()
    for ad in adlar:
        nb, md = g[ad], getattr(modul, ad)
        if inspect.isclass(md) or inspect.isfunction(inspect.unwrap(md)):
            assert nb is not md, f"{ad} modülden içe aktarılmış; notebook hücresinde tanımlanmalı"
            assert tanim_kaynagi(nb) == tanim_kaynagi(md), f"{ad}: notebook kodu {modul.__name__} ile aynı değil"
        else:
            assert _esit(nb, md), f"{ad}: sabit değeri {modul.__name__} ile aynı değil"
    print(f"Doğrulandı: {len(adlar)} tanım {Path(modul.__file__).relative_to(KOK)} ile birebir aynı.")


def goreli(yol) -> str:
    """Yolu proje köküne göre yazar (proje dışındaysa olduğu gibi)."""
    yol = Path(yol)
    return str(yol.relative_to(KOK)) if yol.is_relative_to(KOK) else str(yol)


def eksik(ne: str, cozum: str) -> None:
    """Eksik bir girdiyi açık bir mesajla bildirir; ilgili adım atlanır, notebook devam eder."""
    print(f"EKSİK: {ne}\n  Ne yapılmalı: {cozum}")


def tr(x, basamak: int = 2) -> str:
    """Sayıyı Türkçe ondalık virgülle yazar; NaN → '–'."""
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "–"
    metin = f"{x:.{basamak}f}"
    if float(metin) == 0:
        metin = f"{0:.{basamak}f}"
    return metin.replace(".", ",").replace("-", "−")


def md_tablo(df: pd.DataFrame, basamak: int | dict = 2, indeks: bool = True) -> None:
    """DataFrame'i ondalık virgüllü bir Markdown tablosu olarak gösterir."""
    def hucre(v, sutun):
        b = basamak.get(sutun, 2) if isinstance(basamak, dict) else basamak
        if isinstance(v, (bool, np.bool_)):
            return "evet" if v else "hayır"
        if isinstance(v, (int, np.integer)):
            return f"{v:,}".replace(",", " ") if abs(v) >= 10_000 else str(v)
        if isinstance(v, (float, np.floating)):
            return tr(float(v), b)
        return str(v)
    basliklar = ([str(df.index.name or "")] if indeks else []) + [str(c) for c in df.columns]
    satirlar = ["| " + " | ".join(basliklar) + " |", "|" + "---|" * len(basliklar)]
    for i, r in df.iterrows():
        satirlar.append("| " + " | ".join(([str(i)] if indeks else []) + [hucre(v, c) for c, v in r.items()]) + " |")
    display(Markdown("\n".join(satirlar)))


def _goster_bayt(veri: bytes, bicim: str, genislik: int | None) -> None:
    display(IPyGoruntu(data=veri, format=bicim, width=genislik))


def sekil_goster(fig, bicim: str = "png", genislik: int | None = None, dpi: int = 100) -> None:
    """Matplotlib şeklini gösterir ve kapatır. Fotoğraf içeren şekillerde bicim='jpeg' notebook'u küçük tutar."""
    tampon = io.BytesIO()
    if bicim == "jpeg":
        fig.savefig(tampon, format="jpeg", dpi=dpi, bbox_inches="tight", pil_kwargs={"quality": 85})
    else:
        fig.savefig(tampon, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    _goster_bayt(tampon.getvalue(), bicim, genislik)


def goster(yol, genislik: int = 900) -> None:
    """Rapor şeklini (300 dpi PNG) notebook'ta gösterir; notebook şişmesin diye küçültülür (gösterim genişliğinin 1,25 katı)."""
    from PIL import Image as PILImage
    with PILImage.open(yol) as im:
        im = im.convert("RGB")
        hedef = int(1.25 * genislik)
        if im.width > hedef:
            im = im.resize((hedef, round(im.height * hedef / im.width)), PILImage.LANCZOS)
        tampon = io.BytesIO()
        im.save(tampon, format="PNG", optimize=True)
        bicim = "png"
        if tampon.tell() > 250_000:          # fotoğraf içeren büyük şekiller JPEG olarak
            tampon = io.BytesIO()
            im.save(tampon, format="JPEG", quality=85)
            bicim = "jpeg"
    _goster_bayt(tampon.getvalue(), bicim, genislik)


def betik_calistir(komut: list[str], her: int = 1, son: int = 4) -> int:
    """Bir betiği alt süreçte çalıştırır; her `her` satırdan birini ve son `son` satırı yazdırır. Dönüş: çıkış kodu."""
    surec = subprocess.Popen(komut, cwd=KOK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, "PYTHONUNBUFFERED": "1"})
    kuyruk = []
    for i, satir in enumerate(surec.stdout):
        kuyruk = (kuyruk + [satir.rstrip()])[-son:]
        if her and i % her == 0:
            print(satir.rstrip(), flush=True)
    surec.wait()
    if her != 1:
        print("\n".join(kuyruk))
    return surec.returncode


def betik_yukle(dosya: str, ad: str):
    """betikler/ altındaki bir betiği modül olarak yükler (main() çalışmaz, yalnız fonksiyonlar tanımlanır)."""
    spec = importlib.util.spec_from_file_location(ad, KOK / "betikler" / dosya)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


# Rapor şekilleri, raporu üreten betiğin (betikler/06_sekiller.py) fonksiyonlarıyla çizilir.
_arka_uc = matplotlib.get_backend()
sekiller06 = betik_yukle("06_sekiller.py", "sekiller06")
matplotlib.use(_arka_uc)            # 06_sekiller.py ekransız (Agg) arka uca geçer; notebook içi çizime dön
from gurultu import cizim
plt.rcParams.update({"figure.dpi": 100, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})
NB_SEKIL.mkdir(parents=True, exist_ok=True)
print("Yardımcılar hazır. Notebook şekilleri:", goreli(NB_SEKIL))
''')

# =============================================================================== 1
md(r'''
## 1. Veri seti
**Eğitim / doğrulama / test ayrımı burada bir kez yapılır ve dosyaya yazılır (veri sızıntısı yok).**

* **Kaynak:** SIDD (*Smartphone Image Denoising Dataset*; Abdelhamed, Lin ve Brown, CVPR 2018), sRGB biçimindeki küçük sürüm
  SIDD-Small. Resmî sunucu Aralık 2026'da erişilemediği için aynı klasör yapısını taşıyan Hugging Face aynası kullanıldı
  (`Anbinh93/image_restoration`, `SIDD_Small.tar`).
* **Lisans:** SIDD proje sayfasına göre veri seti ve kod depoları MIT lisanslıdır; aynanın kartında lisans "other" yazdığı için
  resmî sayfadaki lisans esas alındı. Sahnelerde kişi ya da kişisel veri yoktur.
* **Görüntü sayısı:** 160 gürültülü/temiz çift, 10 sahne, 5 telefon (GP: Google Pixel, IP: iPhone 7, S6: Samsung Galaxy S6 Edge,
  N6: Motorola Nexus 6, G4: LG G4), farklı ISO, enstantane ve ışık düzeyleri (L düşük, N normal, H yüksek). Temiz referans, aynı
  sahnenin çok sayıda karesinden elde edilmiştir.
* **Sınıf dağılımı:** Gürültü gidermede sınıf yoktur; bunun yerine sahne × telefon, ışık ve ISO dağılımı aşağıda verilmiştir.
* **İşleme:** `betikler/01_veri_hazirla.py` arşivi diske yazmadan akış hâlinde okur ve her çiftten 300 rastgele 64×64 eğitim
  yaması, 16 rastgele 256×256 değerlendirme bloğu, 512×512 merkez kırpıntı ve doğrusal alanda NLF uydurması için tam görüntü
  kutu istatistikleri saklar (`veri/islenmis/<ad>.npz`, toplam ≈ 2,3 GB). Konumlar sabit tohumlu üreteçle seçilir.
* **Bölünme:** sahne düzeyinde, 7 Aralık 2026'da bir kez yapılıp `veri/bolunme.json` dosyasına yazıldı. Eğitim: sahne 1, 2, 3, 4,
  5, 9, 10; doğrulama: sahne 6; test: sahne 7, 8. Test sahneleri beş telefonun hepsini ve geniş bir ISO aralığını kapsadığı için
  seçildi. Aşağıdaki hücre dosya varsa yalnızca okur; yoksa aynı kuralla oluşturup yazar. SIDD'nin resmî doğrulama blokları
  eğitim sahneleriyle örtüştüğü için kullanılmaz.
''')

kod(r'''
from gurultu.veri import (ISLENMIS, SONUC, VERI, bloklar, bolunme_yukle, demo_kirpinti, egitim_yamalari,
                          kutu_istatistikleri, meta_oku, meta_tablosu, npz_yolu)

BEKLENEN_CIFT = 160
_mevcut = len(list(ISLENMIS.glob("*.npz")))
if _mevcut < BEKLENEN_CIFT:
    if HIZLI:
        raise RuntimeError(
            f"veri/islenmis/ içinde {_mevcut}/{BEKLENEN_CIFT} işlenmiş çift var; HIZLI kip hazır veriyle çalışır.\n"
            "Ne yapılmalı: proje klasöründe `python betikler/01_veri_hazirla.py` çalıştırın (≈ 20 dk, ≈ 6,6 GB akış, "
            "2,3 GB disk) ya da ilk kod hücresinde HIZLI = False yapın (TAM kip veriyi kendisi indirir).")
    print(f"TAM kip: işlenmiş veri eksik ({_mevcut}/{BEKLENEN_CIFT}); betikler/01_veri_hazirla.py ile indiriliyor "
          "(var olan çiftler atlanır) ...")
    if betik_calistir([sys.executable, "betikler/01_veri_hazirla.py"], her=20) != 0:
        raise RuntimeError("Veri indirme başarısız; ayrıntı yukarıda.")

meta = meta_tablosu()
meta_i = meta.set_index("ad")
assert len(meta) == BEKLENEN_CIFT, f"{len(meta)} çift okundu, {BEKLENEN_CIFT} bekleniyordu"
TELEFON = {"GP": "Google Pixel", "IP": "iPhone 7", "S6": "Samsung Galaxy S6 Edge", "N6": "Motorola Nexus 6", "G4": "LG G4"}
ISIK = {"L": "düşük ışık", "N": "normal ışık", "H": "yüksek ışık"}
print(f"{len(meta)} çift, {meta['sahne'].nunique()} sahne, {meta['telefon'].nunique()} telefon; "
      f"ISO {meta['iso'].min()}–{meta['iso'].max()}; boyut {meta['yukseklik'].min()}×{meta['genislik'].min()} – "
      f"{meta['yukseklik'].max()}×{meta['genislik'].max()} piksel; girdi PSNR {tr(meta['girdi_psnr'].min())}–"
      f"{tr(meta['girdi_psnr'].max())} dB (ortanca {tr(meta['girdi_psnr'].median())} dB)")
''')

kod(r'''
# --- Bölünme: bir kez yapılır ve dosyaya yazılır; dosya varsa yeniden yapılmaz, yalnız okunur -------------------------
KUMELER = ("egitim", "dogrulama", "test")
KUME_ADI = {"egitim": "eğitim", "dogrulama": "doğrulama", "test": "test"}
SAHNE_KURALI = {"egitim": [1, 2, 3, 4, 5, 9, 10], "dogrulama": [6], "test": [7, 8]}
BOLUNME_DOSYASI = VERI / "bolunme.json"
_kurala_gore = {k: sorted(meta.loc[meta["sahne"].isin(s), "ad"]) for k, s in SAHNE_KURALI.items()}
if not BOLUNME_DOSYASI.exists():
    BOLUNME_DOSYASI.write_text(json.dumps({**_kurala_gore, "sahneler": SAHNE_KURALI,
                                           "kural": "Sahne düzeyinde ayrım: aynı sahne yalnızca bir kümede."},
                                          ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Bölünme oluşturuldu ve yazıldı: {BOLUNME_DOSYASI.relative_to(KOK)}")
BOLUNME = bolunme_yukle()
print(f"Bölünme {BOLUNME_DOSYASI.relative_to(KOK)} dosyasından okundu (7 Aralık 2026'da bir kez yapılıp yazıldı; "
      "bu notebook dosyayı değiştirmez).")
print("Kural:", BOLUNME.get("kural", "-"))

# --- Sızıntı denetimi (assert) ----------------------------------------------------------------------------------
kume_sahneleri = {k: set(meta_i.loc[BOLUNME[k], "sahne"]) for k in KUMELER}
for a, b in [("egitim", "dogrulama"), ("egitim", "test"), ("dogrulama", "test")]:
    assert not kume_sahneleri[a] & kume_sahneleri[b], f"SIZINTI: {a} ve {b} ortak sahne içeriyor"
    assert not set(BOLUNME[a]) & set(BOLUNME[b]), f"SIZINTI: {a} ve {b} ortak görüntü içeriyor"
assert sorted(sum((list(BOLUNME[k]) for k in KUMELER), [])) == sorted(meta["ad"]), "her görüntü tam olarak bir kümede olmalı"
assert {k: sorted(v) for k, v in kume_sahneleri.items()} == SAHNE_KURALI
assert {k: sorted(BOLUNME[k]) for k in KUMELER} == _kurala_gore, "dosyadaki bölünme sahne kuralıyla aynı olmalı"
# Gürültü parametreleri yalnız eğitimden, klasik yöntem ayarı yalnız doğrulamadan:
from gurultu.gurultu_modeli import PARAMETRE_DOSYASI
if PARAMETRE_DOSYASI.exists():
    _p_adlar = json.loads(PARAMETRE_DOSYASI.read_text(encoding="utf-8"))["egitim_adlari"]
    assert sorted(_p_adlar) == sorted(BOLUNME["egitim"]), "gürültü parametreleri yalnız eğitim görüntülerinden kestirilmeli"
KLASIK_AYAR_DOSYASI = SONUC_KLASORU / "klasik_ayar.json"
if KLASIK_AYAR_DOSYASI.exists():
    _k_adlar = json.loads(KLASIK_AYAR_DOSYASI.read_text(encoding="utf-8"))["dogrulama_goruntuleri"]
    assert sorted(_k_adlar) == sorted(BOLUNME["dogrulama"]), "klasik yöntemler yalnız doğrulama kümesinde ayarlanmalı"
print("Sızıntı denetimi geçti: kümeler arasında ortak sahne ve ortak görüntü yok; gürültü parametreleri yalnız eğitim, "
      "klasik ayar yalnız doğrulama görüntülerinden.")

# --- Sahne × telefon tablosu ve küme özetleri ---------------------------------------------------------------------
meta["kume"] = meta["ad"].map({ad_: k for k in KUMELER for ad_ in BOLUNME[k]})
TELEFON_SIRASI = ["GP", "IP", "S6", "N6", "G4"]
sahne_tablo = pd.crosstab(meta["sahne"], meta["telefon"]).reindex(columns=TELEFON_SIRASI, fill_value=0)
sahne_tablo.insert(0, "küme", [KUME_ADI[meta.loc[meta["sahne"] == s_, "kume"].iloc[0]] for s_ in sahne_tablo.index])
sahne_tablo["toplam"] = sahne_tablo[TELEFON_SIRASI].sum(axis=1)
sahne_tablo.index.name = "sahne"
display(Markdown("**Tablo 1.1.** Sahne × telefon (görüntü çifti sayısı)"))
md_tablo(sahne_tablo)

kume_ozet = pd.DataFrame({
    KUME_ADI[k]: {"çift": len(BOLUNME[k]),
                  "sahneler": ", ".join(map(str, sorted(kume_sahneleri[k]))),
                  "telefon": meta.loc[meta.kume == k, "telefon"].nunique(),
                  "ISO aralığı": f"{meta.loc[meta.kume == k, 'iso'].min()}–{meta.loc[meta.kume == k, 'iso'].max()}",
                  "ışık L/N/H": "/".join(str(int((meta.loc[meta.kume == k, 'parlaklik'] == i).sum())) for i in "LNH"),
                  "girdi PSNR ortanca (dB)": tr(meta.loc[meta.kume == k, "girdi_psnr"].median())}
    for k in KUMELER}).T
kume_ozet.index.name = "küme"
display(Markdown("**Tablo 1.2.** Kümelerin özeti"))
md_tablo(kume_ozet)
''')

kod(r'''
# --- Örnek görüntüler: her telefondan en yüksek ISO'lu eğitim görüntüsü (512×512 merkez kırpıntının ortası) --------------
fig, eks = plt.subplots(2, 5, figsize=(13, 5.6))
for j, tel in enumerate(TELEFON_SIRASI):
    aday = meta[(meta.kume == "egitim") & (meta.telefon == tel)].sort_values(["iso", "ad"]).iloc[-1]
    g8, t8 = demo_kirpinti(aday["ad"])
    for i, (im, ad_) in enumerate(((g8, "gürültülü"), (t8, "temiz"))):
        eks[i, j].imshow(im[128:384, 128:384]); eks[i, j].set_xticks([]); eks[i, j].set_yticks([])
        for sp in eks[i, j].spines.values():
            sp.set_visible(False)
    eks[0, j].set_title(f"{TELEFON[tel]}\nISO {aday['iso']}, {ISIK[aday['parlaklik']]}, sahne {aday['sahne']}", fontsize=9)
    eks[1, j].set_xlabel(f"girdi PSNR {tr(aday['girdi_psnr'])} dB", fontsize=8.5)
eks[0, 0].set_ylabel("gürültülü (y)"); eks[1, 0].set_ylabel("temiz referans (x)")
fig.suptitle("Şekil 1.1. SIDD-Small örnekleri (256×256, 1:1)", fontsize=10)
fig.tight_layout()
sekil_goster(fig, "jpeg")
''')

# =============================================================================== 2
md(r'''
## 2. Ön işleme ve veri artırma
* **Normalleştirme:** Görüntüler 8 bit sRGB olarak saklanır ve ağa yalnız `to_float` ile [0, 1] aralığına ölçeklenerek verilir;
  ortalama çıkarma ya da başka bir normalleştirme yoktur (gürültü modeli sRGB/doğrusal alanda mutlak değerlerle tanımlıdır).
* **Yama ve bloklar:** Eğitim 64×64 yamalarla (görüntü başına 300), doğrulama ve test 256×256 bloklarla (görüntü başına 16)
  yapılır. Yamalar ve bloklar veri hazırlamada bir kez, sabit tohumla seçilmiştir.
* **Veri artırma:** Her adımda rastgele bir dihedral dönüşüm (D4 grubu: yatay/dikey çevirme ve devrik; 8 eleman) gürültülü ve temiz
  yamaya *aynı* biçimde uygulanır. Sentetik koşullarda önce gürültü eklenir, sonra çift birlikte döndürülür; böylece Gerçek koşuluyla
  aynı işlem sırası korunur (tasarımdan sapma 5).
* **Gürültü üretimi:** Sentetik koşullarda gürültü her adımda yeniden, cihazda ve her yamanın *kaynak görüntüsünün* parametreleriyle
  üretilir (Bölüm 4). Böylece koşullar gürültünün gücünde değil, yalnız yapısında ayrışır.
* **Niceleme (5):** Sentetik gürültülü görüntüler ve değerlendirmede bütün yöntemlerin çıktıları 8 bite nicelenir (Bölüm 3).
''')

kod(gomulu(
    "Ön işleme ve veri artırma",
    "import gurultu.veri as _veri\nimport gurultu.egitim as _egitim",
    [("gurultu/veri.py", "_veri", ["to_float"],
      {"to_float": "Ön işleme: 8 bit sRGB → [0, 1] float32 (başka normalleştirme yok)"}),
     ("gurultu/egitim.py", "_egitim", ["dihedral"],
      {"dihedral": "Veri artırma: dihedral grup D4 (8 dönüşüm), gürültülü/temiz çifte aynı dönüşüm"})]))

kod(r'''
# Yama/blok sayıları (yalnız konum dizileri okunur) ve bir eğitim yamasının 8 dihedral dönüşümü
def _say(ad_, anahtar):
    with np.load(npz_yolu(ad_)) as d:
        return len(d[anahtar])
sayilar = pd.DataFrame({KUME_ADI[k]: {"görüntü": len(BOLUNME[k]),
                                     "64×64 yama": sum(_say(a, "yama_konum") for a in BOLUNME[k]),
                                     "256×256 blok": sum(_say(a, "blok_konum") for a in BOLUNME[k])} for k in KUMELER}).T
sayilar.index.name = "küme"
display(Markdown("**Tablo 2.1.** Örnek sayıları (eğitimde yalnız yamalar, doğrulama ve testte yalnız bloklar kullanılır)"))
md_tablo(sayilar)

g_y, t_y, _ = egitim_yamalari([BOLUNME["egitim"][0]])
ornek = torch.from_numpy(np.concatenate([to_float(g_y[7]), to_float(t_y[7])], -1)).permute(2, 0, 1)
donusmus = dihedral(ornek[None].expand(8, -1, -1, -1), torch.arange(8))      # [8, 6, 64, 64]: gürültülü + temiz
assert torch.equal(dihedral(ornek[None, :3].expand(8, -1, -1, -1), torch.arange(8)), donusmus[:, :3])
assert torch.equal(dihedral(ornek[None, 3:].expand(8, -1, -1, -1), torch.arange(8)), donusmus[:, 3:])
assert len({tuple(d.flatten().tolist()) for d in donusmus[:, 3]}) == 8, "8 farklı dönüşüm beklenir"
fig, eks = plt.subplots(2, 8, figsize=(13, 3.6))
for i in range(8):
    for r_, (bas, ad_) in enumerate(((0, "gürültülü"), (3, "temiz"))):
        eks[r_, i].imshow(donusmus[i, bas:bas + 3].permute(1, 2, 0).numpy(), interpolation="nearest")
        eks[r_, i].set_xticks([]); eks[r_, i].set_yticks([])
    eks[0, i].set_title(f"kod {i}: " + ("+".join(n for b_, n in ((1, "y"), (2, "d"), (4, "T")) if i & b_) or "kimlik"),
                        fontsize=8)
eks[0, 0].set_ylabel("gürültülü"); eks[1, 0].set_ylabel("temiz")
fig.suptitle("Şekil 2.1. Dihedral artırma (y: yatay çevirme, d: dikey çevirme, T: devrik); çiftin iki üyesine aynı dönüşüm",
             fontsize=9.5)
fig.tight_layout()
sekil_goster(fig, "jpeg")
print(f"to_float: {g_y.dtype} [0, 255] → {to_float(g_y).dtype} [{tr(to_float(g_y).min())}, {tr(to_float(g_y).max())}]")
''')

# =============================================================================== 3
md(r'''
## 3. Temel çizgi (baseline)
Klasik bir yöntem veya en basit model. Bu projede iki tür temel çizgi vardır:

1. **Gürültülü girdi** (hiçbir şey yapmamak) ve üç **klasik yöntem**, Denklem (11):
   * Wiener (Lee): $\hat x = \mu + \dfrac{\max(\sigma^2_{yerel} - \nu^2, 0)}{\sigma^2_{yerel}}(y - \mu)$, $w \times w$ pencere, $\nu = k\hat\sigma$
   * TV (ROF, Chambolle): $\min_u \tfrac12\lVert u - y\rVert^2 + \lambda\,\mathrm{TV}(u)$, $\lambda = k\hat\sigma$
   * NLM: $\hat x(p) = \sum_q w(p,q)\,y(q)$, $w \propto \exp(-\lVert P(p) - P(q)\rVert^2/h^2)$, $h = k\hat\sigma\cdot 255$, şablon 7, arama 21
   * $\hat\sigma$: kör gürültü kestirimi (`skimage.restoration.estimate_sigma` algoritması: db2 dalgacığının HH alt bandında
     MAD/0,6745, kanal ortalaması). PyWavelets kurulu değilse aynı algoritma NumPy ile hesaplanır.
   * $k$ (Wiener için ayrıca $w$) **yalnız doğrulama bloklarında** ızgara aramasıyla seçildi; seçilen değer üst sınırdaysa ızgara bir
     kez genişletildi (tasarımdan sapma 8). TV ızgarası süre bütçesi nedeniyle 304 doğrulama bloğunun sabit tohumlu 280 bloğunda tarandı.
2. **En basit öğrenilmiş model:** Gauss gürültüsüyle eğitilen DnCNN-G (Bölüm 4–6). Araştırma sorusu tam olarak bu modelin gerçek
   gürültüdeki açığıdır.

Değerlendirme ölçütleri (10) ve niceleme (5) temel çizginin puanlanmasında da kullanıldığı için önce burada tanımlanır.
Bütün yöntemlerin çıktısı ölçümden önce 8 bite nicelenir (kaydedilmiş bir görüntü gibi); PSNR en fazla 100 dB'e kırpılır (sapma 9).
''')

kod(gomulu(
    "3.1 Değerlendirme ölçütleri: PSNR, SSIM (Denklem 10), 8 bit niceleme (Denklem 5), süre ölçümü",
    "from typing import Any, Callable\nfrom skimage.metrics import structural_similarity\nimport gurultu.metrik as _metrik",
    [("gurultu/metrik.py", "_metrik", ["MSE_ALT_SINIR", "mse", "psnr", "ssim", "nicemle", "senkronize", "sure_olc"],
      {"mse": "Ortalama kare hata (PSNR için)", "psnr": "Denklem (10): PSNR = 10·log10(1/MSE), veri aralığı 1",
       "ssim": "Denklem (10): SSIM (7×7 pencere, kanal ortalaması)", "nicemle": "Denklem (5): Q(clip(x)) = round(255·x)/255",
       "sure_olc": "Çalışma süresi (GPU'da eşitlemeli)"})]))

kod(gomulu(
    "3.2 Klasik yöntemler: Wiener, TV, NLM ve kör σ̂ kestirimi (Denklem 11)",
    "import itertools\nimport cv2\nfrom scipy.signal import wiener as _scipy_wiener\n"
    "from skimage.restoration import denoise_tv_chambolle\nimport gurultu.klasik as _klasik",
    [("gurultu/klasik.py", "_klasik",
      ["_PYWT_VAR", "K_IZGARA", "IZGARA", "GENISLETME", "NLM_SABLON", "NLM_ARAMA", "TV_EPS", "TV_MAKS_YINELEME",
       "_DB2_DEC_HI", "_NORM_Q75", "_db2_detay", "_sigma_mad_db2", "sigma_kestir", "wiener", "tv", "nlm",
       "YONTEMLER", "uygula"],
      {"_db2_detay": "Denklem (11): σ̂ için db2 yüksek geçiren ayrıştırma",
       "_sigma_mad_db2": "Denklem (11): σ̂ = medyan(|HH|)/0,6745",
       "sigma_kestir": "Denklem (11): kör gürültü düzeyi σ̂",
       "wiener": "Denklem (11): Wiener (Lee) süzgeci", "tv": "Denklem (11): TV (ROF), Chambolle",
       "nlm": "Denklem (11): yerel olmayan ortalamalar (NLM)", "uygula": "Ada göre klasik yöntem çağrısı"})]))

kod(r'''
# 3.3 Klasik yöntem ayarı: yalnız doğrulama blokları (betikler/04_klasik_ayar.py → klasik.ayarla)
from gurultu.klasik import ayar_yukle, secilen_parametreler

if not KLASIK_AYAR_DOSYASI.exists():
    if HIZLI:
        eksik(goreli(KLASIK_AYAR_DOSYASI),
              "python betikler/04_klasik_ayar.py (≈ 25 dk, CPU) ya da HIZLI = False. Klasik yöntemler atlanıyor.")
    else:
        print("TAM kip: klasik yöntemler doğrulama bloklarında ayarlanıyor (≈ 25 dk) ...")
        assert betik_calistir([sys.executable, "betikler/04_klasik_ayar.py", "--cikti", str(KLASIK_AYAR_DOSYASI)],
                              her=10) == 0
KLASIK_AYAR = ayar_yukle(KLASIK_AYAR_DOSYASI) if KLASIK_AYAR_DOSYASI.exists() else None
KLASIK_PARAM = secilen_parametreler(KLASIK_AYAR) if KLASIK_AYAR else {}

if KLASIK_AYAR:
    tablo = pd.DataFrame({m: {"seçilen parametre": "; ".join(f"{a} = {v:g}".replace(".", ",")
                                                            for a, v in d["parametreler"].items()),
                              "doğrulama PSNR (dB)": d["dogrulama_psnr"], "doğrulama SSIM": d["dogrulama_ssim"],
                              "süre (ms/blok, σ̂ dahil)": d["ms_blok_sigma_dahil"],
                              "ızgara noktası": len(d["izgara_sonuclari"]),
                              "taranan blok": d["alt_kume"]["blok_sayisi"]}
                          for m, d in KLASIK_AYAR["yontemler"].items()}).T
    tablo.index.name = "yöntem"
    display(Markdown(f"**Tablo 3.1.** Doğrulama kümesinde seçilen parametreler ({KLASIK_AYAR['blok_sayisi']} blok, "
                     f"girdi PSNR {tr(KLASIK_AYAR['girdi_psnr'])} dB, ortalama σ̂ = {tr(KLASIK_AYAR['sigma_ort'] * 255, 2)}"
                     " / 255)"))
    md_tablo(tablo, {"doğrulama PSNR (dB)": 2, "doğrulama SSIM": 4, "süre (ms/blok, σ̂ dahil)": 1})
    for not_ in KLASIK_AYAR.get("notlar", []):
        print("Not:", not_)

    fig, eks = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, (m, d) in zip(eks, KLASIK_AYAR["yontemler"].items()):
        izg = pd.DataFrame(d["izgara_sonuclari"])
        if "w" in izg:
            for w_, grup in izg.groupby("w"):
                grup = grup.sort_values("k")
                ax.plot(grup["k"], grup["psnr"], marker="o", ms=3, lw=1.2, label=f"w = {w_}")
            ax.legend(fontsize=7, ncol=2)
        else:
            izg = izg.sort_values("k")
            ax.plot(izg["k"], izg["psnr"], marker="o", ms=3, lw=1.4, color="#257de0")
        en_iyi = max(d["izgara_sonuclari"], key=lambda r_: r_["psnr"])
        ax.plot(en_iyi["k"], en_iyi["psnr"], marker="*", ms=14, color="#ee7fac", mec="k", zorder=5)
        ax.axhline(KLASIK_AYAR["girdi_psnr"], color="grey", ls=":", lw=1)
        ax.set_xscale("log"); ax.set_xlabel("k (log ölçek)"); ax.set_ylabel("doğrulama PSNR (dB)")
        ax.set_title(f"{m}: seçilen " + ", ".join(f"{a} = {v}" for a, v in d["parametreler"].items()), fontsize=9.5)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Şekil 3.1. Klasik yöntemlerin ızgara araması (yıldız: seçilen; noktalı çizgi: gürültülü girdi)", fontsize=10)
    fig.tight_layout()
    sekil_goster(fig)
''')

kod(r'''
# 3.4 Temel çizginin bir doğrulama bloğunda çalıştırılması (görsel)
if KLASIK_PARAM:
    g8, t8, _ = bloklar([BOLUNME["dogrulama"][2]])
    y_d, x_d = to_float(g8[0]), to_float(t8[0])
    paneller = [("Gürültülü girdi", y_d, None)]
    for m, p in KLASIK_PARAM.items():
        x_hat, ms = sure_olc(uygula, m, y_d, p)
        paneller.append((m, nicemle(x_hat), ms))
    paneller.append(("Temiz", x_d, None))
    fig, eks = plt.subplots(1, len(paneller), figsize=(2.6 * len(paneller), 3.0))
    for ax, (ad_, im, ms) in zip(eks, paneller):
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        alt = "" if ad_ == "Temiz" else f"{tr(psnr(im, x_d))} dB / {tr(ssim(im, x_d), 3)}" + ("" if ms is None else f"\n{tr(ms, 0)} ms")
        ax.set_title(ad_, fontsize=9); ax.set_xlabel(alt, fontsize=8)
    fig.suptitle(f"Şekil 3.2. Klasik yöntemler, doğrulama bloğu ({BOLUNME['dogrulama'][2]}, blok 0); PSNR / SSIM", fontsize=9.5)
    fig.tight_layout()
    sekil_goster(fig, "jpeg")
''')

kod(r'''
# 3.5 Temel çizginin test sonuçları (betikler/05_degerlendir.py → sonuclar/test_sonuclari.csv)
def sonuclari_oku():
    """Blok düzeyinde test sonuçları (satır = yöntem × koşul × derinlik × tohum × görüntü × blok) ya da None."""
    yol = SONUC_KLASORU / "test_sonuclari.csv"
    if not yol.exists():
        return None
    return pd.read_csv(yol, dtype={"telefon": str, "parlaklik": str, "kosul": str}, keep_default_na=False)

SONUCLAR = sonuclari_oku()
if SONUCLAR is None:
    eksik(goreli(SONUC_KLASORU / "test_sonuclari.csv"),
          "eğitimler bitince python betikler/05_degerlendir.py (≈ 15 dk, GPU) çalıştırın; TAM kipte Bölüm 6 bunu kendisi yapar. "
          "Test sonucu gerektiren adımlar atlanıyor.")
else:
    # Yeniden hesaplama: ilk test görüntüsünün (en çok 2) bloğunda klasik yöntemler ve girdi → CSV ile aynı mı?
    ad_ = SONUCLAR["goruntu"].iloc[0]
    g8, t8, _ = bloklar([ad_])
    sec = sorted(SONUCLAR.loc[(SONUCLAR.goruntu == ad_) & (SONUCLAR.etiket == "Girdi"), "blok"].unique())[:2]
    fark = []
    for b_ in sec:
        y_b, x_b = to_float(g8[b_]), to_float(t8[b_])
        adaylar = {"Girdi": y_b, **{m: nicemle(uygula(m, y_b, p)) for m, p in KLASIK_PARAM.items()}}
        for et, x_hat in adaylar.items():
            kayit = SONUCLAR[(SONUCLAR.etiket == et) & (SONUCLAR.goruntu == ad_) & (SONUCLAR.blok == b_)]
            if len(kayit):
                fark.append((abs(psnr(x_hat, x_b) - kayit["psnr"].iloc[0]), abs(ssim(x_hat, x_b) - kayit["ssim"].iloc[0])))
    fark = np.array(fark)
    assert len(fark) and fark[:, 0].max() < 1e-4 and fark[:, 1].max() < 1e-5, f"klasik sonuçlar CSV ile uyuşmuyor: {fark}"
    print(f"Yeniden hesaplama denetimi geçti: {ad_} görüntüsünün {len(sec)} bloğunda {len(fark)} ölçüm CSV ile aynı "
          f"(en büyük fark PSNR {fark[:, 0].max():.1e} dB, SSIM {fark[:, 1].max():.1e}).")
    g_ort = SONUCLAR.groupby(["etiket", "goruntu"], as_index=False)[["psnr", "ssim", "sure_ms"]].mean()
    temel = g_ort[g_ort.etiket.isin(["Girdi", "Wiener", "TV", "NLM"])].groupby("etiket")[["psnr", "ssim", "sure_ms"]].mean()
    temel = temel.reindex([e for e in ["Girdi", "Wiener", "TV", "NLM"] if e in temel.index])
    temel.index = ["Gürültülü girdi" if e == "Girdi" else e for e in temel.index]
    temel.columns = ["test PSNR (dB)", "test SSIM", "süre (ms/blok)"]
    temel.index.name = "yöntem"
    display(Markdown(f"**Tablo 3.2.** Temel çizginin test sonuçları ({SONUCLAR['goruntu'].nunique()} görüntü; görüntü "
                     "ortalamalarının ortalaması; deterministik, tohum yok). DnCNN karşılaştırması Bölüm 6'da."))
    md_tablo(temel, {"test PSNR (dB)": 2, "test SSIM": 4, "süre (ms/blok)": 1})
''')

# =============================================================================== 4
md(r'''
## 4. Önerilen yöntem
Rapordaki Denklem (1)… ile birebir eşleşen kod. Her fonksiyonun üstündeki yorum, rapordaki denklem numarasını verir.

**Fikir.** Gerçek telefon gürültüsünün istatistikleri eğitim çiftlerinden ölçülür ve gerçekçiliği adım adım artan dört sentetik
gürültü modeli kurulur (2×2 bileşen tasarımı: varyans sabit / sinyale bağlı × uzamsal-kanal ilişkisi yok / var). Aynı DnCNN, aynı temiz
yamalarla bu dört modelle ve gerçek çiftlerle ayrı ayrı eğitilir; hepsi aynı gerçek test gürültüsünde karşılaştırılır.

| Koşul | Varyans | Uzamsal/kanal ilişkisi | Üretim alanı |
|---|---|---|---|
| G | sabit ($\sigma_i$) | yok | sRGB |
| GC | sabit ($\sigma_i$) | var | sRGB |
| PG | sinyale bağlı ($a_{ic}, b_{ic}$) | yok | doğrusal, sonra sRGB eğrisi |
| PGC | sinyale bağlı ($a_{ic}, b_{ic}$) | var | doğrusal, sonra sRGB eğrisi |
| Gerçek | — | — | SIDD gürültülü/temiz çiftleri |

Gösterim: $x$ temiz sRGB $\in[0,1]^{H\times W\times 3}$, $y$ gürültülü, $n = y - x$; $i$ yamanın kaynak görüntüsü, $c$ kanal.

$$(1)\quad \mathrm{lin}(x)=\begin{cases}x/12{,}92 & x\le 0{,}04045\\ \left(\frac{x+0{,}055}{1{,}055}\right)^{2{,}4} & \text{aksi}\end{cases}\qquad
\mathrm{srgb}(l)=\begin{cases}12{,}92\,l & l\le 0{,}0031308\\ 1{,}055\,l^{1/2{,}4}-0{,}055 & \text{aksi}\end{cases}$$

$$(2)\quad \text{G: } y = Q\big(\mathrm{clip}(x + \sigma_i\,\varepsilon)\big),\qquad \varepsilon\sim\mathcal N(0, I)$$

$$(3)\quad \text{PG: } l=\mathrm{lin}(x),\quad l_y = l + \sqrt{a_{ic}\,l + b_{ic}}\odot\varepsilon,\quad y = Q\big(\mathrm{clip}(\mathrm{srgb}(\mathrm{clip}(l_y,0,1)))\big)$$

$$(4)\quad \eta = L\,(h\circledast\varepsilon),\quad C = LL^\top,\quad \mathrm{Cov}\big(\eta_c(p),\eta_{c'}(p+\Delta)\big) = C_{cc'}\,\rho_h(\Delta);\qquad \text{GC, PGC: (2), (3)'te } \varepsilon \to \eta$$

$$(5)\quad Q(y) = \mathrm{round}(255\,y)/255$$

$$(6)\quad v_b = \frac{s_{2,b}}{n_b} - \Big(\frac{s_{1,b}}{n_b}\Big)^2,\quad \bar l_b = \frac{s_{x,b}}{n_b},\qquad
(\hat a, \hat b) = \arg\min_{a,b\ge 0}\sum_b n_b\,(v_b - a\,\bar l_b - b)^2$$

$$(7)\quad z = \frac{n}{\sigma_i}\ \text{(GC)},\quad z = \frac{\mathrm{lin}(y)-\mathrm{lin}(x)}{\sqrt{a\,\mathrm{lin}(x)+b}}\ \text{(PGC)},\qquad
R(\Delta) = \frac{\sum_p z(p)\,z(p+\Delta)\,/\,N(\Delta)}{\sum_p z(p)^2/N(0)},\ |\Delta|\le 4$$

$$(8)\quad S = \max\big(\mathrm{Re}\,\mathcal F\{R\}, 0\big),\quad h = \mathrm{kırp}_{9\times 9}\big(\mathcal F^{-1}\{\sqrt S\}\big),\quad \textstyle\sum h^2 = 1 \;\Rightarrow\; \rho_h \approx R$$

$$(9)\quad \hat x = y - f_\theta(y),\qquad \mathcal L(\theta) = \frac{1}{2N}\sum_{i=1}^N \big\lVert f_\theta(y_i) - (y_i - x_i)\big\rVert^2$$

$$(10)\ \mathrm{PSNR} = 10\log_{10}\frac{1}{\mathrm{MSE}},\ \mathrm{SSIM}\qquad
(12)\ \text{açık kapama oranı} = \frac{\mathrm{PSNR}_M - \mathrm{PSNR}_G}{\mathrm{PSNR}_{Gerçek} - \mathrm{PSNR}_G}$$

**Karmaşıklık.** DnCNN çıkarımı $O(HW k^2 C^2 D)$ ($k = 3$, $C = 64$); NLM $O(HW s^2 t^2)$ ($s = 21$, $t = 7$); TV $O(HWT)$ ($T$ yineleme);
Wiener $O(HW w^2)$. Parametre kestirimi: NLF $O(HW)$ (kutu istatistikleri), öz-ilinti $O(N\,HW\log(HW))$ (FFT), çekirdek tasarımı
$O(N_g^2\log N_g)$, $N_g = 64$.

(10) metrikleri ve (11) klasik yöntemler Bölüm 3'te, (12) açık kapama oranı Bölüm 6'da tanımlanır.
''')

md("### 4.1 sRGB eğrisi, Denklem (1)")
kod(gomulu(
    "4.1 sRGB ↔ doğrusal dönüşüm (Denklem 1); numpy dizisi ve torch tensörü kabul eder",
    "from scipy.optimize import nnls\nfrom scipy.signal import correlate2d\nimport gurultu.gurultu_modeli as _gm",
    [("gurultu/gurultu_modeli.py", "_gm", ["_float_mi", "srgb_to_lin", "lin_to_srgb"],
      {"_float_mi": "Girdi denetimi: dönüşüm [0, 1] float bekler",
       "srgb_to_lin": "Denklem (1): sRGB → doğrusal", "lin_to_srgb": "Denklem (1): doğrusal → sRGB"})],
    son='_x = np.linspace(0, 1, 10001)\nassert np.abs(lin_to_srgb(srgb_to_lin(_x)) - _x).max() < 1e-9\n'
        'print(f"(1) gidiş-dönüş hatası: {np.abs(lin_to_srgb(srgb_to_lin(_x)) - _x).max():.1e}")'))

md(r'''
### 4.2 Poisson-Gauss gürültü düzeyi fonksiyonu (NLF) uydurma, Denklem (6)
Temiz görüntünün doğrusal yoğunluğu 64 kutuya bölünür; her kutuda gürültünün (doğrusal alanda $\mathrm{lin}(y)-\mathrm{lin}(x)$)
varyansı ve ortalama yoğunluk, veri hazırlamada tam görüntüden toplanan yeterli istatistiklerden hesaplanır. Kanal başına
$v \approx a\,l + b$ doğrusu, satırları $\sqrt{n_b}$ ile ağırlıklı negatif olmayan en küçük kareler (NNLS) ile uydurulur; yalnız
$n_b \ge 2000$ ve $0{,}002 < \bar l_b < 0{,}9$ kutular kullanılır, kırpılmış pikseller dışarıda bırakılır (sapma 6).
''')
kod(gomulu(
    "4.2 NLF uydurma (Denklem 6)", "",
    [("gurultu/gurultu_modeli.py", "_gm", ["kutu_varyanslari", "pg_uydur"],
      {"kutu_varyanslari": "Denklem (6): kutu varyansı v_b ve ortalama yoğunluk l̄_b",
       "pg_uydur": "Denklem (6): ağırlıklı NNLS ile v ≈ a·l + b (kanal başına)"})],
    son=r'''
_ad = BOLUNME["egitim"][0]
_nlf = pg_uydur(**kutu_istatistikleri(_ad))
print(f"Örnek ({_ad}): a = {np.round(_nlf['a'], 5)}, b = {np.array2string(_nlf['b'], precision=2)}, "
      f"R² = {np.round(_nlf['r2'], 3)}, geçerli kutu = {_nlf['kutu_sayisi']}")'''))

md(r'''
### 4.3 Normalize artıklar, öz-ilinti ve kanal korelasyonu, Denklem (7)
Normalize artık $z$ (GC için sRGB'de $n/\sigma_i$, PGC için doğrusal alanda NLF ile beyazlatılmış artık) her yamada ortalaması
çıkarılarak sıfır dolgulu FFT ile dairesel olmadan öz-ilintilenir; her gecikmedeki toplam, örtüşen geçerli piksel sayısına bölünür.
Kırpılmış pikseller maskelenir (sapma 6). Toplamlar yama ve kanal üzerinden havuzlanır; sıfır gecikmede 3×3 kanal korelasyonu $C$.
''')
kod(gomulu(
    "4.3 Öz-ilinti ve kanal korelasyonu (Denklem 7)", "",
    [("gurultu/gurultu_modeli.py", "_gm",
      ["gecerli_maske", "_floata", "_parametre_bicimle", "normalize_artik_srgb", "normalize_artik_lin",
       "_ortalama_cikar", "_hizli_boy", "ozilinti", "kanal_korelasyonu", "kovaryanstan_korelasyon"],
      {"gecerli_maske": "Kırpılmamış pikseller (öz-ilinti ve NLF'de maske)",
       "normalize_artik_srgb": "Denklem (7): GC için z = (y − x)/σ_i",
       "normalize_artik_lin": "Denklem (7): PGC için z = (lin(y) − lin(x))/√(a·lin(x) + b)",
       "ozilinti": "Denklem (7): maskeli, dairesel olmayan öz-ilinti R (|Δ| ≤ r)",
       "kanal_korelasyonu": "Denklem (7): sıfır gecikmede kanal korelasyon matrisi C"})]))

md(r'''
### 4.4 Çekirdek tasarımı (Denklem 8) ve parametrelerin eğitim kümesinden kestirimi
Wiener–Hinçin teoremi: öz-ilintinin Fourier dönüşümü güç spektrumudur. Ölçülen $R$ 64×64 ızgaraya konur, $S = \max(\mathrm{Re}\,\mathcal F\{R\}, 0)$,
$h = \mathcal F^{-1}\{\sqrt S\}$ (sıfır fazlı) merkeze kaydırılıp 9×9 kırpılır ve $\sum h^2 = 1$ yapılır. Böylece beyaz gürültü $h$ ile
süzüldüğünde öz-ilintisi $\rho_h \approx R$ olur. `parametreleri_kestir` (6)–(8)'i **yalnız eğitim görüntülerinde** birleştirir:
görüntü başına $\sigma_i, a_i, b_i$ ve havuzlanmış $R$, $C$, $h$ (sRGB ve doğrusal alan için ayrı).
''')
kod(gomulu(
    "4.4 Çekirdek tasarımı (Denklem 8) ve parametre kestirimi (Denklem 6–8)", "",
    [("gurultu/gurultu_modeli.py", "_gm",
      ["cekirdek_tasarla", "cekirdek_ozilinti", "cekirdek_uyum_hatasi", "kanal_cholesky", "parametreleri_kestir"],
      {"cekirdek_tasarla": "Denklem (8): R'den uzamsal çekirdek h (Wiener–Hinçin)",
       "cekirdek_ozilinti": "Denklem (4)/(8): h'nin kuramsal öz-ilintisi ρ_h",
       "cekirdek_uyum_hatasi": "Denklem (8): doğrulama, max |ρ_h − R|",
       "kanal_cholesky": "Denklem (4): C = L·Lᵀ",
       "parametreleri_kestir": "Denklem (6)–(8): yalnız eğitim görüntülerinden tüm gürültü parametreleri"})]))

kod(r'''
# Parametreler: veri/gurultu_parametreleri.json (betikler/02_bolunme_ve_parametreler.py ile, yalnız eğitim görüntülerinden)
from gurultu.gurultu_modeli import goruntu_parametre_dizileri, parametreleri_kaydet, parametreleri_yukle

if not PARAMETRE_DOSYASI.exists():
    print("veri/gurultu_parametreleri.json yok → yalnız eğitim görüntülerinden kestiriliyor (≈ 2 dk) ...")
    parametreleri_kaydet(parametreleri_kestir(BOLUNME["egitim"], bolunme_kaynagi=BOLUNME.get("kaynak", "?"), ayrintili=False))
PARAMS = parametreleri_yukle()
assert sorted(PARAMS["egitim_adlari"]) == sorted(BOLUNME["egitim"]), "parametreler yalnız eğitim kümesinden olmalı"

# Tekrar üretilebilirlik: (a) ilk 5 eğitim görüntüsünün σ, a, b, R² değerleri notebook koduyla yeniden hesaplanır;
# (b) kayıtlı R'den çekirdek (8) yeniden tasarlanır. İkisi de dosyadakiyle aynı olmalı.
for _ad in BOLUNME["egitim"][:5]:
    _kayit, _nlf = PARAMS["goruntuler"][_ad], pg_uydur(**kutu_istatistikleri(_ad))
    assert _kayit["sigma"] == float(meta_oku(_ad)["srgb_std_tum"])
    for _a in ("a", "b", "r2"):
        np.testing.assert_allclose(_nlf[_a], _kayit[_a], rtol=1e-12, atol=0)
for _alan in ("srgb", "lin"):
    _h = cekirdek_tasarla(PARAMS[f"R_{_alan}"], PARAMS["k"], PARAMS["N"])
    np.testing.assert_allclose(_h, PARAMS[f"h_{_alan}"], atol=1e-12)
    np.testing.assert_allclose(cekirdek_ozilinti(_h, PARAMS["r"]), PARAMS[f"h_ozilinti_{_alan}"], atol=1e-12)
    assert abs(cekirdek_uyum_hatasi(_h, PARAMS[f"R_{_alan}"])["maks_mutlak"] - PARAMS["cekirdek_uyum_hatasi"][_alan]) < 1e-12
print("Doğrulandı: 5 eğitim görüntüsünün NLF parametreleri ve iki çekirdek notebook koduyla yeniden hesaplandı, dosyayla aynı.")

_g = PARAMS["goruntuler"]
_sig = np.array([d["sigma"] for d in _g.values()]) * 255
_a = np.array([d["a"] for d in _g.values()]); _b = np.array([d["b"] for d in _g.values()])
_r2 = np.array([d["r2"] for d in _g.values()], float)
ozet_p = pd.DataFrame({
    "σ_i (8 bit)": [f"{tr(np.median(_sig))} ({tr(_sig.min())}–{tr(_sig.max())})"],
    "a ortanca (R; G; B)": ["; ".join(f"{v:.2e}".replace(".", ",") for v in np.median(_a, 0))],
    "b = 0 olan kanal": [f"%{tr(100 * np.mean(_b == 0), 0)}"],
    "R² ortanca": [tr(np.nanmedian(_r2), 3)],
    "R² > 0,9": [f"%{tr(100 * np.nanmean(_r2 > 0.9), 0)}"],
    "max |ρ_h − R| (sRGB; doğrusal)": [f"{tr(PARAMS['cekirdek_uyum_hatasi']['srgb'], 4)}; {tr(PARAMS['cekirdek_uyum_hatasi']['lin'], 4)}"],
    "R(1,0); R(0,1) sRGB": [f"{tr(PARAMS['R_srgb'][4, 5], 3)}; {tr(PARAMS['R_srgb'][5, 4], 3)}"]}, index=[f"{len(_g)} eğitim görüntüsü"])
display(Markdown("**Tablo 4.1.** Kestirilen gürültü parametrelerinin özeti (ortanca; parantez içinde aralık)"))
md_tablo(ozet_p)
goster(sekiller06.sekil2(PARAMS, meta_i, NB_SEKIL))
display(Markdown("**Şekil 4.1.** Dört eğitim görüntüsünde doğrusal alandaki kutu varyansları ve uydurulan NLF (6)."))
goster(sekiller06.sekil3(PARAMS, NB_SEKIL))
display(Markdown("**Şekil 4.2.** Gerçek gürültünün ölçülen öz-ilintisi $R$, tasarlanan çekirdeğin öz-ilintisi $\\rho_h$ (7)–(8) "
                 "ve kanal korelasyonu $C$; üst satır sRGB (GC), alt satır doğrusal alan (PGC)."))
''')

md(r'''
### 4.5 Sentetik gürültü üreticisi, Denklem (2)–(5)
Üretici PyTorch ile yazıldı ve eğitimde her adımda GPU'da (MPS) çalışır. İlişkili alan için $\varepsilon$, $[B,3,H{+}k{-}1,W{+}k{-}1]$
boyunda üretilir, her kanala aynı $h$ ile derinlemesine (depthwise) evrişim uygulanır (`valid`) ve kanallar $L$ ile karıştırılır.
''')
kod(gomulu(
    "4.5 Sentetik gürültü üreticisi (Denklem 2–5)", "",
    [("gurultu/gurultu_modeli.py", "_gm",
      ["SENTETIK_KOSULLAR", "kosul_cekirdegi", "iliskili_alan", "_tensore", "sentetik_gurultulu", "sentetik_ornek_np"],
      {"kosul_cekirdegi": "Denklem (4): koşula göre (h, L): GC → sRGB, PGC → doğrusal alan",
       "iliskili_alan": "Denklem (4): ilişkili alan η = L·(h ⊛ ε)",
       "sentetik_gurultulu": "Denklem (2) G, (3) PG, (4) GC/PGC, (5) niceleme",
       "sentetik_ornek_np": "Numpy sarmalayıcı (şekiller ve analiz için)"})]))

kod(r'''
# Aynı temiz kırpıntıda gerçek ve dört sentetik gürültü (sonuclar/sekiller/sekil04, betikler/06_sekiller.py ile aynı kod)
goster(sekiller06.sekil4(PARAMS, meta_i, NB_SEKIL), genislik=850)
display(Markdown("**Şekil 4.3.** Aynı temiz kırpıntıda gerçek gürültü ve görüntünün kendi parametreleriyle üretilen G, GC, PG, PGC "
                 "gürültüleri; alt satır artık $n = y - x$ (aynı ölçek)."))

# Güç denetimi: koşullar gürültünün gücünde değil yapısında ayrışmalı → sentetik/gerçek artık std oranı ≈ 1
_adlar = BOLUNME["egitim"][:20]
_diz = goruntu_parametre_dizileri(PARAMS, _adlar)
oranlar = {k: [] for k in SENTETIK_KOSULLAR}
for i, _ad in enumerate(_adlar):
    g8, t8, _ = egitim_yamalari([_ad])
    g8, t8 = g8[:20], t8[:20]
    _gercek_std = (to_float(g8) - to_float(t8)).std()
    for k in SENTETIK_KOSULLAR:
        _h, _L = kosul_cekirdegi(PARAMS, k)
        _y = sentetik_ornek_np(t8, k, sigma=_diz["sigma"][i], a=_diz["a"][i], b=_diz["b"][i], h=_h, L=_L, tohum=i)
        oranlar[k].append(float((_y - to_float(t8)).std() / _gercek_std))
guc = pd.DataFrame({k: {"ortanca": np.median(v), "Ç1": np.percentile(v, 25), "Ç3": np.percentile(v, 75)}
                    for k, v in oranlar.items()}).T
guc.index.name = "koşul"
display(Markdown("**Tablo 4.2.** Sentetik / gerçek artık standart sapma oranı (20 eğitim görüntüsü × 20 yama; ≈ 1 beklenir)"))
md_tablo(guc, 3)
''')

md(r'''
### 4.6 DnCNN ve kayıp, Denklem (9)
Mimari: Conv(3→64)+ReLU, $(D-2)\times$[Conv(64→64)+BN+ReLU], Conv(64→3); bütün çekirdekler 3×3, dolgu 1. Ağ gürültüyü (artığı) tahmin
eder: $\hat x = y - f_\theta(y)$. He başlatması; **son evrişim sıfırla başlatılır** (sapma 1), böylece eğitim $\hat x = y$ kimlik eşlemesinden
başlar. Sapma (bias) yalnız ilk ve son evrişimde vardır; BN'li ara evrişimlerde BN zaten kaydırma içerir (sapma 4). Kayıp (9),
`egit()` içinde `F.mse_loss(model.artik(y), y - x)` satırıdır (Bölüm 5); $1/2$ çarpanı optimizasyonu değiştirmediği için MSE kullanılır.
''')
kod(gomulu(
    "4.6 DnCNN (Denklem 9), parametre ve işlem sayısı",
    "import gurultu.model as _model",
    [("gurultu/model.py", "_model", ["DnCNN", "parametre_sayisi", "mac_sayisi", "kayittan_yukle"],
      {"DnCNN": "Denklem (9): DnCNN, artık öğrenme x̂ = y − f_θ(y)",
       "mac_sayisi": "Karmaşıklık: O(H·W·k²·C²·D) çarp-topla",
       "kayittan_yukle": "Eğitilmiş modeli (.pt) yükleme"})],
    son=r'''
_kar = pd.DataFrame.from_dict({f"DnCNN-{D}": {"parametre": parametre_sayisi(DnCNN(D)),
                                              "GMAC / 256×256 blok": mac_sayisi(D, 64, 256, 256) / 1e9,
                                              "GMAC / 12 MP fotoğraf": mac_sayisi(D, 64, 3024, 4032) / 1e9}
                               for D in (17, 8)}, orient="index")
display(Markdown("**Tablo 4.3.** Model boyutu ve çıkarım maliyeti (analitik)"))
md_tablo(_kar, 1)
# Kayıp (9) başlangıçta: son katman sıfır → f_θ(y) = 0, x̂ = y ve kayıp = girdinin MSE'si
_m = DnCNN(17).eval()
_g8, _t8, _ = egitim_yamalari([BOLUNME["egitim"][1]])
_y = torch.from_numpy(to_float(_g8[:16])).permute(0, 3, 1, 2)
_x = torch.from_numpy(to_float(_t8[:16])).permute(0, 3, 1, 2)
with torch.no_grad():
    assert torch.equal(_m(_y), _y), "başlangıçta kimlik eşlemesi beklenir"
    _kayip = F.mse_loss(_m.artik(_y), _y - _x)                    # (9)
assert torch.allclose(_kayip, F.mse_loss(_y, _x))
print(f"(9) Başlangıç kaybı = {_kayip.item():.3e} = girdinin MSE'si (kimlik eşlemesi); "
      f"girdi PSNR {tr(10 * math.log10(1 / _kayip.item()))} dB")'''))

# =============================================================================== 5
md(r'''
## 5. Eğitim
**Algoritma 1** (`egit`): eğitim yamaları belleğe alınır; her adımda numpy üreteciyle (tohum) $B$ yama ve her biri için bir dihedral kod
seçilir. Sentetik koşullarda gürültü cihazda, yamanın kaynak görüntüsünün parametreleriyle (2)–(5) üretilir; Gerçek koşulunda kayıtlı
SIDD gürültülü yaması kullanılır. Çift birlikte döndürülür, kayıp (9) hesaplanır, Adam adımı ve kosinüs öğrenme oranı güncellemesi yapılır.
Her 50 adımda eğitim kaybı, her 400 adımda doğrulama sahnesinin sabit 48 bloğunda PSNR kaydedilir. **Model seçimi yoktur; son ağırlıklar
kullanılır** (doğrulama yalnız öğrenme eğrisi içindir).

| Hiperparametre | Değer |
|---|---|
| Mimari | DnCNN-17 (558 403 parametre); derinlik ablasyonunda DnCNN-8 (225 475) |
| Girdi | 64×64 yama, yığın 32; 101 eğitim görüntüsünden 30 300 yama |
| Adım | 8000 (256 000 yama ≈ 8,4 dönem) |
| Optimizasyon | Adam, $\eta_0 = 3\cdot10^{-4}$, kosinüs takvimi ($\eta_{min} = 10^{-5}$) |
| Kayıp | (9): $\mathrm{MSE}(f_\theta(y),\, y - x)$ |
| Artırma | rastgele dihedral (8), çiftin iki üyesine aynı |
| Başlatma | He; son evrişim sıfır |
| Deneyler | 5 koşul × 3 tohum (DnCNN-17) + 2 koşul × 3 tohum (DnCNN-8) = 21 model |
| Donanım | MacBook Air M4, MPS, fp32; DnCNN-17 ≈ 45 dk, DnCNN-8 ≈ 17 dk; toplam ≈ 13 saat |

**Uygulamada tasarımdan sapmalar (7 Aralık 2026, kesin).**
1. **DnCNN son evrişimi sıfırla başlatılır** (diğerleri He). He ile başlatılan son katman başlangıçta std ≈ 0,159 artık üretiyordu (gerçek
   gürültü std ≈ 0,054); kayıp ilk adımlarda kimlik kaybının ≈ 24 katıydı ve 300 adımda kimlik düzeyinin altına inmedi. Sıfır başlatmayla
   başlangıçta $\hat x = y$ olur.
2. **Öğrenme oranı $3\cdot10^{-4}$** (tasarımda $10^{-3}$), Adam + kosinüs ($\eta_{min} = 10^{-5}$). $10^{-3}$'te ağ "sıfır artık" düzlüğünde uzun
   süre kalıyordu (Gerçek, 1000 adım: $10^{-3}$ → 32,57 dB, $3\cdot10^{-4}$ → 34,08 dB doğrulama).
3. **Adım sayısı 8000** (yığın 32, yama 64 → 256 000 yama ≈ 8,4 dönem). 1000 adımda doğrulama PSNR'ı hâlâ hızla artıyordu.
   fp16 ve channels_last hızlandırmadı.
4. Sapma (bias) yalnız ilk ve son evrişimde; BN'li ara evrişimlerde yok (BN zaten kaydırma içerir).
5. Sentetik koşullarda önce gürültü eklenir, sonra gürültülü/temiz çift birlikte dihedral artırılır.
6. Öz-ilinti ve kanal korelasyonu kırpılmış pikseller maskelenerek hesaplanır; NNLS satırları $\sqrt{\text{kutu sayısı}}$ ile ağırlıklıdır.
7. Doğrulama eğrisi: 19 doğrulama görüntüsünden sırayla seçilen 48 blok (yalnız öğrenme eğrisi için; model seçimi yok, son ağırlıklar).
8. Klasik yöntem ayarı: ilk ızgara $k \in [0{,}25;\,3]$, Wiener $w \in \{3, 5, 7\}$; seçilen değer üst sınırdaysa ızgara bir kez genişletilir
   ($k \in \{3{,}5, …, 12\}$, $w \in \{9, 11, 13, 15, 19\}$). Seçilenler (sahne 6, 304 blok): Wiener $k = 4$, $w = 11$ (36,70 dB); TV $k = 8$
   (37,33 dB, ızgara 280/304 blokluk sabit tohumlu alt kümede); NLM $k = 3{,}5$ (35,18 dB). Girdi 27,83 dB. $\hat\sigma$: `estimate_sigma`
   algoritması (db2 HH, MAD/0,6745) NumPy ile. Wiener kenarı yansımalı dolgu.
9. Metrikten önce bütün çıktılar 8 bite nicelenir (5); PSNR en fazla 100 dB'e kırpılır.
''')

kod(gomulu(
    "5.1 Eğitim döngüsü (Algoritma 1, kayıp Denklem 9)",
    "from gurultu.gurultu_modeli import PARAMETRE_DOSYASI, goruntu_parametre_dizileri, parametreleri_yukle\n"
    "from gurultu.veri import SONUC, bloklar, bolunme_yukle, egitim_yamalari",
    [("gurultu/egitim.py", "_egitim",
      ["KOSULLAR", "VARSAYILAN_KESINLIK", "VARSAYILAN_KANALLAR_SON", "VARSAYILAN_LR", "VARSAYILAN_ADIM", "KAYIP_HER",
       "DOGRULAMA_BLOK", "tohumla", "kosul_adi", "model_yolu", "log_yolu", "_esitle", "dogrulama_secimi",
       "dogrulama_psnr", "_u8_nchw", "_json_yaz", "egit"],
      {"tohumla": "Tekrar üretilebilirlik: random, numpy, torch tohumları",
       "dogrulama_secimi": "Doğrulama eğrisi için sabit 48 blok (sapma 7)",
       "dogrulama_psnr": "Denklem (10): doğrulama PSNR'ı (öğrenme eğrisi)",
       "egit": "Algoritma 1: DnCNN eğitimi; kayıp (9) = MSE(f_θ(y), y − x), Adam + kosinüs"})]))

kod(r'''
# 5.2 Eğitilmiş modeller: 15 × DnCNN-17 (5 koşul × 3 tohum) + 6 × DnCNN-8 (G, Gerçek × 3 tohum)
TOHUMLAR = (0, 1, 2)
BEKLENEN_MODELLER = [(k, 17, s_) for s_ in TOHUMLAR for k in KOSULLAR] + \
                    [(k, 8, s_) for s_ in TOHUMLAR for k in ("G", "Gercek")]

def eksik_modeller():
    return [(k, d, s_) for k, d, s_ in BEKLENEN_MODELLER if not model_yolu(k, d, s_, MODEL_KLASORU).exists()]

if not HIZLI and eksik_modeller():
    if CIHAZ == "cpu":
        print("UYARI: TAM kip CPU'da; 21 eğitim günler sürer. GPU (MPS/CUDA) önerilir.")
    YAMALAR = egitim_yamalari(BOLUNME["egitim"])          # bir kez belleğe alınır (≈ 0,75 GB)
    for k, d, s_ in eksik_modeller():                       # sıra tohum dışta: yarıda kalsa da tamamlanan tohumlar tam olur
        print(f"TAM kip: {kosul_adi(k, d, s_)} eğitiliyor ({VARSAYILAN_ADIM} adım, {CIHAZ}) ...", flush=True)
        egit(k, derinlik=d, tohum=s_, adim=VARSAYILAN_ADIM, cihaz=CIHAZ, model_klasoru=MODEL_KLASORU,
             log_klasoru=LOG_KLASORU, bolunme=BOLUNME, parametreler=PARAMS, yamalar=YAMALAR)
    del YAMALAR

envanter = pd.DataFrame(
    {f"tohum {s_}": {f"{k} (D={d})": ("var" if model_yolu(k, d, s_, MODEL_KLASORU).exists() else "—")
                     for k, d in [(k, 17) for k in KOSULLAR] + [("G", 8), ("Gercek", 8)]} for s_ in TOHUMLAR})
envanter.index.name = "model"
display(Markdown(f"**Tablo 5.1.** Model dosyaları ({MODEL_KLASORU.name}/; {len(BEKLENEN_MODELLER) - len(eksik_modeller())}"
                 f"/{len(BEKLENEN_MODELLER)} var)"))
md_tablo(envanter)
if eksik_modeller():
    eksik(f"{len(eksik_modeller())} model dosyası (ör. {kosul_adi(*eksik_modeller()[0])}.pt)",
          "bash betikler/03_kuyruk.sh (21 eğitim ≈ 13 saat, MPS; var olanlar atlanır) ya da HIZLI = False. "
          "Eksik modellere ait sonuçlar atlanır.")
''')

kod(r'''
# 5.3 Eğitim döngüsünün çalıştığının gösterimi: kısa bir CPU eğitimi (HIZLI kip; diske yazılmaz)
# Asıl deneylerle aynı egit() fonksiyonu; yalnız adım, yığın ve derinlik küçültüldü (PGC koşulu, DnCNN-8, 100 adım).
if HIZLI:
    set_seed(SEED)
    kisa = egit("PGC", derinlik=8, tohum=SEED, adim=100, yigin=8, cihaz="cpu", val_her=50, kaydet=False,
                bolunme=BOLUNME, parametreler=PARAMS)
    k0, k1 = kisa["kayip_egrisi"]["kayip"][0], kisa["kayip_egrisi"]["kayip"][-1]
    assert np.isfinite(k1) and k1 < k0, "kısa eğitimde kayıp düşmeli"
    assert kisa["model"](torch.zeros(1, 3, 8, 8)).shape == (1, 3, 8, 8)
    print(f"Kayıp (50 adım ortalaması): {k0:.3e} → {k1:.3e} (%{tr(100 * (1 - k1 / k0), 0)} düşüş); doğrulama PSNR: "
          + " → ".join(tr(p) for p in kisa["dogrulama_egrisi"]["psnr"]) + f" dB (girdi {tr(kisa['dogrulama_girdi_psnr'])} dB)")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 2.8))
    a1.plot(kisa["kayip_egrisi"]["adim"], kisa["kayip_egrisi"]["kayip"], marker="o", color="#f2a600")
    a1.set_xlabel("adım"); a1.set_ylabel("eğitim kaybı (MSE)"); a1.set_title("Kısa eğitim: kayıp")
    a2.plot(kisa["dogrulama_egrisi"]["adim"], kisa["dogrulama_egrisi"]["psnr"], marker="o", color="#f2a600", label="DnCNN-8, PGC")
    a2.axhline(kisa["dogrulama_girdi_psnr"], color="grey", ls=":", label="gürültülü girdi")
    a2.set_xlabel("adım"); a2.set_ylabel("doğrulama PSNR (dB)"); a2.set_title("Kısa eğitim: doğrulama"); a2.legend(fontsize=8)
    fig.suptitle("Şekil 5.1. Eğitim döngüsünün kısa CPU gösterimi (100 adım, yığın 8)", fontsize=10)
    fig.tight_layout()
    sekil_goster(fig)
    del kisa
else:
    print("TAM kipte eğitimin kendisi 5.2'de yapıldı; kısa gösterim atlandı.")
''')

kod(r'''
# 5.4 Öğrenme eğrileri: sonuclar/loglar/egitim_*.json (tohum ortalaması ± std)
from gurultu.analiz import _sirala, gorunen_ad

LOGLAR = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(LOG_KLASORU.glob("egitim_*_d*_s*.json"))]
if not LOGLAR:
    eksik(f"eğitim logları ({LOG_KLASORU.name}/egitim_*.json)", "eğitimler bitince oluşur (bash betikler/03_kuyruk.sh).")
else:
    goster(sekiller06.sekil5(LOG_KLASORU, NB_SEKIL))
    display(Markdown("**Şekil 5.2.** Eğitim kaybı ve doğrulama PSNR'ı; çizgi tohum ortalaması, gölge ± std (sabit 48 doğrulama bloğu)."))
    _lg = pd.DataFrame([{"model": lg["kosul"] if lg["derinlik"] == 17 else f"{lg['kosul']}_d{lg['derinlik']}",
                         "tohum": lg["tohum"], "son_psnr": lg["son_dogrulama_psnr"], "dk": lg["toplam_sn"] / 60,
                         "ms": lg["adim_basina_ms"], "girdi": lg["dogrulama_girdi_psnr"]} for lg in LOGLAR])
    _ozet = _lg.groupby("model", sort=False).agg(n=("tohum", "size"), ort=("son_psnr", "mean"), std=("son_psnr", "std"),
                                                 dk=("dk", "mean"), ms=("ms", "mean"))
    _ozet["son doğrulama PSNR (dB)"] = [f"{tr(o)} ± {tr(s_)}" for o, s_ in zip(_ozet["ort"], _ozet["std"])]
    _ozet = _ozet.rename(columns={"n": "tohum sayısı", "dk": "süre (dk)", "ms": "ms/adım"})[
        ["tohum sayısı", "son doğrulama PSNR (dB)", "süre (dk)", "ms/adım"]].reindex(_sirala(_ozet.index))
    _ozet.index = [gorunen_ad(e) for e in _ozet.index]; _ozet.index.name = "model"
    display(Markdown(f"**Tablo 5.2.** Eğitim özeti (doğrulama girdi PSNR'ı {tr(_lg['girdi'].mean())} dB; "
                     f"toplam eğitim süresi {tr(_lg['dk'].sum() / 60, 1)} saat)"))
    md_tablo(_ozet, {"süre (dk)": 1, "ms/adım": 0})
''')

# =============================================================================== 6
md(r'''
## 6. Değerlendirme (≥ 3 tohum, ortalama ± std)
**Protokol.** Test kümesi: sahne 7 ve 8, 40 görüntü × 16 blok = 640 blok (256×256). Her yöntemin çıktısı 8 bite nicelenir (5), blok
başına PSNR ve SSIM (10) ile süre ölçülür. Özet: blok → görüntü ortalaması → tohum başına test ortalaması → **3 tohum üzerinden
ortalama ± std** (örneklem std, ddof = 1). Klasik yöntemler deterministiktir: tek çalıştırma, std = 0 (†). İstatistiksel sınama:
görüntü başına (blok ve tohum ortalamalı) PSNR üzerinde eşleştirilmiş iki yönlü **Wilcoxon** işaretli sıralar testi, **Holm**
düzeltmesi ($\alpha = 0{,}05$). **Açık kapama oranı** (12), görüntüler yeniden örneklenerek (bootstrap, 2000) %95 güven aralığıyla.

HIZLI kipte sonuçlar `sonuclar/test_sonuclari.csv` dosyasından okunur; birkaç test bloğunda notebook koduyla yeniden hesaplanıp CSV
ile aynı olduğu `assert` ile gösterilir. Tablolar notebook'ta yeniden hesaplanır ve `betikler/05_degerlendir.py`'nin yazdığı
tablolarla karşılaştırılır.
''')

kod(gomulu(
    "6.1 Özet tablo (ortalama ± std), Wilcoxon + Holm, açık kapama oranı (Denklem 12)",
    "from scipy import stats\n"
    "from gurultu.analiz import (CIFTLER, GIRDI, _ozellik_sutunlari, _sirala, etiket_normalle, gorunen_ad,\n"
    "                            goruntu_ortalamalari, goruntu_tohum_ortalamasi)\nimport gurultu.analiz as _analiz",
    [("gurultu/analiz.py", "_analiz", ["ozet_tablo", "holm_duzelt", "wilcoxon_tablosu", "acik_kapama"],
      {"ozet_tablo": "Görüntü ortalaması → tohum ortalaması ± std (≥ 3 tohum)",
       "holm_duzelt": "Holm–Bonferroni düzeltmesi",
       "wilcoxon_tablosu": "Eşleştirilmiş iki yönlü Wilcoxon (birim: test görüntüsü) + Holm",
       "acik_kapama": "Denklem (12): açık kapama oranı + bootstrap %95 güven aralığı"})]))

kod(r'''
# 6.2 Test değerlendirmesi: TAM kipte betikler/05_degerlendir.py; HIZLI kipte kayıtlı CSV
CSV_YOLU = SONUC_KLASORU / "test_sonuclari.csv"
if not HIZLI:
    _modeller = [p for p in MODEL_KLASORU.glob("*.pt")]
    if not CSV_YOLU.exists() or (_modeller and max(p.stat().st_mtime for p in _modeller) > CSV_YOLU.stat().st_mtime):
        print(f"TAM kip: test değerlendirmesi yapılıyor ({CIHAZ}, ≈ 15 dk) ...")
        assert betik_calistir([sys.executable, "betikler/05_degerlendir.py", "--model-klasoru", str(MODEL_KLASORU),
                               "--klasik-ayar", str(KLASIK_AYAR_DOSYASI), "--cikti", str(SONUC_KLASORU),
                               "--cihaz", CIHAZ], her=0, son=30) == 0
SONUCLAR = sonuclari_oku()
if SONUCLAR is None:
    eksik(f"{CSV_YOLU.name}", "python betikler/05_degerlendir.py (≈ 15 dk, GPU) ya da HIZLI = False. Bölüm 6–8'in sonuç "
          "gerektiren adımları atlanıyor.")
else:
    ETIKETLER = set(SONUCLAR["etiket"])
    print(f"{CSV_YOLU.name}: {len(SONUCLAR)} satır; {SONUCLAR['goruntu'].nunique()} test görüntüsü, "
          f"{len(SONUCLAR[SONUCLAR.etiket == 'Girdi'])} blok; yöntemler: {', '.join(_sirala(ETIKETLER))}")
    _bilgi = SONUC_KLASORU / "degerlendirme_bilgi.json"
    if _bilgi.exists():
        _b = json.loads(_bilgi.read_text(encoding="utf-8"))
        print(f"Değerlendirme: {_b['olusturma']}, DnCNN cihazı {_b['cihaz_dncnn']}, {len(_b['modeller_bulunan'])} model"
              + (f"; eksik: {', '.join(_b['modeller_eksik'])}" if _b["modeller_eksik"] else ""))
''')

kod(r'''
# 6.3 Yeniden hesaplama denetimi: bir DnCNN modeli birkaç test bloğunda notebook koduyla yeniden çalıştırılır
if SONUCLAR is not None:
    _dn = SONUCLAR[SONUCLAR.yontem == "DnCNN"]
    _tercih = [("Gercek", 17, 0), ("PGC", 17, 0), *[(r_.kosul, r_.derinlik, r_.tohum) for r_ in
                                                    _dn[["kosul", "derinlik", "tohum"]].drop_duplicates().itertuples()]]
    _secim = next(((k, d, s_) for k, d, s_ in _tercih if model_yolu(k, d, s_, MODEL_KLASORU).exists()
                   and len(_dn[(_dn.kosul == k) & (_dn.derinlik == d) & (_dn.tohum == s_)])), None)
    if _secim is None:
        eksik("CSV'de sonucu olan bir DnCNN model dosyası", "model dosyalarını sonuclar/modeller/ altına koyun.")
    else:
        k, d, s_ = _secim
        net = kayittan_yukle(model_yolu(k, d, s_, MODEL_KLASORU), CIHAZ)
        satir = _dn[(_dn.kosul == k) & (_dn.derinlik == d) & (_dn.tohum == s_)]
        farklar, kazanc = [], []
        for _ad in sorted(satir["goruntu"].unique())[:3]:
            g8, t8, _ = bloklar([_ad])
            for b_ in sorted(satir.loc[satir.goruntu == _ad, "blok"])[:3]:
                y_t = torch.from_numpy(to_float(g8[b_])).permute(2, 0, 1)[None].to(CIHAZ)
                with torch.no_grad():
                    x_hat = nicemle(net(y_t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy())     # (9) → (5)
                x_b = to_float(t8[b_])
                kayit = satir[(satir.goruntu == _ad) & (satir.blok == b_)].iloc[0]
                farklar.append((abs(psnr(x_hat, x_b) - kayit["psnr"]), abs(ssim(x_hat, x_b) - kayit["ssim"])))
                kazanc.append(psnr(x_hat, x_b) - psnr(to_float(g8[b_]), x_b))
        farklar = np.array(farklar)
        # CSV GPU'da (MPS) üretildiyse 8 bit nicelemede tek tük piksel yuvarlaması değişebilir → küçük tolerans
        assert farklar[:, 0].max() < 5e-3 and farklar[:, 1].max() < 5e-4, f"CSV ile uyuşmuyor: {farklar.max(0)}"
        print(f"Yeniden hesaplama denetimi geçti: {kosul_adi(k, d, s_)}, {len(farklar)} test bloğu ({CIHAZ}); CSV'ye göre en büyük fark "
              f"PSNR {farklar[:, 0].max():.1e} dB, SSIM {farklar[:, 1].max():.1e}; ortalama kazanç {tr(np.mean(kazanc))} dB.")
        del net
''')

kod(r'''
# 6.4 Özet tablo: ortalama ± std (3 tohum) ve betik çıktısıyla karşılaştırma
def betik_tablosuyla_karsilastir(hesaplanan: pd.DataFrame, dosya: str, anahtar: list[str], sutunlar: list[str], tol: float):
    """Notebook'ta hesaplanan tabloyu betikler/05_degerlendir.py'nin yazdığı CSV ile karşılaştırır (dosya varsa)."""
    yol = TABLO_KLASORU / dosya
    if not yol.exists():
        print(f"(Karşılaştırma atlandı: {dosya} yok.)")
        return
    kayit = pd.read_csv(yol, keep_default_na=False, na_values=[""])
    birlesik = hesaplanan[anahtar + sutunlar].merge(kayit[anahtar + sutunlar], on=anahtar, suffixes=("", "_dosya"))
    assert len(birlesik) == len(hesaplanan) == len(kayit), f"{dosya}: satırlar uyuşmuyor"
    for c in sutunlar:
        np.testing.assert_allclose(birlesik[c].astype(float), birlesik[c + "_dosya"].astype(float), rtol=1e-5, atol=tol,
                                   equal_nan=True, err_msg=f"{dosya}: {c}")
    print(f"Doğrulandı: notebook'ta hesaplanan tablo {yol.relative_to(SONUC_KLASORU)} ile aynı ({len(birlesik)} satır).")

if SONUCLAR is not None:
    from gurultu.analiz import ozet_tablo_metin, wilcoxon_tablosu_metin
    OZET = ozet_tablo(SONUCLAR)
    display(Markdown(f"**Tablo 6.1.** Test sonuçları ({SONUCLAR['goruntu'].nunique()} görüntü). PSNR ve SSIM: görüntü ortalaması → "
                     "tohum ortalaması ± tohumlar arası std; kazanç girdiye göre; süre blok başına medyan (DnCNN: değerlendirme "
                     "cihazı, klasik: CPU, σ̂ dahil)."))
    display(Markdown(ozet_tablo_metin(OZET)))
    betik_tablosuyla_karsilastir(OZET, "ozet_tablo.csv", ["etiket"], ["psnr_ort", "psnr_std", "ssim_ort", "ssim_std"], 1e-5)
    _ts = goruntu_ortalamalari(SONUCLAR)
    _ts = _ts[_ts.yontem == "DnCNN"].groupby(["etiket", "tohum"])["psnr"].mean().unstack("tohum")
    _ts = _ts.reindex([e for e in _sirala(_ts.index)])
    _ts.index = [gorunen_ad(e) for e in _ts.index]; _ts.index.name = "model"
    _ts.columns = [f"tohum {c}" for c in _ts.columns]
    display(Markdown("**Tablo 6.2.** Tohum başına test PSNR'ı (dB); ± std bu sütunlardan hesaplanır."))
    md_tablo(_ts)
''')

kod(r'''
# 6.5 Wilcoxon + Holm ve açık kapama oranı (12)
if SONUCLAR is not None:
    with warnings.catch_warnings(record=True) as _uyarilar:
        warnings.simplefilter("always")
        WIL = wilcoxon_tablosu(SONUCLAR, CIFTLER)
    for u in _uyarilar:
        print("UYARI:", u.message)
    display(Markdown("**Tablo 6.3.** Eşleştirilmiş Wilcoxon testleri (A – B; birim: test görüntüsü)"))
    display(Markdown(wilcoxon_tablosu_metin(WIL)))
    betik_tablosuyla_karsilastir(WIL[WIL["n"] > 0], "wilcoxon.csv", ["A", "B"], ["medyan_fark", "p", "p_holm"], 1e-6)

    ACIK = acik_kapama(OZET, SONUCLAR)
    if len(ACIK):
        _a = ACIK.set_index("ad")[["psnr_M", "acik_db", "oran", "ga_alt", "ga_ust"]].copy()
        _a["oran (%95 GA)"] = [f"{tr(o)} [{tr(lo)}; {tr(hi)}]" for o, lo, hi in zip(_a.oran, _a.ga_alt, _a.ga_ust)]
        _a = _a.rename(columns={"psnr_M": "PSNR_M (dB)", "acik_db": "açık Gerçek − G (dB)"})[
            ["PSNR_M (dB)", "açık Gerçek − G (dB)", "oran (%95 GA)"]]
        _a.index.name = "model M"
        display(Markdown(f"**Tablo 6.4.** Açık kapama oranı (12): 0 → DnCNN-G ile aynı, 1 → DnCNN-Gerçek ile aynı "
                         f"(PSNR_G = {tr(ACIK.psnr_G.iloc[0])} dB, PSNR_Gerçek = {tr(ACIK.psnr_Gercek.iloc[0])} dB)."))
        md_tablo(_a)
        betik_tablosuyla_karsilastir(ACIK, "acik_kapama.csv", ["kosul"], ["oran", "ga_alt", "ga_ust"], 1e-5)
    else:
        eksik("açık kapama oranı için DnCNN-G ve DnCNN-Gerçek sonuçları", "iki modelin de eğitilip değerlendirilmesi gerekir.")
''')

kod(r'''
# 6.6 Şekiller: sonuç çubukları ve nitel karşılaştırma (sekil06 ve sekil08 ile aynı kod; sekil08 raporda Şekil 3)
if SONUCLAR is not None:
    goster(cizim.sekil_sonuclar(OZET, NB_SEKIL))
    display(Markdown("**Şekil 6.1.** Test kümesinde girdiye göre PSNR ve SSIM kazancı; hata çubukları 3 tohum arası std."))
    MODELLER = sekiller06._modeller(MODEL_KLASORU, CIHAZ) if MODEL_KLASORU.exists() else {}
    if MODELLER:
        goster(sekiller06.sekil8(SONUCLAR, meta_i, MODELLER, KLASIK_PARAM, CIHAZ, NB_SEKIL), genislik=850)
        display(Markdown("**Şekil 6.2.** İki test bloğunda bütün yöntemler (panel altı PSNR / SSIM; DnCNN tohum 0)."))
    else:
        eksik("model dosyaları (nitel karşılaştırma)", "bash betikler/03_kuyruk.sh")
''')

# =============================================================================== 7
md(r'''
## 7. Ablasyon çalışması
İki ablasyon aynı veri, aynı tohumlar ve aynı adım sayısıyla yapılır:

1. **Gürültü modeli bileşenleri (2×2).** G → PG sinyale bağımlı varyansı, G → GC uzamsal/kanal ilişkisini, PGC ikisini birden ekler.
   Ana etkiler ve etkileşim tohum düzeyinde eşleştirilerek (aynı tohum = aynı başlangıç ağırlıkları ve aynı yama dizisi) hesaplanır.
2. **Model derinliği.** DnCNN-8 ve DnCNN-17, G ve Gerçek koşullarında. Soru: G'nin gerçek gürültüdeki açığı kapasite eksikliğinden mi,
   yanlış gürültü modelinden mi kaynaklanıyor? Açık iki derinlikte de sürüyorsa neden kapasite değil gürültü modelidir.
''')

kod(r'''
# 7.1 Gürültü modeli bileşenleri (2×2)
def _hucre(oz, e):
    return f"{tr(oz.loc[e, 'psnr_ort'])} ± {tr(oz.loc[e, 'psnr_std'])}" if e in oz.index else "—"

if SONUCLAR is not None:
    oz = OZET.set_index("etiket")
    iki_iki = pd.DataFrame({"ilişki yok": [_hucre(oz, "G"), _hucre(oz, "PG")],
                            "uzamsal + kanal ilişkisi": [_hucre(oz, "GC"), _hucre(oz, "PGC")]},
                           index=["sabit varyans (σᵢ)", "sinyale bağlı varyans (aᵢ, bᵢ)"])
    iki_iki.index.name = "varyans modeli"
    display(Markdown("**Tablo 7.1.** 2×2 gürültü modeli ablasyonu, test PSNR (dB, ortalama ± std, 3 tohum). Karşılaştırma: "
                     f"DnCNN-Gerçek {_hucre(oz, 'Gercek')} dB, NLM {_hucre(oz, 'NLM')} dB."))
    md_tablo(iki_iki)
    _g = goruntu_ortalamalari(SONUCLAR)
    TS = _g[_g.yontem == "DnCNN"].groupby(["etiket", "tohum"])["psnr"].mean().unstack("etiket")   # satır: tohum
    tanimlar = {"sinyale bağlılık: ((PG − G) + (PGC − GC)) / 2": (("PG", "G", "PGC", "GC"), lambda t: ((t.PG - t.G) + (t.PGC - t.GC)) / 2),
                "ilişki: ((GC − G) + (PGC − PG)) / 2": (("GC", "G", "PGC", "PG"), lambda t: ((t.GC - t.G) + (t.PGC - t.PG)) / 2),
                "etkileşim: (PGC − PG) − (GC − G)": (("PGC", "PG", "GC", "G"), lambda t: (t.PGC - t.PG) - (t.GC - t.G)),
                "toplam: PGC − G": (("PGC", "G"), lambda t: t.PGC - t.G),
                "kalan açık: Gerçek − PGC": (("Gercek", "PGC"), lambda t: t.Gercek - t.PGC)}
    etkiler = {}
    for ad_, (gerekli, fn) in tanimlar.items():
        if all(e in TS.columns for e in gerekli):
            v = fn(TS).dropna()
            etkiler[ad_] = {"etki (dB)": f"{tr(v.mean())} ± {tr(v.std(ddof=1)) if len(v) > 1 else '–'}", "tohum": len(v)}
    if etkiler:
        _e = pd.DataFrame(etkiler).T; _e.index.name = "etki"
        display(Markdown("**Tablo 7.2.** Bileşen etkileri (tohum düzeyinde eşleştirilmiş fark; ortalama ± std)"))
        md_tablo(_e)
    _w = WIL[WIL.A.isin(["PG", "GC", "PGC", "Gercek"]) & WIL.B.isin(["G", "PG", "GC", "PGC"])]
    if len(_w):
        display(Markdown("Bu karşılaştırmaların Wilcoxon + Holm sonuçları Tablo 6.3'te (satırlar: "
                         + ", ".join(f"{gorunen_ad(a)} – {gorunen_ad(b)}" for a, b in zip(_w.A, _w.B)) + ")."))
    if all(e in oz.index for e in ("G", "GC", "PG", "PGC")):
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for iliski, (e0, e1), stil in (("ilişki yok", ("G", "PG"), "-"), ("uzamsal + kanal ilişkisi", ("GC", "PGC"), "--")):
            ax.errorbar([0, 1], [oz.loc[e0, "psnr_ort"], oz.loc[e1, "psnr_ort"]],
                        yerr=[np.nan_to_num(oz.loc[e0, "psnr_std"]), np.nan_to_num(oz.loc[e1, "psnr_std"])],
                        marker="o", ls=stil, capsize=3, label=iliski)
        ax.axhline(oz.loc["Gercek", "psnr_ort"], color=cizim.RENK["Gercek"], lw=1.2, label="DnCNN-Gerçek") if "Gercek" in oz.index else None
        ax.set_xticks([0, 1], ["sabit varyans", "sinyale bağlı"]); ax.set_ylabel("test PSNR (dB)"); ax.set_xlim(-0.3, 1.3)
        ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)
        ax.set_title("Şekil 7.1. 2×2 etkileşim grafiği", fontsize=10)
        sekil_goster(fig)
''')

kod(r'''
# 7.2 Derinlik ablasyonu: DnCNN-8 ve DnCNN-17 (G ve Gerçek)
if SONUCLAR is not None:
    satirlar = []
    for kosul in ("G", "Gercek"):
        for D, et in ((17, kosul), (8, f"{kosul}_d8")):
            if et not in oz.index:
                continue
            satir = {"model": f"{gorunen_ad(kosul)} (D={D})", "PSNR (dB)": f"{tr(oz.loc[et, 'psnr_ort'])} ± {tr(oz.loc[et, 'psnr_std'])}",
                     "SSIM": f"{tr(oz.loc[et, 'ssim_ort'], 4)} ± {tr(oz.loc[et, 'ssim_std'], 4)}",
                     "parametre": parametre_sayisi(DnCNN(D)), "GMAC/blok": mac_sayisi(D, 64, 256, 256) / 1e9,
                     "süre (ms/blok)": oz.loc[et, "sure_ms_medyan"]}
            if D == 8 and kosul in oz.index:
                satir["D=8 − D=17 (dB)"] = tr(oz.loc[et, "psnr_ort"] - oz.loc[kosul, "psnr_ort"])
                w = WIL[(WIL.A == et) & (WIL.B == kosul)]
                satir["p (Holm)"] = tr(w["p_holm"].iloc[0], 3) if len(w) and np.isfinite(w["p_holm"].iloc[0]) else "–"
            satirlar.append(satir)
    if satirlar:
        derinlik = pd.DataFrame(satirlar).set_index("model").fillna("")
        display(Markdown("**Tablo 7.3.** Derinlik ablasyonu (ortalama ± std, 3 tohum; süre değerlendirme cihazında, medyan)"))
        md_tablo(derinlik, {"GMAC/blok": 1, "süre (ms/blok)": 1})
    if all(e in oz.index for e in ("G", "Gercek", "G_d8", "Gercek_d8")):
        a17 = oz.loc["Gercek", "psnr_ort"] - oz.loc["G", "psnr_ort"]
        a8 = oz.loc["Gercek_d8", "psnr_ort"] - oz.loc["G_d8", "psnr_ort"]
        print(f"Sentetik–gerçek açığı (Gerçek − G): D=17'de {tr(a17)} dB, D=8'de {tr(a8)} dB. "
              + ("Açık iki derinlikte de büyük ölçüde sürüyor: kaynağı kapasite değil, gürültü modelidir."
                 if a8 > 0 and a17 > 0 and abs(a17 - a8) < 0.5 * max(a17, a8) else
                 "Açığın büyüklüğü derinlikle belirgin biçimde değişiyor; kapasite de rol oynuyor."))
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        for i, kosul in enumerate(("G", "Gercek")):
            for j, (D, et) in enumerate(((8, f"{kosul}_d8"), (17, kosul))):
                ax.bar(i + (j - 0.5) * 0.36, oz.loc[et, "psnr_ort"], 0.34, yerr=np.nan_to_num(oz.loc[et, "psnr_std"]),
                       color=cizim.renk(et), hatch="////" if D == 8 else None, edgecolor="white", capsize=3,
                       label=f"D = {D}" if i == 0 else None)
        ax.set_xticks([0, 1], ["DnCNN-G", "DnCNN-Gerçek"]); ax.set_ylabel("test PSNR (dB)")
        lo = min(oz.loc[e, "psnr_ort"] for e in ("G", "G_d8", "Gercek", "Gercek_d8"))
        ax.set_ylim(lo - 2, None); ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)
        ax.set_title("Şekil 7.2. Derinlik ablasyonu (taralı: D = 8)", fontsize=10)
        sekil_goster(fig)
''')

# =============================================================================== 8
md(r'''
## 8. Başarısızlık analizi
En kötü 5 örneği görselleştirin ve nedenlerini not edin.

Önerilen en gerçekçi sentetik model **DnCNN-PGC**'nin test kümesindeki en kötü 5 bloğu (tohum ortalamalı PSNR'ı en düşük bloklar)
girdi, çıktı, temiz referans ve mutlak hata haritasıyla gösterilir. Nedenler verilerden çıkarılır: her blok için temiz görüntünün
parlaklığı (luma), dokusu (Sobel büyüklüğü), kırpılmış piksel oranı, ISO ve girdi gürültü düzeyi, bütün test bloklarının dağılımıyla
karşılaştırılır. Beklenen başarısızlık nedenleri şunlardır:

* **Çok güçlü gürültü (yüksek ISO, düşük ışık):** Girdi PSNR'ı düşük bloklarda mutlak hata büyük kalır; PSNR düşüklüğünün bir kısmı
  yöntemden değil girdinin zorluğundan gelir. Bu yüzden ayrıca girdiye göre **kazancı** en düşük bloklar da listelenir.
* **Yoğun doku ve keskin kenarlar:** Gürültü ile ince ayrıntı ayrılamaz; ağ ayrıntıyı gürültü sanıp düzleştirir ya da gürültüyü
  doku sanıp bırakır. Hata haritasında kenarlar boyunca yoğunlaşan hata bunun işaretidir.
* **Karanlık bölgeler:** Sinyal düşük, gerçek gürültü ise sinyal bağımlı modelin öngördüğünden farklı (ör. okuma gürültüsü, siyah
  düzey kırpması, ISP'nin karanlıkta uyguladığı işlemler) olabilir.
* **Kırpılmış (doygun) pikseller:** Gürültü modeli kırpılmamış pikseller üzerinde kestirildi; bu bölgelerde model geçersizdir.

Ardından hata, temiz parlaklığa (8 eşit aralık) ve dokuya (Sobel büyüklüğünün 8 eşit nicel dilimi) göre ayrıştırılır.
''')

kod(r'''
# 8.1 En kötü 5 blok: tablo ve görselleştirme (sekil09 ile aynı kod; raporda Şekil 5)
from gurultu.analiz import en_kotu_ornekler, luma, sobel_buyuklugu

KOTU_YONTEM = next((e for e in ("PGC", "Gercek", "G", "PG", "GC") if SONUCLAR is not None and e in ETIKETLER), None)
if SONUCLAR is None or KOTU_YONTEM is None:
    eksik("DnCNN test sonuçları", "python betikler/05_degerlendir.py (eğitimler bittikten sonra).")
else:
    if KOTU_YONTEM != "PGC":
        print(f"UYARI: PGC sonucu yok, analiz {gorunen_ad(KOTU_YONTEM)} için yapılıyor.")
    KOTU = en_kotu_ornekler(SONUCLAR, KOTU_YONTEM, n=5, olcut="psnr")
    MODELLER = MODELLER if "MODELLER" in globals() and MODELLER else (
        sekiller06._modeller(MODEL_KLASORU, CIHAZ) if MODEL_KLASORU.exists() else {})
    if KOTU_YONTEM in MODELLER:
        goster(sekiller06.sekil9(SONUCLAR, meta_i, MODELLER, KOTU_YONTEM, CIHAZ, NB_SEKIL), genislik=760)
        display(Markdown(f"**Şekil 8.1.** {gorunen_ad(KOTU_YONTEM)} için en kötü 5 test bloğu: girdi, çıktı (tohum 0), temiz ve "
                         "mutlak hata |x̂ − x| (bütün satırlarda ortak ölçek)."))
    else:
        eksik(f"{KOTU_YONTEM} model dosyası (görselleştirme)", "bash betikler/03_kuyruk.sh")
''')

kod(r'''
# 8.2 Nedenler: en kötü blokların özellikleri, bütün test bloklarının dağılımıyla karşılaştırma
if SONUCLAR is not None and KOTU_YONTEM is not None:
    _girdi = SONUCLAR[SONUCLAR.etiket == "Girdi"][["goruntu", "blok", "psnr"]]
    _yontem = SONUCLAR[SONUCLAR.etiket == KOTU_YONTEM].groupby(["goruntu", "blok"])["psnr"].mean()
    ozellik = []
    for _ad, grup in _girdi.groupby("goruntu"):
        g8, t8, _ = bloklar([_ad])
        for b_ in grup["blok"]:
            Y = luma(to_float(t8[b_]))
            ozellik.append({"goruntu": _ad, "blok": b_, "luma": float(Y.mean()), "karanlik": float((Y < 0.15).mean()),
                            "doku": float(sobel_buyuklugu(Y).mean()),
                            "kirpik": float(((g8[b_] == 0) | (g8[b_] == 255)).any(-1).mean())})
    OZELLIK = pd.DataFrame(ozellik).merge(_girdi.rename(columns={"psnr": "girdi_psnr"}), on=["goruntu", "blok"])
    OZELLIK["kazanc"] = OZELLIK.set_index(["goruntu", "blok"]).index.map(_yontem) - OZELLIK["girdi_psnr"]

    def yuzdelik(sutun, deger):
        return 100.0 * (OZELLIK[sutun] < deger).mean()

    def nedenler(r_):
        n_ = []
        if yuzdelik("girdi_psnr", r_.girdi_psnr) <= 25:
            n_.append(f"çok gürültülü girdi (girdi PSNR'ı blokların en kötü %25'inde, ISO {r_.iso})")
        elif r_.iso >= 1600:
            n_.append(f"yüksek ISO ({r_.iso})")
        if yuzdelik("doku", r_.doku) >= 75:
            n_.append("yoğun doku/kenar (Sobel enerjisi en yüksek %25'te)")
        if r_.karanlik >= 0.5:
            n_.append(f"karanlık blok (piksellerin %{tr(100 * r_.karanlik, 0)}'i luma < 0,15)")
        if r_.kirpik >= 0.01:
            n_.append(f"kırpılmış piksel %{tr(100 * r_.kirpik, 1)}")
        if r_.kazanc < 0:
            n_.append("yöntem girdiyi kötüleştirmiş (negatif kazanç)")
        return "; ".join(n_) or "belirgin bir aykırılık yok"

    for olcut, baslik in (("psnr", "en düşük PSNR"), ("kazanc", "girdiye göre en düşük kazanç")):
        kotu = en_kotu_ornekler(SONUCLAR, KOTU_YONTEM, n=5, olcut=olcut).merge(OZELLIK, on=["goruntu", "blok"],
                                                                                suffixes=("", "_oz"))
        kotu = kotu.assign(**{"blok": [f"{g_[:4]}…{g_[-12:]} #{b_}" for g_, b_ in zip(kotu.goruntu, kotu.blok)],
                              "telefon / ISO / ışık": [f"{t_} / {i_} / {p_}" for t_, i_, p_ in zip(kotu.telefon, kotu.iso, kotu.parlaklik)],
                              "girdi → çıktı (dB)": [f"{tr(g_)} → {tr(p_)}" for g_, p_ in zip(kotu.girdi_psnr, kotu.psnr)],
                              "luma ort.": kotu.luma,
                              "doku yüzdeliği": [yuzdelik("doku", d_) for d_ in kotu.doku],
                              "olası neden": [nedenler(r_) for r_ in kotu.itertuples()]})
        display(Markdown(f"**Tablo 8.{1 if olcut == 'psnr' else 2}.** {gorunen_ad(KOTU_YONTEM)}: {baslik} 5 blok "
                         f"(tohum ortalaması; yüzdelikler {len(OZELLIK)} test bloğuna göre)"))
        md_tablo(kotu.set_index("blok")[["telefon / ISO / ışık", "girdi → çıktı (dB)", "luma ort.", "doku yüzdeliği",
                                         "olası neden"]], {"luma ort.": 2, "doku yüzdeliği": 0})
    kotu5 = KOTU.merge(OZELLIK, on=["goruntu", "blok"])
    print(f"Özet: en kötü 5 bloğun girdi PSNR'ı ortalama {tr(kotu5.girdi_psnr_y.mean() if 'girdi_psnr_y' in kotu5 else kotu5.girdi_psnr.mean())} dB "
          f"(bütün bloklar {tr(OZELLIK.girdi_psnr.mean())} dB); luma {tr(kotu5.luma.mean())} (bütün {tr(OZELLIK.luma.mean())}); "
          f"doku yüzdeliği ortalaması {tr(np.mean([yuzdelik('doku', d_) for d_ in kotu5.doku]), 0)}; "
          f"ISO ≥ 1600 olan: {int((kotu5.iso >= 1600).sum())}/5; telefon: {', '.join(kotu5.telefon)}.")
''')

kod(r'''
# 8.3 Parlaklık ve doku kırılımı (sonuclar/parlaklik_doku.csv; sekil07 ile aynı kod; raporda Bölüm 5.1'de sayılarla)
PD_YOLU = SONUC_KLASORU / "parlaklik_doku.csv"
if not PD_YOLU.exists():
    eksik(PD_YOLU.name, "python betikler/05_degerlendir.py")
else:
    PD = pd.read_csv(PD_YOLU)
    goster(cizim.sekil_parlaklik_doku(PD, NB_SEKIL))
    display(Markdown("**Şekil 8.2.** Temiz parlaklığa ve dokuya göre PSNR (DnCNN: tohum ortalaması ± std; içi boş işaretçi: "
                     "piksel payı < %1)."))
    for tur, ad_ in (("parlaklik", "parlaklık aralığı"), ("doku", "doku dilimi")):
        t_ = PD[PD.tur == tur]
        tab = t_.groupby(["kutu", "etiket"])["psnr"].mean().unstack("etiket")
        sinir = t_.groupby("kutu")[["alt", "ust", "piksel"]].first()
        tab.index = [f"{tr(a_, 3)}–{tr(u_, 3)}" for a_, u_ in zip(sinir.alt, sinir.ust)] if tur == "parlaklik" else \
            [f"D{k + 1}" for k in tab.index]
        tab.index.name = ad_
        sutun = [e for e in ["Girdi", "NLM", "G", "PGC", "Gercek"] if e in tab.columns]
        tab = tab[sutun]
        tab["piksel payı (%)"] = (100 * sinir.piksel / sinir.piksel.sum()).to_numpy()
        if {"G", "Gercek"} <= set(tab.columns):
            tab["açık Gerçek − G"] = tab["Gercek"] - tab["G"]
            if "PGC" in tab.columns:
                tab["PGC kapama oranı"] = (tab["PGC"] - tab["G"]) / tab["açık Gerçek − G"]
        tab.columns = [gorunen_ad(c) if c in ("Girdi", "NLM", "G", "PGC", "Gercek") else c for c in tab.columns]
        display(Markdown(f"**Tablo 8.{3 if tur == 'parlaklik' else 4}.** {ad_.capitalize()} başına PSNR (dB, tohum ortalaması)"))
        md_tablo(tab, {"piksel payı (%)": 1})
        if "açık Gerçek − G" in tab.columns:
            anlamli = tab[tab["piksel payı (%)"] >= 1]
            en = anlamli["açık Gerçek − G"].idxmax()
            print(f"  G ile Gerçek arasındaki açık en büyük {ad_} {en}: {tr(anlamli.loc[en, 'açık Gerçek − G'])} dB "
                  f"(en küçük: {anlamli['açık Gerçek − G'].idxmin()}, {tr(anlamli['açık Gerçek − G'].min())} dB).")
''')

md(r'''
### 8.4 Gözlemler (en kötü örneklerin nedenleri)
Yukarıdaki tablo ve şekillerden çıkan notlar (rapor Bölüm 5.3 ile aynı):

1. **Tek bir zor görüntü.** En kötü 5 bloğun hepsi aynı görüntüden gelir: Samsung Galaxy S6 Edge, ISO 3200, düşük ışık
   (`0179_008_S6_03200_00800_5500_L`). Girdi PSNR'ı 16,98–18,27 dB'dir; test bloklarının ortalaması 27,36 dB'dir. DnCNN-PGC bu
   bloklarda yine de 7,1–9,3 dB kazanç sağlar. Düşük çıktı PSNR'ının büyük kısmı yöntemden değil girdinin zorluğundan gelir.
2. **Doku ile gürültü ayrılamıyor.** Bu blokların doku yüzdeliği 86–99'dur. Hata haritasında hata kumaşın düzenli dokusunda
   toplanır: genliği gürültüyle aynı mertebede olan ince doku düzleştirilir.
3. **Kırpılmış girdi.** Gürültülü girdide en az bir kanalı 0 ya da 255 olan piksel oranı bu bloklarda %22–52'dir. Kırpma,
   gürültünün sıfır ortalamalı olduğu varsayımını bozar; gürültü modelimiz bu durumu kapsamaz.
4. **Modele özgü değil.** Aynı bloklarda DnCNN-Gerçek de benzer PSNR verir ve 5 bloğun 2'sinde DnCNN-PGC'nin gerisinde kalır;
   TV ortalama 1,7 dB daha kötüdür. Sorun sentetik gürültü modelinden çok bu düzeydeki gürültünün kendisidir.
5. **En az kazanç ISO 100'de.** Girdiye göre en az kazanç sağlanan bloklar ISO 100 çekimleridir (girdi zaten 30–37 dB, kazanç
   en çok 1,9 dB). Burada giderilecek gürültü azdır ve yoğun doku korunmaya çalışılır.
6. **Açık nerede kalıyor?** DnCNN-G ile DnCNN-Gerçek arasındaki açık düz bölgelerde en büyüktür (D1: 3,89 dB). DnCNN-PGC bu
   açığı D1–D6 dilimlerinde tamamen kapatır (oran 1,03–1,08), en dokulu dilimde (D8) ise yalnız %60'ını kapatır. Parlaklıkta
   DnCNN-PGC en karanlık iki aralıkta DnCNN-Gerçek'i geçer. 0,75'in üstündeki aralıklar piksellerin yaklaşık %0,3'ünü tuttuğu
   için oradaki oranlar güvenilir değildir.
''')

# =============================================================================== 9
md(r'''
## 9. Birim testleri
Kritik fonksiyonlar bilinen girdilerle sınanır; her test bir denkleme karşılık gelir. Testler notebook'ta tanımlanan (modüllerle aynı
olduğu doğrulanmış) fonksiyonları kullanır. Ardından projenin bütün `pytest` takımı (`testler/`) çalıştırılır. Takımdaki bir test
(`estimate_sigma` ile NumPy karşılığının eşitliği) yalnız PyWavelets kuruluysa çalışır; kurulu değilse atlanır.
''')

kod(r'''
def test_to_float():                         # şablondaki test_preprocess'in karşılığı: 8 bit → [0, 1]
    x = np.full((4, 4, 3), 255, np.uint8)
    assert np.allclose(to_float(x), 1.0) and to_float(x).dtype == np.float32
    assert to_float(np.zeros((2, 2, 3), np.uint8)).max() == 0.0

def test_srgb_gidis_donus():                 # (1)
    x = np.linspace(0, 1, 1001)
    assert np.abs(lin_to_srgb(srgb_to_lin(x)) - x).max() < 1e-9
    assert abs(float(srgb_to_lin(np.array(0.5))) - 0.21404) < 1e-4
    xt = torch.linspace(0, 1, 257)
    assert torch.allclose(lin_to_srgb(srgb_to_lin(xt)), xt, atol=1e-5)

def test_G_gurultusu_ve_niceleme():          # (2), (5)
    x = torch.full((16, 3, 64, 64), 0.5)
    y = sentetik_gurultulu(x, "G", sigma=torch.full((16,), 0.03), gen=torch.Generator().manual_seed(0))
    assert abs(float((y - x).std()) - math.sqrt(0.03 ** 2 + (1 / 255) ** 2 / 12)) < 0.03 * 0.03
    assert torch.equal(y, torch.round(y * 255) / 255) and y.min() >= 0 and y.max() <= 1

def test_PG_varyans_yasasi():                # (3): doğrusal alanda Var(n) = a·l + b
    a, b = torch.tensor([0.005, 0.003, 0.008]), torch.tensor([5e-5, 1e-4, 2e-5])
    x = torch.full((48, 3, 64, 64), float(lin_to_srgb(np.array(0.3))))
    y = sentetik_gurultulu(x, "PG", a=a.expand(48, 3), b=b.expand(48, 3), gen=torch.Generator().manual_seed(1))
    olculen = (srgb_to_lin(y) - srgb_to_lin(x)).transpose(0, 1).reshape(3, -1).var(1)
    assert torch.allclose(olculen, a * srgb_to_lin(x[0, :, 0, 0]) + b, rtol=0.06)

def test_iliskili_alan_ve_cekirdek():        # (4), (7), (8)
    u = np.arange(9) - 4
    h0 = np.exp(-u[:, None] ** 2 / (2 * 0.8 ** 2) - u[None, :] ** 2 / (2 * 1.3 ** 2)); h0 /= np.sqrt((h0 ** 2).sum())
    R = cekirdek_ozilinti(h0)                                    # bilinen, yönlü (anizotropik) öz-ilinti
    h = cekirdek_tasarla(R)
    assert abs((h ** 2).sum() - 1) < 1e-9 and np.abs(cekirdek_ozilinti(h) - R).max() < 0.03
    C = np.array([[1, 0.6, 0.3], [0.6, 1, 0.5], [0.3, 0.5, 1]])
    eta = iliskili_alan(128, 64, 64, torch.tensor(h0, dtype=torch.float32),
                        torch.tensor(kanal_cholesky(C), dtype=torch.float32), torch.Generator().manual_seed(0))
    z = eta.permute(0, 2, 3, 1).numpy()
    assert np.abs(ozilinti(z) - R).max() < 0.03 and np.abs(kanal_korelasyonu(z) - C).max() < 0.03

def test_pg_uydur_bilinen_parametreler():   # (6)
    rng = np.random.default_rng(0); K = 64; a, b = 0.004, 2e-5
    l = rng.uniform(0, 1, 1_000_000); n = rng.normal(0, 1, l.size) * np.sqrt(a * l + b)
    k = np.clip((l * K).astype(int), 0, K - 1)
    say, s1, s2, sx = (np.bincount(k, w, minlength=K)[None] for w in (None, n, n * n, l))
    sonuc = pg_uydur(say, s1, s2, sx)
    assert abs(sonuc["a"][0] - a) < 0.03 * a and abs(sonuc["b"][0] - b) < 0.05 * a + 2e-6 and sonuc["r2"][0] > 0.95

def test_dncnn():                            # (9)
    m = DnCNN(derinlik=8).eval(); y = torch.rand(2, 3, 40, 52)
    with torch.no_grad():
        assert m(y).shape == y.shape and torch.equal(m(y), y)            # son katman sıfır → x̂ = y
    assert parametre_sayisi(m) == (3 * 64 * 9 + 64) + 6 * (64 * 64 * 9 + 2 * 64) + (64 * 3 * 9 + 3)
    assert parametre_sayisi(DnCNN(17)) == 558_403
    assert mac_sayisi(17, 64, 256, 256) == 256 * 256 * 9 * (3 * 64 + 15 * 64 * 64 + 64 * 3)

def test_psnr_ssim_niceleme():               # (10), (5)
    x = np.full((8, 8, 3), 0.5)
    assert abs(psnr(x + 0.1, x) - 20.0) < 1e-9 and psnr(x, x) == 100.0 and abs(ssim(x, x) - 1) < 1e-9
    assert np.array_equal(nicemle(np.array([-0.1, 0.5, 1.2, 0.0021])), np.array([0, 128 / 255, 1, 1 / 255], np.float32))

def test_holm_ve_acik_kapama():              # (12) ve çoklu karşılaştırma düzeltmesi
    np.testing.assert_allclose(holm_duzelt([0.01, 0.04, 0.03, np.nan]), [0.03, 0.06, 0.06, np.nan])
    oz = pd.DataFrame({"etiket": ["G", "GC", "Gercek"], "psnr_ort": [30.0, 31.0, 34.0]})
    assert abs(acik_kapama(oz, kosullar=("GC",))["oran"].iloc[0] - 0.25) < 1e-12

def test_dihedral():                         # veri artırma
    x = torch.arange(16.0).reshape(1, 1, 4, 4).expand(8, 2, 4, 4).clone()
    d = dihedral(x, torch.arange(8))
    assert len({tuple(d[i, 0].flatten().tolist()) for i in range(8)}) == 8 and torch.equal(d[:, 0], d[:, 1])

def test_dosemeli_uygula_tek_parcayla_ayni():  # demo: karo karo işleme = görüntünün tek parçada işlenmesi
    from demo_app import dosemeli_uygula as dosemeli
    m = DnCNN(derinlik=17).eval()
    with torch.no_grad():
        m.govde[-1].weight.normal_(0, 0.01, generator=torch.Generator().manual_seed(0))
    y = np.random.default_rng(0).random((150, 210, 3), dtype=np.float32)
    with torch.no_grad():
        tam = m(torch.from_numpy(y).permute(2, 0, 1)[None]).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    assert np.abs(dosemeli(m, y, "cpu", karo=96, kenar=32) - tam).max() < 1e-5

testler = [f for ad_, f in list(globals().items()) if ad_.startswith("test_") and callable(f)]
for t_ in testler:
    t_()
    print(f"  geçti: {t_.__name__}")
print(f"Testler geçti ({len(testler)} test)")
''')

kod(r'''
# Projenin bütün birim testleri (pytest, testler/ klasörü)
_kod = betik_calistir([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "testler"], her=0, son=3)
assert _kod == 0, "pytest başarısız"
''')

# =============================================================================== 10
md(r'''
## 10. Demo
Sunumda kullanılacak tek hücrelik demo.

`demo(path_to_image)` herhangi bir telefon fotoğrafını (jpg, png, heic) alır, en iyi modelle (varsayılan **DnCNN-Gerçek**, tohum 0)
gürültüsünü giderir ve en gerçekçi sentetik modelle (**DnCNN-PGC**) yan yana gösterir: üst satır tam görüntü, alt satır merkezden 1:1
yakın çekim; süreler yazdırılır. Büyük fotoğraflar 512×512 karolar hâlinde, her karo 32 piksellik bağlamla işlenir; DnCNN-17'nin alıcı
alanı yarıçapı 17 piksel olduğundan sonuç tek parça işlemeyle aynıdır (Bölüm 9'daki test) ve bellek kullanımı fotoğraf boyundan
bağımsızdır. Aşağıdaki örnek, SIDD test sahnesinden (sahne 7, Samsung Galaxy S6, ISO 1600, düşük ışık) 512×512 bir kırpıntıdır; temiz
referansı olduğu için PSNR de yazılır. Kendi fotoğrafınız için son satırdaki yolu değiştirin, ör. `demo("~/Desktop/gece.heic")`.

Canlı demo (Gradio): `python demo_app.py` → http://127.0.0.1:7860 (görüntü yükle, yöntem seç, önce/sonra kaydırıcısı, bütün yöntemlerle
yan yana karşılaştırma).
''')

kod(gomulu(
    "10.1 Demo yardımcıları: fotoğraf okuma (jpg/png/heic, EXIF yönü) ve karo karo çıkarım",
    "from PIL import Image as PILImage\nfrom PIL import ImageOps\nimport demo_app as _demo_app",
    [("demo_app.py", "_demo_app", ["KARO", "KENAR", "goruntu_oku", "dosemeli_uygula"],
      {"goruntu_oku": "Fotoğraf → uint8 RGB (HEIC için pillow-heif)",
       "dosemeli_uygula": "Denklem (9) çıkarımı, büyük görüntüde karo karo (tek parçayla aynı sonuç)"})],
    son=r'''
ORNEK_AD = "0152_007_S6_01600_01600_5500_L"                     # test kümesi (sahne 7), ISO 1600, düşük ışık
ORNEK_GORUNTU = KOK / "ornekler" / f"sidd_test_{ORNEK_AD}_gurultulu.png"
ORNEK_TEMIZ = KOK / "ornekler" / f"sidd_test_{ORNEK_AD}_temiz.png"
if not ORNEK_GORUNTU.exists():                                   # depoda yoksa işlenmiş veriden yazılır
    ORNEK_GORUNTU.parent.mkdir(exist_ok=True)
    _g8, _t8 = demo_kirpinti(ORNEK_AD)
    PILImage.fromarray(_g8).save(ORNEK_GORUNTU); PILImage.fromarray(_t8).save(ORNEK_TEMIZ)
print("Örnek görüntü:", ORNEK_GORUNTU.relative_to(KOK))'''))

kod(r'''
def demo(path_to_image, kosullar=("Gercek", "PGC"), temiz_yol=None, cihaz=CIHAZ, yakin=256):
    """Telefon fotoğrafında (jpg/png/heic) gürültü giderme: önce/sonra görüntüsü ve süre.

    kosullar: kullanılacak DnCNN-17 modelleri (tohum 0, yoksa 1, 2); ilki ana sonuç, diğerleri yan yana karşılaştırma.
    temiz_yol: varsa temiz referans → PSNR yazılır. yakin: alt satırdaki 1:1 yakın çekimin kenarı (piksel).
    Dönüş: {koşul: gürültüsü giderilmiş görüntü (float [H,W,3])}.
    """
    t0 = time.perf_counter()
    yol = Path(path_to_image).expanduser()
    y = to_float(goruntu_oku(yol))
    x_ref = to_float(goruntu_oku(Path(temiz_yol).expanduser())) if temiz_yol else None
    H, W = y.shape[:2]
    print(f"Girdi: {yol.name}, {W}×{H} piksel ({tr(H * W / 1e6, 1)} MP), okuma {tr((time.perf_counter() - t0) * 1e3, 0)} ms, "
          f"cihaz {cihaz}" + (f"; girdi PSNR {tr(psnr(y, x_ref))} dB" if x_ref is not None else ""))
    def model_dosyasi(kosul):                      # tohum 0, yoksa 1, yoksa 2
        return next((model_yolu(kosul, 17, s_, MODEL_KLASORU) for s_ in (0, 1, 2)
                     if model_yolu(kosul, 17, s_, MODEL_KLASORU).exists()), None)
    for kosul in [k for k in kosullar if model_dosyasi(k) is None]:
        eksik(f"DnCNN-{kosul} modeli ({kosul}_d17_s0.pt)", "bash betikler/03_kuyruk.sh ile eğitin ya da HIZLI = False.")
    kullanilan = [k for k in kosullar if model_dosyasi(k) is not None]
    if not kullanilan:                             # istenenlerin hiçbiri yoksa var olan DnCNN-17 modelleriyle göster
        kullanilan = [k for k in KOSULLAR if model_dosyasi(k) is not None][:2]
        if kullanilan:
            print("  Yerine var olan model(ler) kullanılıyor: " + ", ".join(gorunen_ad(k) for k in kullanilan))
    cikti = {}
    for kosul in kullanilan:
        dosya = model_dosyasi(kosul)
        net = kayittan_yukle(dosya, cihaz)
        x_hat, ms = sure_olc(dosemeli_uygula, net, y, cihaz, cihaz=cihaz)
        cikti[kosul] = nicemle(x_hat)
        print(f"  {gorunen_ad(kosul)} ({dosya.name}): {tr(ms / 1000)} sn, {math.ceil(H / KARO) * math.ceil(W / KARO)} karo"
              + (f", PSNR {tr(psnr(cikti[kosul], x_ref))} dB" if x_ref is not None else ""))
    if not cikti:
        return {}
    paneller = [("Gürültülü girdi", y)] + [(gorunen_ad(k), v) for k, v in cikti.items()] + \
               ([("Temiz referans", x_ref)] if x_ref is not None else [])
    n = min(yakin, H, W); i0, j0 = (H - n) // 2, (W - n) // 2
    fig, eks = plt.subplots(2, len(paneller), figsize=(3.3 * len(paneller), 7.0), squeeze=False)
    for j, (baslik, im) in enumerate(paneller):
        alt = f"{tr(psnr(im, x_ref))} dB" if x_ref is not None and baslik != "Temiz referans" else ""
        eks[0, j].imshow(im); eks[0, j].set_title(baslik, fontsize=10); eks[0, j].set_xlabel(alt, fontsize=9)
        eks[0, j].add_patch(plt.Rectangle((j0, i0), n, n, fill=False, ec="#ee7fac", lw=1.2))
        eks[1, j].imshow(im[i0:i0 + n, j0:j0 + n], interpolation="nearest")
        for ax in eks[:, j]:
            ax.set_xticks([]); ax.set_yticks([])
    eks[0, 0].set_ylabel("tam görüntü"); eks[1, 0].set_ylabel(f"merkez {n}×{n}, 1:1")
    fig.suptitle(f"Demo: {yol.name}", fontsize=10)
    fig.tight_layout()
    sekil_goster(fig, "jpeg")
    print(f"Toplam demo süresi: {tr(time.perf_counter() - t0)} sn")
    return cikti

_ = demo(ORNEK_GORUNTU, temiz_yol=ORNEK_TEMIZ)
''')

kod(r'''
# Çalıştırma özeti
print(f"Notebook {'HIZLI' if HIZLI else 'TAM'} kipte {tr((time.perf_counter() - NOTEBOOK_BASLANGIC) / 60, 1)} dakikada "
      f"hatasız tamamlandı ({_dt.datetime.now():%d.%m.%Y %H:%M}; {platform.machine()}, {CIHAZ}, Python {platform.python_version()}, "
      f"torch {torch.__version__}).")
print(f"Sonuçlar: {'var' if SONUCLAR is not None else 'yok'}; model dosyaları: "
      f"{len(BEKLENEN_MODELLER) - len(eksik_modeller())}/{len(BEKLENEN_MODELLER)}; şekiller: {goreli(NB_SEKIL)}")
''')


# --------------------------------------------------------------------------- yazma
def main() -> int:
    nb = new_notebook()
    for i, hucre in enumerate(H):
        hucre["id"] = f"h{i:02d}"
    nb.cells = H
    nb.metadata = {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}}
    nbformat.validate(nb)
    nbformat.write(nb, CIKTI)
    print(f"Yazıldı: {CIKTI.name} ({len(H)} hücre: {sum(h.cell_type == 'code' for h in H)} kod, "
          f"{sum(h.cell_type == 'markdown' for h in H)} metin)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

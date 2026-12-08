"""Rapor şekilleri (TASARIM.md Bölüm 6): 300 dpi PNG, Türkçe etiketler, sonuclar/sekiller/.

Her ``sekil_*`` fonksiyonu hazır veriyi alır, şekli çizer, kaydeder ve dosya yolunu döndürür.
Ağır hesap (tahmin üretme, parametre okuma) burada değil, çağıran betikte (06_sekiller.py) yapılır.
Stil yalnızca çizim sırasında ``plt.rc_context`` ile uygulanır; içe aktarıldığında hiçbir şey
değişmez. Yazı tipi DejaVu Sans'tır (ç, ğ, ı, İ, ö, ş, ü glifleri tam).

Boyut kuralı: her şekil DOGAL_GENISLIK_CM'deki baskı genişliğine göre çizilir ve bu genişlikte
en küçük yazı 7 pt'dir (EN_KUCUK_PT). Şekil daha geniş basılırsa yazılar büyür; daha dar
basılırsa 7 pt'nin altına iner. ``yazi_olcumu`` bunu ölçer.

Renk düzeni: beş DnCNN koşulu sabit sırada kategorik renkler (G, GC, PG, PGC, Gerçek);
klasik yöntemler griler; D=8 modelleri aynı koşulun rengi + 45° tarama. Kimlik hiçbir yerde
yalnız renge bırakılmaz (gösterge, işaretçi şekli ve doğrudan etiketler).
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator

# ------------------------------------------------------------------ boyut
CM = 1 / 2.54                 # inç
KAYIT_PAY = 0.04              # kaydet: bbox_inches="tight" kenar payı (inç)
EN_KUCUK_PT = 7.0             # doğal genişlikte basıldığında en küçük yazı
# Şeklin tasarlandığı baskı genişliği (cm); bu genişlikte ve üstünde en küçük yazı ≥ 7 pt.
DOGAL_GENISLIK_CM = {"sekil01": 15.0, "sekil02": 13.0, "sekil03": 15.0, "sekil04": 15.0, "sekil05": 14.0,
                     "sekil06": 15.0, "sekil07": 15.0, "sekil08": 11.5, "sekil09": 15.0}


def _genislik(onek: str) -> float:
    """Şeklin figsize genişliği (inç): doğal genişlik eksi kayıt payları ve küçük bir güvenlik payı."""
    return DOGAL_GENISLIK_CM[onek] * CM - 2 * KAYIT_PAY - 0.04


# ------------------------------------------------------------------ stil
METIN = "#191919"
IKINCIL = "#666666"
IZGARA = "#e7e7e7"
EKSEN = "#c2c2c2"

RENK = {
    "G": "#257de0", "GC": "#f47230", "PG": "#00b894", "PGC": "#f2a600", "Gercek": "#ee7fac",
    "Girdi": "#9a9a9a", "Wiener": "#c9c9c9", "TV": "#9b9b9b", "NLM": "#5f5f5f",
}
ISARETCI = {"Girdi": "x", "Wiener": "v", "TV": "^", "NLM": "s",
            "G": "o", "GC": "D", "PG": "P", "PGC": "X", "Gercek": "*"}
KANAL_RENK = {"R": "#ec4647", "G": "#008a17", "B": "#257de0"}
GORUNEN_AD = {"Girdi": "Gürültülü girdi", "Temiz": "Temiz (referans)", "Wiener": "Wiener", "TV": "TV",
              "NLM": "NLM", "G": "DnCNN-G", "GC": "DnCNN-GC", "PG": "DnCNN-PG", "PGC": "DnCNN-PGC",
              "Gercek": "DnCNN-Gerçek", "G_d8": "DnCNN-G (D=8)", "Gercek_d8": "DnCNN-Gerçek (D=8)"}
SIRA = ["Wiener", "TV", "NLM", "G", "GC", "PG", "PGC", "Gercek", "G_d8", "Gercek_d8"]

STIL = {
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.5,
    "axes.labelcolor": METIN,
    "axes.edgecolor": EKSEN,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": IZGARA,
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "xtick.color": IKINCIL,
    "ytick.color": IKINCIL,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.columnspacing": 1.2,
    "lines.linewidth": 1.4,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "axes.unicode_minus": True,
    "hatch.linewidth": 0.6,
}

# Tek tonlu (mavi) sıralı renk haritası ve mavi↔kırmızı ıraksak harita (gri orta nokta)
SIRALI = LinearSegmentedColormap.from_list("sirali_mavi", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
IRAKSAK = LinearSegmentedColormap.from_list("iraksak", ["#a3262a", "#ec4647", "#efefef", "#338ced", "#0f4a96"])


def ad(etiket: str) -> str:
    """Etiketin şekillerde görünen Türkçe adı."""
    return GORUNEN_AD.get(etiket, etiket)


def renk(etiket: str) -> str:
    """D=8 etiketleri temel koşulun rengini alır."""
    return RENK.get(etiket.split("_d")[0], "#7f7f7f")


def virgul(basamak: int | None = None):
    """Eksen sayılarını ondalık virgülle yazan biçimleyici."""
    if basamak is None:
        return FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    return FuncFormatter(lambda v, _: f"{v:.{basamak}f}".replace(".", ",").replace("-", "−"))


def _s(x: float, basamak: int = 2) -> str:
    """Metin içi sayı: ondalık virgül, Unicode eksi; '−0,00' yazılmaz."""
    metin = f"{x:.{basamak}f}"
    if float(metin) == 0:
        metin = f"{0:.{basamak}f}"
    return metin.replace(".", ",").replace("-", "−")


def _isaretli(x: float, basamak: int = 2) -> str:
    """İşaretli sayı (+1,23 / −0,45)."""
    metin = _s(x, basamak)
    return metin if metin.startswith("−") or float(f"{x:.{basamak}f}") == 0 else "+" + metin


def _sar(metin: str, en_fazla: int) -> str:
    """Virgülle ayrılmış parçaları satır başına en fazla `en_fazla` karakter olacak biçimde alt alta dizer."""
    satirlar: list[str] = []
    for parca in metin.replace("\n", ", ").split(", "):
        if satirlar and len(satirlar[-1]) + 2 + len(parca) <= en_fazla:
            satirlar[-1] += ", " + parca
        else:
            satirlar.append(parca)
    return "\n".join(satirlar)


def kaydet(fig, klasor, dosya: str) -> Path:
    """Şekli 300 dpi PNG olarak kaydeder ve kapatır."""
    klasor = Path(klasor)
    klasor.mkdir(parents=True, exist_ok=True)
    yol = klasor / dosya
    fig.savefig(yol, dpi=300, bbox_inches="tight", pad_inches=KAYIT_PAY, facecolor="white")
    plt.close(fig)
    return yol


def yazi_olcumu(fig, baski_cm: float = 15.0) -> dict:
    """Şekil ``kaydet`` ile kaydedilip `baski_cm` genişliğinde basıldığında yazı boyutları.

    Döndürür: {"genislik_cm": kaydedilen genişlik (ölçek 1), "yukseklik_cm",
    "en_kucuk_pt": doğal boyutta en küçük yazı, "baskida_en_kucuk_pt": `baski_cm` genişliğinde,
    "yedi_pt_icin_cm": en küçük yazının 7 pt kaldığı en dar baskı genişliği, "en_kucuk_metin"}.
    """
    fig.canvas.draw()
    kutu = fig.get_tightbbox(fig.canvas.get_renderer())
    gen, yuk = kutu.width + 2 * KAYIT_PAY, kutu.height + 2 * KAYIT_PAY
    yazilar = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and t.get_figure() is not None]
    en_kucuk = min(yazilar, key=lambda t: t.get_fontsize())
    pt = float(en_kucuk.get_fontsize())
    return {"genislik_cm": gen / CM, "yukseklik_cm": yuk / CM, "en_kucuk_pt": pt,
            "baskida_en_kucuk_pt": pt * (baski_cm * CM) / gen,
            "yedi_pt_icin_cm": EN_KUCUK_PT / pt * gen / CM, "en_kucuk_metin": en_kucuk.get_text()}


def _goruntu_ekseni(ax, img, baslik=None, alt=None, baslik_boyu=7.5):
    ax.imshow(np.clip(img, 0, 1), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if baslik:
        ax.set_title(baslik, fontsize=baslik_boyu, fontweight="bold", color=METIN, pad=2.5)
    if alt:
        ax.set_xlabel(alt, fontsize=7, color=METIN, labelpad=2)


# ----------------------------------------------------- Şekil 1: akış diyagramı
# Kutulardaki sayılar (veri/bolunme.json ve 05'in değerlendirme düzeni); gerekirse çağırmadan önce değiştirilebilir.
AKIS_SAYILARI = {"n_cift": 160, "n_sahne": 10, "n_telefon": 5,
                 "egitim_sahne": "1–5, 9, 10", "n_egitim": 101, "dogrulama_sahne": "6", "n_dogrulama": 19,
                 "test_sahne": "7, 8", "n_test": 40, "test_blok": 640, "n_model": 21}


def sekil_akis_diyagrami(klasor, dosya: str = "sekil01_akis_diyagrami.png") -> Path:
    """Şekil 1: deney akışı, soldan sağa (veri → bölünme → gürültü modeli / klasik ayar → eğitim → test → analiz).

    Eksen birimi inçtir (1:1); 15 cm genişlik, ~8,4 cm yükseklik. Başlık 8 pt kalın, ayrıntı 7,3 pt,
    ok etiketleri 7 pt. Denklem numaraları TASARIM.md / rapordaki numaralardır.
    """
    s = AKIS_SAYILARI
    W, H = _genislik("sekil01"), 3.32
    BAS, AYR, ETK = 8.0, 7.3, 7.0  # yazı boyları (pt)
    satir_bas, satir_ayr, ara = BAS * 1.2 / 72, AYR * 1.25 / 72, 0.05  # satır yükseklikleri (inç)
    with plt.rc_context(STIL):
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
        dolgu = {"veri": "#eaf2fc", "ogrenme": "#fdefe7", "klasik": "#e8f6f1", "deger": "#f2f2f2"}

        def kutu(x0, y0, x1, y1, baslik, ayrinti, tur):
            ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.06",
                                        fc=dolgu[tur], ec="#5c5c5c", lw=0.8))
            xc, yc = (x0 + x1) / 2, (y0 + y1) / 2
            nb, na = baslik.count("\n") + 1, (ayrinti.count("\n") + 1) if ayrinti else 0
            toplam = nb * satir_bas + (ara + na * satir_ayr if na else 0)
            ust = yc + toplam / 2
            ax.text(xc, ust, baslik, ha="center", va="top", fontsize=BAS, fontweight="bold", color=METIN,
                    linespacing=1.1)
            if ayrinti:
                ax.text(xc, ust - nb * satir_bas - ara, ayrinti, ha="center", va="top", fontsize=AYR,
                        color="#2b2b2b", linespacing=1.25)
            return {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "xc": xc, "yc": yc}

        def ok(p, q, kesikli=False):
            ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7.5, lw=0.9, color="#3a3a3a",
                                         shrinkA=0, shrinkB=0, linestyle=(0, (3, 2)) if kesikli else "-"))

        def cizgi(noktalar, kesikli=False):
            xs, ys = zip(*noktalar)
            ax.plot(xs, ys, color="#3a3a3a", lw=0.9, ls=(0, (3, 2)) if kesikli else "-", solid_capstyle="butt")

        def etiket(x, y, metin, ha="left", va="center"):
            ax.text(x, y, metin, ha=ha, va=va, fontsize=ETK, color=IKINCIL, style="italic")

        # sütunlar (inç): A veri | B bölünme | C gürültü modeli / klasik ayar | D eğitim | E analiz
        xa, xb, xc_, xd, xe = (0.00, 0.80), (0.95, 1.85), (2.00, 3.30), (3.45, 4.75), (4.90, W)
        r1, r2, r3 = (2.12, 3.02), (1.04, 1.98), (0.00, 0.86)  # satırlar: eğitim / doğrulama / test
        A = kutu(xa[0], r3[0], xa[1], r1[1], "SIDD-Small",
                 f"sRGB\n{s['n_cift']} çift\n(gürültülü/\ntemiz)\n{s['n_sahne']} sahne\n{s['n_telefon']} telefon"
                 "\n\nsahne\ndüzeyinde\nbölünme", "veri")
        B1 = kutu(xb[0], r1[0], xb[1], r1[1], "Eğitim", f"sahne\n{s['egitim_sahne']}\n{s['n_egitim']} çift", "veri")
        B2 = kutu(xb[0], r2[0], xb[1], r2[1], "Doğrulama", f"sahne {s['dogrulama_sahne']}\n{s['n_dogrulama']} çift",
                  "veri")
        B3 = kutu(xb[0], r3[0], xb[1], r3[1], "Test", f"sahne {s['test_sahne']}\n{s['n_test']} çift\nyalnız son\nölçümde",
                  "veri")
        C1 = kutu(xc_[0], r1[0], xc_[1], r1[1], "Gürültü modeli",
                  "σ ve NLF (a, b): (6)\nöz-ilinti R ve kanal\nilintisi C: (7)\nçekirdek h: (8)", "ogrenme")
        C2 = kutu(xc_[0], r2[0], xc_[1], 1.76, "Klasik yöntem\nayarı (11)", "Wiener, TV, NLM\nk, w ızgara araması",
                  "klasik")
        D = kutu(xd[0], 2.04, xd[1], r1[1], "DnCNN eğitimi",
                 "artık öğrenme (9)\nsentetik (2)–(5):\nG, GC, PG, PGC\ngerçek: SIDD çiftleri\n3 tohum; D = 17 ve 8",
                 "ogrenme")
        T = kutu(xc_[0], r3[0], xd[1], r3[1], "Test değerlendirmesi",
                 f"{s['test_blok']} blok (256×256) · çıktılar 8 bite nicelenir (5)\nPSNR, SSIM (10) · süre (ms/blok)",
                 "deger")
        E = kutu(xe[0], r3[0], xe[1], r2[1], "Analiz",
                 "Wilcoxon\n+ Holm\naçık kapama\noranı (12)\nparlaklık ve\ndoku kırılımı\nen kötü\nörnekler", "deger")

        # veri → bölünme kümeleri
        for b in (B1, B2, B3):
            ok((A["x1"], b["yc"]), (b["x0"], b["yc"]))
        # eğitim şeridi
        ok((B1["x1"], B1["yc"]), (C1["x0"], B1["yc"]))
        ok((C1["x1"], B1["yc"]), (D["x0"], B1["yc"]))
        ust = 3.16
        cizgi([(B1["xc"], B1["y1"]), (B1["xc"], ust), (4.10, ust)])
        ok((4.10, ust), (4.10, D["y1"]))
        etiket((B1["xc"] + 4.10) / 2, ust + 0.03, "temiz ve gerçek gürültülü eğitim yamaları (64×64)",
               ha="center", va="bottom")
        # doğrulama şeridi
        ok((B2["x1"], C2["yc"]), (C2["x0"], C2["yc"]))
        yk = 1.88
        cizgi([(B2["x1"], yk), (4.25, yk)], kesikli=True)
        ok((4.25, yk), (4.25, D["y0"]), kesikli=True)
        etiket(B2["x1"] + 0.06, yk + 0.025, "izleme: öğrenme eğrisi (model seçimi yok)", va="bottom")
        # test şeridi
        ok((B3["x1"], B3["yc"]), (T["x0"], B3["yc"]))
        ok((2.65, C2["y0"]), (2.65, T["y1"]))
        etiket(2.72, (C2["y0"] + T["y1"]) / 2, "seçilen k, w")
        ok((4.50, D["y0"]), (4.50, T["y1"]))
        etiket(4.43, 1.45, f"{s['n_model']} model", ha="right")
        ok((T["x1"], B3["yc"]), (E["x0"], B3["yc"]))
        return kaydet(fig, klasor, dosya)


# ------------------------------------------------------- Şekil 2: NLF uyumu
def sekil_nlf_uyumu(ornekler: list[dict], klasor, dosya: str = "sekil02_nlf_uyumu.png") -> Path:
    """Şekil 2: doğrusal alanda kutu varyansı v_b ile l̄_b ve uydurulan v = a·l + b (Denklem 6).

    ornekler: [{"baslik", "l" [3,K], "v" [3,K], "gecerli" [3,K] bool, "a" [3], "b" [3], "r2" [3]}].
    Doğal genişlik 13 cm (dört panel yan yana).
    """
    n = len(ornekler)
    with plt.rc_context(STIL):
        fig, eksenler = plt.subplots(1, n, figsize=(_genislik("sekil02"), 2.3), squeeze=False)
        for ax, o in zip(eksenler[0], ornekler):
            lmax = 0.0
            for c, kanal in enumerate("RGB"):
                m = np.asarray(o["gecerli"][c], bool)
                l, v = np.asarray(o["l"][c])[m], np.asarray(o["v"][c])[m]
                if len(l):
                    lmax = max(lmax, l.max())
                ax.plot(l, v * 1e3, ls="none", marker="o", ms=2.8, mfc=KANAL_RENK[kanal], mec="white",
                        mew=0.4, alpha=0.9)
            xx = np.linspace(0, max(lmax, 1e-3) * 1.05, 50)
            for c, kanal in enumerate("RGB"):
                ax.plot(xx, (o["a"][c] * xx + o["b"][c]) * 1e3, color=KANAL_RENK[kanal], lw=1.1)
            r2 = " / ".join(_s(r, 2) for r in o["r2"])
            ax.set_title(f"{_sar(o['baslik'], 14)}\nR² {r2}", fontsize=7, fontweight="normal", color=METIN,
                         linespacing=1.15, pad=3)
            ax.set_xlabel(r"temiz yoğunluk $\bar{l}$")
            ax.xaxis.set_major_locator(MaxNLocator(3)); ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(virgul()); ax.yaxis.set_major_formatter(virgul())
            ax.grid(True, axis="y")
            ax.set_xlim(0, None); ax.set_ylim(0, None)
        eksenler[0][0].set_ylabel("gürültü varyansı v (×10⁻³)")
        tutamaclar = [plt.Line2D([], [], ls="none", marker="o", mfc=KANAL_RENK[k], mec="white", ms=4.5,
                                 label=f"{k} kanalı") for k in "RGB"]
        tutamaclar.append(plt.Line2D([], [], color=IKINCIL, lw=1.1, label="uydurma v = a·l + b"))
        fig.tight_layout(w_pad=0.6, rect=(0, 0.07, 1, 1))
        fig.legend(handles=tutamaclar, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
        return kaydet(fig, klasor, dosya)


# --------------------------------------------------- Şekil 3: öz-ilinti
def sekil_ozilinti(satirlar: list[dict], klasor, dosya: str = "sekil03_ozilinti.png") -> Path:
    """Şekil 3: gerçek gürültünün öz-ilintisi R ile model çekirdeğinin öz-ilintisi ρ_h (Denklem 7–8).

    satirlar: [{"baslik", "R" [(2r+1)²], "rho" [(2r+1)²], "C" [3,3], "hata" (maks |ρ_h − R|)}].
    Sütunlar: R (ölçülen), ρ_h (model), yatay/dikey kesit (maks |ρ_h − R| panelde yazılı),
    kanal ilintisi C. R, ρ_h ve C ortak renk çubuğunu (−1…1) paylaşır.
    """
    n = len(satirlar)
    with plt.rc_context(STIL):
        fig, eks = plt.subplots(n, 4, figsize=(_genislik("sekil03"), 1.55 * n + 0.5), squeeze=False,
                                layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.55, 1.05]})
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.05, hspace=0.06)
        for i, s in enumerate(satirlar):
            R, rho, C = (np.asarray(s[k], float) for k in ("R", "rho", "C"))
            r = R.shape[0] // 2
            kapsam = [-r - 0.5, r + 0.5, r + 0.5, -r - 0.5]
            for j, (M, bas) in enumerate(((R, "Ölçülen R"), (rho, r"Model $\rho_h$"))):
                im = eks[i, j].imshow(M, cmap=IRAKSAK, vmin=-1, vmax=1, extent=kapsam)
                eks[i, j].set_title(bas)
                eks[i, j].set_xticks([-r, 0, r]); eks[i, j].set_yticks([-r, 0, r])
                eks[i, j].tick_params(length=2)
                for sp in eks[i, j].spines.values():
                    sp.set_visible(False)
            eks[i, 0].set_ylabel(f"{_sar(s['baslik'], 14)}\nΔy", linespacing=1.15)
            # kesitler: Δy = 0 satırı (yatay) ve Δx = 0 sütunu (dikey)
            ax = eks[i, 2]
            g = np.arange(-r, r + 1)
            ax.plot(g, R[r, :], ls="none", color=RENK["G"], marker="o", ms=3.4, mec="white", mew=0.5)
            ax.plot(g, rho[r, :], color=RENK["G"], lw=1.1)
            ax.plot(g, R[:, r], ls="none", color=RENK["GC"], marker="s", ms=3.0, mec="white", mew=0.5)
            ax.plot(g, rho[:, r], color=RENK["GC"], lw=1.1, ls="--")
            ax.axhline(0, color=EKSEN, lw=0.6)
            ax.set_xticks([-r, -r // 2, 0, r // 2, r]); ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_formatter(virgul()); ax.grid(True, axis="y")
            ax.set_ylim(min(0.0, float(min(R.min(), rho.min()))) - 0.05, 1.08)
            ax.set_title("Kesitler (Δ = 0)")
            hata = float(s.get("hata", np.abs(rho - R).max()))
            ax.text(0.98, 0.97, f"maks |fark|\n{_s(hata, 4)}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=7, color=METIN, linespacing=1.15)
            # kanal ilintisi
            ax = eks[i, 3]
            ax.imshow(C, cmap=IRAKSAK, vmin=-1, vmax=1)
            for a in range(3):
                for b in range(3):
                    ax.text(b, a, _s(C[a, b], 2), ha="center", va="center", fontsize=7,
                            color="white" if abs(C[a, b]) > 0.6 else METIN)
            ax.set_xticks(range(3), list("RGB")); ax.set_yticks(range(3), list("RGB"))
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title("Kanal ilintisi C")
        for j in range(2):
            eks[-1, j].set_xlabel("Δx")
        eks[-1, 2].set_xlabel("gecikme (piksel)")
        cb = fig.colorbar(im, ax=eks[:, [0, 1, 3]].ravel().tolist(), location="right", shrink=0.7, aspect=22,
                          pad=0.02)
        cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_visible(False)
        cb.ax.yaxis.set_major_locator(MaxNLocator(5)); cb.ax.yaxis.set_major_formatter(virgul())
        cb.set_label(r"öz-ilinti (R, $\rho_h$), ilinti (C)", fontsize=7, color=IKINCIL)
        tut = [plt.Line2D([], [], ls="none", marker="o", mfc=RENK["G"], mec="white", ms=4.5, label="R yatay"),
               plt.Line2D([], [], color=RENK["G"], lw=1.1, label=r"$\rho_h$ yatay"),
               plt.Line2D([], [], ls="none", marker="s", mfc=RENK["GC"], mec="white", ms=4.5, label="R dikey"),
               plt.Line2D([], [], color=RENK["GC"], lw=1.1, ls="--", label=r"$\rho_h$ dikey")]
        fig.legend(handles=tut, loc="outside lower center", ncol=4, handlelength=1.8, columnspacing=1.4)
        return kaydet(fig, klasor, dosya)


# ------------------------------------------------- Şekil 4: gürültü örnekleri
def sekil_gurultu_ornekleri(temiz: np.ndarray, gurultulular: dict, klasor, baslik: str = "",
                            dosya: str = "sekil04_gurultu_ornekleri.png") -> Path:
    """Şekil 4: aynı temiz yamada gerçek ve sentetik (G, GC, PG, PGC) gürültü ve artıkları.

    gurultulular: {"Gercek": y, "G": y, ...} — [H,W,3] float. Artık gösterimi:
    0,5 + n/(6σ) (σ = gerçek artığın std'si; ±3σ tam aralığa yayılır), tüm sütunlarda aynı ölçek.
    """
    sira = [k for k in ("Gercek", "G", "GC", "PG", "PGC") if k in gurultulular]
    adlar = {"Gercek": "Gerçek (SIDD)", "G": "G", "GC": "GC", "PG": "PG", "PGC": "PGC"}
    sigma = float(np.std(gurultulular.get("Gercek", gurultulular[sira[0]]) - temiz))
    olcek = 1.0 / (6.0 * max(sigma, 1e-4))
    W = _genislik("sekil04")
    with plt.rc_context(STIL):
        panel = (W - 0.3) / (len(sira) + 1)
        fig, eks = plt.subplots(2, len(sira) + 1, figsize=(W, 2 * panel + 0.42 + (0.28 if baslik else 0)),
                                layout="constrained")
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.02, hspace=0.02)
        _goruntu_ekseni(eks[0, 0], temiz, "Temiz")
        eks[1, 0].axis("off")
        eks[1, 0].text(0.5, 0.5, f"Artık gösterimi:\n0,5 + n / (6σ)\nσ = {_s(sigma, 4)}\n(gerçek artık)",
                       ha="center", va="center", fontsize=7, color=IKINCIL, transform=eks[1, 0].transAxes)
        for j, k in enumerate(sira, start=1):
            y = gurultulular[k]
            n = y - temiz
            _goruntu_ekseni(eks[0, j], y, adlar[k])
            _goruntu_ekseni(eks[1, j], 0.5 + n * olcek, alt=f"std {_s(float(n.std()), 4)}")
        eks[0, 1].set_ylabel("gürültülü y")
        eks[1, 1].set_ylabel("artık n = y − x")
        if baslik:
            fig.suptitle(textwrap.fill(baslik, 105), fontsize=7, color=IKINCIL)
        return kaydet(fig, klasor, dosya)


# ------------------------------------------------- Şekil 5: öğrenme eğrileri
def sekil_ogrenme_egrileri(loglar: list[dict], klasor, dosya: str = "sekil05_ogrenme_egrileri.png") -> Path:
    """Şekil 5: eğitim kaybı ve doğrulama PSNR'si; tohum ortalaması ± std (gölge).

    loglar: egitim.egit'in yazdığı JSON sözlükleri (kosul, derinlik, tohum, kayip_egrisi,
    dogrulama_egrisi, dogrulama_girdi_psnr). Doğal genişlik 14 cm.
    """
    gruplar: dict[str, list[dict]] = {}
    for lg in loglar:
        et = lg["kosul"] if int(lg["derinlik"]) == 17 else f"{lg['kosul']}_d{int(lg['derinlik'])}"
        gruplar.setdefault(et, []).append(lg)
    sira = [e for e in SIRA if e in gruplar] + sorted(set(gruplar) - set(SIRA))
    with plt.rc_context(STIL):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(_genislik("sekil05"), 2.55))
        for et in sira:
            ls = "--" if "_d" in et else "-"
            for ax, egri, anahtar in ((a1, "kayip_egrisi", "kayip"), (a2, "dogrulama_egrisi", "psnr")):
                seriler = [(np.asarray(lg[egri]["adim"]), np.asarray(lg[egri][anahtar], float))
                           for lg in gruplar[et]]
                ortak = seriler[0][0]
                for adim_d, _ in seriler[1:]:
                    ortak = np.intersect1d(ortak, adim_d)
                Y = np.stack([v[np.isin(a, ortak)] for a, v in seriler])
                ort = Y.mean(0)
                ax.plot(ortak, ort, color=renk(et), ls=ls, lw=1.3,
                        label=f"{ad(et)} (n={len(seriler)})")
                if len(seriler) > 1:
                    std = Y.std(0, ddof=1)
                    ax.fill_between(ortak, ort - std, ort + std, color=renk(et), alpha=0.15, lw=0)
        girdi = [lg.get("dogrulama_girdi_psnr") for lg in loglar if lg.get("dogrulama_girdi_psnr")]
        if girdi:
            a2.axhline(float(np.mean(girdi)), color=RENK["Girdi"], lw=0.9, ls=":")
            a2.text(a2.get_xlim()[1], float(np.mean(girdi)), "gürültülü girdi ", fontsize=7,
                    color=IKINCIL, va="bottom", ha="right")
        a1.set_yscale("log")
        a1.set_title("Eğitim kaybı (MSE, 50 adım ort.)")
        a2.set_title("Doğrulama PSNR (sabit 48 blok)")
        a1.set_xlabel("adım"); a2.set_xlabel("adım")
        a1.set_ylabel("kayıp"); a2.set_ylabel("PSNR (dB)")
        a2.yaxis.set_major_formatter(virgul())
        for ax in (a1, a2):
            ax.grid(True, axis="y", which="major")
            ax.xaxis.set_major_locator(MaxNLocator(4))
        h, l = a2.get_legend_handles_labels()
        satir = int(np.ceil(len(l) / 3))
        fig.tight_layout(w_pad=1.0, rect=(0, 0.045 * satir + 0.02, 1, 1))
        fig.legend(h, l, loc="lower center", ncol=min(3, len(l)), bbox_to_anchor=(0.5, -0.01))
        return kaydet(fig, klasor, dosya)


# --------------------------------------------------- Şekil 6: sonuç çubukları
def sekil_sonuclar(ozet: pd.DataFrame, klasor, dosya: str = "sekil06_sonuclar.png") -> Path:
    """Şekil 6: test kümesinde girdiye göre PSNR ve SSIM kazancı; DnCNN için tohumlar arası std.

    Çubuk tabanı = gürültülü girdi (kazanç 0); çubuk ucundaki etiket mutlak değerdir.
    ozet: analiz.ozet_tablo çıktısı.
    """
    oz = ozet.set_index("etiket")
    if "Girdi" not in oz.index:
        raise ValueError("Özet tabloda 'Girdi' satırı yok")
    taban = {"psnr": float(oz.loc["Girdi", "psnr_ort"]), "ssim": float(oz.loc["Girdi", "ssim_ort"])}
    sira = [e for e in SIRA if e in oz.index]
    yer = np.arange(len(sira))[::-1]
    with plt.rc_context(STIL):
        fig, eks = plt.subplots(1, 2, figsize=(_genislik("sekil06"), 0.24 * len(sira) + 1.15), sharey=True)
        for ax, olcu, bas, birim, bsm in ((eks[0], "psnr", "PSNR kazancı", "dB", 2),
                                          (eks[1], "ssim", "SSIM kazancı", "", 3)):
            kazanc = np.array([oz.loc[e, f"{olcu}_ort"] - taban[olcu] for e in sira])
            std = np.array([oz.loc[e, f"{olcu}_std"] for e in sira], float)
            std = np.where(np.isfinite(std), std, 0.0)
            for i, e in enumerate(sira):
                ax.barh(yer[i], kazanc[i], height=0.62, color=renk(e),
                        hatch="////" if "_d" in e else None, edgecolor="white" if "_d" in e else "none",
                        lw=0)
                if not oz.loc[e, "deterministik"] and std[i] > 0:
                    ax.errorbar(kazanc[i], yer[i], xerr=std[i], fmt="none", ecolor=METIN, elinewidth=0.8,
                                capsize=2.0, capthick=0.8)
            sinir = np.abs(kazanc).max() + std.max() if len(kazanc) else 1
            for i, e in enumerate(sira):
                mutlak = oz.loc[e, f"{olcu}_ort"]
                x = kazanc[i] + (std[i] if kazanc[i] >= 0 else -std[i])
                ax.text(x + (0.02 if kazanc[i] >= 0 else -0.02) * sinir, yer[i],
                        _s(mutlak, bsm) + (f" {birim}" if birim else ""),
                        va="center", ha="left" if kazanc[i] >= 0 else "right", fontsize=7, color=METIN)
            ax.axvline(0, color=IKINCIL, lw=0.8)
            ax.set_xlim(min(0, kazanc.min() - std.max()) - 0.3 * sinir, max(0, kazanc.max()) + 0.5 * sinir)
            ax.set_title(bas + (f" ({birim})" if birim else ""))
            ax.set_xlabel(f"girdiye göre fark\n(girdi: {_s(taban[olcu], bsm)}{(' ' + birim) if birim else ''})")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(virgul()); ax.grid(True, axis="x")
            ax.tick_params(axis="y", length=0)
            ax.set_axisbelow(True)
        eks[0].set_yticks(yer, [ad(e) for e in sira])
        fig.tight_layout(w_pad=1.2, rect=(0, 0.085, 1, 1))
        fig.text(0.01, 0.0, textwrap.fill("Çubuk tabanı gürültülü girdidir; etiketler mutlak değerdir. Hata çubukları: "
                                          "3 tohum arası std (klasik yöntemler deterministik, std = 0). "
                                          "Taralı: D = 8.", 112),
                 fontsize=7, color=IKINCIL, ha="left", va="bottom")
        return kaydet(fig, klasor, dosya)


# ------------------------------------------- Şekil 7: parlaklık ve doku kırılımı
def sekil_parlaklik_doku(tablo: pd.DataFrame, klasor, etiketler=None,
                         dosya: str = "sekil07_parlaklik_doku.png") -> Path:
    """Şekil 7: temiz luma'nın 8 sabit aralığı ve Sobel büyüklüğünün 8 nicel aralığı için PSNR.

    tablo: analiz.parlaklik_doku_tablosu çıktısı (parlaklik_doku.csv). DnCNN için tohum
    ortalaması ± std (gölge). Alt etiket: kutudaki piksel payı. Klasik temsilci TV'dir
    (doğrulamada en iyi klasik yöntem).
    """
    if etiketler is None:
        etiketler = ["Girdi", "TV", "G", "GC", "PG", "PGC", "Gercek"]
    etiketler = [e for e in etiketler if e in set(tablo["etiket"])]
    with plt.rc_context(STIL):
        fig, eks = plt.subplots(1, 2, figsize=(_genislik("sekil07"), 2.9), sharey=True)
        for ax, tur, bas in ((eks[0], "parlaklik", "Temiz parlaklığa (luma) göre"),
                             (eks[1], "doku", "Dokuya (Sobel büyüklüğü) göre")):
            alt = tablo[tablo["tur"] == tur]
            ilk = alt[alt["etiket"] == etiketler[0]].groupby("kutu").first()
            pay = ilk["piksel"] / ilk["piksel"].sum() * 100
            # parlaklıkta x = aralık orta noktası (sürekli luma ekseni); dokuda x = dilim no
            konum = ((ilk["alt"] + ilk["ust"]) / 2) if tur == "parlaklik" else (ilk.index.to_series() + 1)
            az = pay < 1.0  # piksel payı %1'in altındaki kutular içi boş işaretçiyle
            for e in etiketler:
                t = alt[alt["etiket"] == e]
                g = t.groupby("kutu")["psnr"]
                ort, std = g.mean().reindex(ilk.index), g.std(ddof=1).reindex(ilk.index)
                x = konum.reindex(ilk.index).to_numpy()
                ls = ":" if e == "Girdi" else "-"
                isr = ISARETCI.get(e, "o")
                ax.plot(x, ort.values, color=renk(e), ls=ls, marker=isr, ms=4.0,
                        mec=renk(e) if isr in ("x", "+") else "white", mew=1.0 if isr in ("x", "+") else 0.5,
                        lw=1.3, label=ad(e))
                if az.any():
                    ax.plot(x[az.to_numpy()], ort.values[az.to_numpy()], ls="none", marker=ISARETCI.get(e, "o"),
                            ms=4.0, mfc="white", mec=renk(e), mew=0.8)
                if t["tohum"].nunique() > 1:
                    ax.fill_between(x, (ort - std).values, (ort + std).values, color=renk(e), alpha=0.15, lw=0)
            for xi, p in zip(konum.reindex(ilk.index).to_numpy(), pay.to_numpy()):
                ax.text(xi, 0.015, f"%{_s(p, 0)}", transform=ax.get_xaxis_transform(), ha="center",
                        va="bottom", fontsize=7, color=IKINCIL)
            if tur == "parlaklik":
                ax.set_xlim(0, 1)
                ax.set_xticks(np.linspace(0, 1, 5))
                ax.xaxis.set_major_formatter(virgul())
            else:
                ax.set_xticks(konum.to_numpy(), [f"D{int(k)}" for k in konum.to_numpy()])
            ax.set_title(bas)
            ax.grid(True, axis="y")
            ax.yaxis.set_major_formatter(virgul())
        lo, hi = eks[0].get_ylim()
        eks[0].set_ylim(lo - 0.1 * (hi - lo), hi)  # piksel payı yazılarına yer
        eks[0].set_xlabel("temiz luma (8 eşit aralık)\nyazılar: piksel payı")
        eks[1].set_xlabel("doku dilimi (eşit nicel)\nD1 düz → D8 güçlü kenar/doku")
        eks[0].set_ylabel("PSNR (dB)")
        h, l = eks[0].get_legend_handles_labels()
        ncol = min(4, len(l))
        fig.tight_layout(w_pad=1.0, rect=(0, 0.045 * int(np.ceil(len(l) / ncol)) + 0.02, 1, 1))
        fig.legend(h, l, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.01))
        return kaydet(fig, klasor, dosya)


# ------------------------------------------------ Şekil 8: nitel karşılaştırma
def sekil_nitel(ornekler: list[dict], klasor, dosya: str = "sekil08_nitel_karsilastirma.png") -> Path:
    """Şekil 8: seçilen test bloklarında tüm yöntemlerin çıktıları (PSNR/SSIM panel altında).

    ornekler: [{"baslik": str, "goruntuler": {etiket: [H,W,3]}, "olcumler": {etiket: (psnr, ssim)}}];
    goruntuler "Girdi", "Temiz" ve yöntem etiketlerini içerir. Doğal genişlik 11,5 cm: her örnek
    için üst satır girdi / klasik yöntemler / temiz, alt satır DnCNN-17 koşulları.
    """
    ust = ["Girdi", "Wiener", "TV", "NLM", "Temiz"]
    alt = ["G", "GC", "PG", "PGC", "Gercek"]
    kisa = {"Girdi": "Girdi", "Temiz": "Temiz", "Gercek": "Gerçek"}
    n = len(ornekler)
    with plt.rc_context(STIL):
        fig = plt.figure(figsize=(_genislik("sekil08"), 2.38 * n + 0.3), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.02, hspace=0.02)
        altfigurler = np.atleast_1d(fig.subfigures(n, 1))
        for i, (sf, o) in enumerate(zip(altfigurler, ornekler)):
            eks = sf.subplots(2, 5)
            for r, sira in enumerate((ust, alt)):
                for j, e in enumerate(sira):
                    ax = eks[r, j]
                    if e not in o["goruntuler"]:
                        ax.axis("off"); continue
                    olc = o["olcumler"].get(e)
                    altyazi = f"{_s(olc[0], 2)} / {_s(olc[1], 3)}" if olc else "referans"
                    _goruntu_ekseni(ax, o["goruntuler"][e], kisa.get(e, e), altyazi)
            eks[1, 0].set_ylabel("DnCNN (D = 17)", fontsize=7.5)
            eks[0, 0].set_ylabel("girdi ve klasik", fontsize=7.5)
            sf.suptitle(f"({chr(97 + i)}) {o['baslik'].replace(chr(10), ', ')}", fontsize=7.5, fontweight="bold",
                        color=METIN, x=0.01, ha="left")
        fig.text(0.0, -0.006, textwrap.fill("Panel altı: PSNR (dB) / SSIM. DnCNN çıktıları en küçük tohumlu "
                                         "modelindir.", 80),
                 ha="left", va="top", fontsize=7, color=IKINCIL)
        return kaydet(fig, klasor, dosya)


# --------------------------------------------------- Şekil 9: en kötü örnekler
def sekil_en_kotu(satirlar: list[dict], etiket: str, klasor, dosya: str = "sekil09_en_kotu_ornekler.png") -> Path:
    """Şekil 9: bir yöntemin en kötü n test bloğu (sütunlar): girdi, temiz, çıktı ve mutlak hata haritası (satırlar).

    satirlar: [{"y", "x", "x_hat" [H,W,3], "baslik": str, "psnr", "girdi_psnr"}].
    Hata haritası |x̂ − x| kanal ortalaması, tüm örneklerde ortak ölçek (tek tonlu).
    """
    hatalar = [np.abs(s["x_hat"] - s["x"]).mean(-1) for s in satirlar]
    vmax = float(np.percentile(np.concatenate([h.ravel() for h in hatalar]), 99.5))
    n = len(satirlar)
    W = _genislik("sekil09")
    with plt.rc_context(STIL):
        fig, eks = plt.subplots(4, n, figsize=(W, 4 * (W - 0.3) / n + 1.1), squeeze=False, layout="constrained")
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.02, hspace=0.03)
        for j, (s, h) in enumerate(zip(satirlar, hatalar)):
            _goruntu_ekseni(eks[0, j], s["y"], f"{j + 1}) {_sar(s['baslik'], 20)}", f"{_s(s['girdi_psnr'], 2)} dB",
                            baslik_boyu=7)
            eks[0, j].title.set_fontweight("normal"); eks[0, j].title.set_linespacing(1.1)
            _goruntu_ekseni(eks[1, j], s["x"])
            _goruntu_ekseni(eks[2, j], s["x_hat"], alt=f"{_s(s['psnr'], 2)} dB ({_isaretli(s['psnr'] - s['girdi_psnr'])})")
            im = eks[3, j].imshow(h, cmap=SIRALI, vmin=0, vmax=vmax, interpolation="nearest")
            eks[3, j].set_xticks([]); eks[3, j].set_yticks([])
            for sp in eks[3, j].spines.values():
                sp.set_visible(False)
        for i, et in enumerate(("Gürültülü girdi\nPSNR", "Temiz", f"{ad(etiket)}\nPSNR (kazanç)", "|x̂ − x|")):
            eks[i, 0].set_ylabel(et, fontsize=7.5, linespacing=1.15)
        cb = fig.colorbar(im, ax=eks[3, :].tolist(), location="bottom", shrink=0.45, aspect=30, pad=0.02)
        cb.ax.tick_params(labelsize=7, length=2); cb.formatter = virgul(); cb.update_ticks()
        cb.ax.xaxis.set_major_locator(MaxNLocator(5))
        cb.outline.set_visible(False)
        cb.set_label("mutlak hata |x̂ − x| (kanal ortalaması, ortak ölçek)", fontsize=7, color=IKINCIL)
        return kaydet(fig, klasor, dosya)

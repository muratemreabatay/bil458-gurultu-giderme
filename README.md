# Sentetikten Gerçeğe Gürültü Giderme

**Gürültü modelinin gerçek telefon görüntülerinde başarıma etkisi.** BİL458 Bilgisayarlı Görme dönem projesi
(2026 güz; dersi veren Doç. Dr. Murat GEZER).

Ekip: Murat Emre Abatay (23120205068), Ahmet Hamza Yavuz (23120205059).

## Amaç
Yapay (Gauss) gürültüyle eğitilen gürültü gidericiler gerçek akıllı telefon fotoğraflarında belirgin biçimde kötüleşir.
Bu projede aynı DnCNN modeli, aynı temiz görüntü yamalarıyla, yalnızca eğitimdeki gürültü değiştirilerek beş koşulda
eğitilir ve hepsi aynı gerçek test gürültüsünde (SIDD) karşılaştırılır:

| Koşul | Gürültü modeli |
|---|---|
| **G** | toplamsal beyaz Gauss, görüntü başına sabit σ (sRGB) |
| **GC** | Gauss + uzamsal ve kanallar arası ilişki |
| **PG** | Poisson-Gauss: doğrusal alanda sinyale bağlı varyans `a·l + b`, sonra sRGB eğrisi |
| **PGC** | Poisson-Gauss + uzamsal ve kanallar arası ilişki |
| **Gerçek** | SIDD gerçek gürültülü/temiz çiftleri (üst sınır) |

Sentetik gürültünün bütün parametreleri (görüntü başına σ, a, b; öz-ilinti, kanal korelasyonu ve bunlardan tasarlanan
9×9 çekirdek) yalnızca eğitim görüntülerinden ölçülür; böylece koşullar gürültünün gücünde değil yapısında ayrışır.
Klasik Wiener, TV ve NLM temel çizgidir. Ana ölçüt, sentetik modelin G ile Gerçek arasındaki açığın ne kadarını
kapattığıdır (açık kapama oranı). Ek olarak 2×2 bileşen ablasyonu (sinyale bağlılık × ilişki) ve derinlik ablasyonu
(DnCNN-8 ve DnCNN-17) yapılır. Denklemler ve tasarım kararları: `TASARIM.md`; rapor: `rapor/cikti/BIL458_Proje_Raporu.pdf` (Word kaynağı `.docx`).

## Klasör yapısı
```
gurultu/                 yöntemin kodu (paket)
  veri.py                işlenmiş veriyi okuma, bölünme, yama/blok erişimi
  gurultu_modeli.py      sRGB eğrisi (1), sentetik gürültü (2)–(5), NLF uydurma (6), öz-ilinti (7), çekirdek tasarımı (8)
  model.py               DnCNN (9)
  egitim.py              eğitim döngüsü
  metrik.py              PSNR, SSIM (10), niceleme, süre ölçümü
  klasik.py              Wiener, TV, NLM ve kör σ̂ kestirimi (11)
  analiz.py              değerlendirme, özet tablo, Wilcoxon + Holm, açık kapama oranı (12)
  cizim.py               ortak şekil fonksiyonları
betikler/                01–06: veri hazırlama → parametreler → eğitim → klasik ayar → değerlendirme → şekiller
testler/                 pytest birim testleri
veri/                    bolunme.json (sabit bölünme), gurultu_parametreleri.json, meta.csv; islenmis/ (depoda yok)
sonuclar/                modeller/ (21 eğitilmiş model), loglar/, tablolar/, sekiller/, test_sonuclari.csv, ...
ornekler/                demo için SIDD test kırpıntısı (gürültülü ve temiz)
rapor/                   rapor metni, şekiller ve .docx üreticisi
BIL458_Proje_Notebook.ipynb   teslim notebook'u (şablon bölümleri 0–10)
notebook_olustur.py      notebook'u modüllerden üreten betik
demo_app.py              Gradio demo uygulaması
```

## Kurulum
Python 3.11 gerekir. Deneyler MacBook Air M4 (16 GB, Apple MPS) üzerinde yapıldı; CUDA ya da yalnız CPU ile de çalışır.
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Kuyruk betiği (`betikler/03_kuyruk.sh`) Python yolunu `PY` ortam değişkeninden alır; verilmezse sırasıyla depo içindeki
`.venv`, bir üst klasördeki `.venv` ve PATH'teki `python3` denenir.

## Veri
**SIDD-Small, sRGB** (Abdelhamed, Lin, Brown, *A High-Quality Denoising Dataset for Smartphone Cameras*, CVPR 2018):
160 gürültülü/temiz çift, 10 sahne, 5 telefon (Google Pixel, iPhone 7, Samsung Galaxy S6 Edge, Motorola Nexus 6, LG G4),
ISO 50–10000. SIDD proje sayfasına göre veri seti MIT lisanslıdır. Resmî sunucu erişilemediği için aynı klasör yapısını
taşıyan Hugging Face aynası (`Anbinh93/image_restoration`, `SIDD_Small.tar`) kullanılır.

```bash
python betikler/01_veri_hazirla.py        # ≈ 20 dk; ≈ 6,6 GB akış hâlinde okunur, diske 2,3 GB yazılır
```
Betik arşivi diske kaydetmeden akış hâlinde işler ve her çift için `veri/islenmis/<ad>.npz` yazar: 300 rastgele 64×64
eğitim yaması, 16 rastgele 256×256 değerlendirme bloğu, 512×512 merkez kırpıntı ve NLF uydurması için tam görüntü
kutu istatistikleri (konumlar sabit tohumla seçilir). Var olan çiftler atlanır; kesilen indirme aynı komutla sürer.

## Bölünme
Sahne düzeyinde, 7 Aralık 2026'da bir kez yapıldı ve `veri/bolunme.json` dosyasına yazıldı (depoda). Aynı sahne yalnızca
bir kümededir; her kümede beş telefonun hepsi vardır.

| Küme | Sahneler | Çift | Kullanım |
|---|---|---|---|
| Eğitim | 1, 2, 3, 4, 5, 9, 10 | 101 | DnCNN eğitimi (30 300 yama) ve gürültü parametresi kestirimi |
| Doğrulama | 6 | 19 | klasik yöntem ayarı (304 blok) ve öğrenme eğrisi (48 blok; model seçimi yok) |
| Test | 7, 8 | 40 | yalnızca son değerlendirme (640 blok, 256×256) |

SIDD'nin resmî doğrulama blokları eğitim sahneleriyle örtüştüğü için kullanılmaz.

## Deneyleri yeniden üretme
Bütün komutlar proje kök klasöründen çalıştırılır.
```bash
python betikler/02_bolunme_ve_parametreler.py   # gürültü parametreleri, yalnız eğitim kümesi (≈ 2 dk) → veri/gurultu_parametreleri.json
bash betikler/03_kuyruk.sh                      # 21 DnCNN eğitimi (≈ 13 saat, MPS); var olan modeller atlanır
python betikler/04_klasik_ayar.py               # Wiener/TV/NLM ayarı, doğrulama blokları (≈ 25 dk, CPU) → sonuclar/klasik_ayar.json
python betikler/05_degerlendir.py               # test değerlendirmesi ve tablolar (≈ 15 dk, GPU)
python betikler/06_sekiller.py                  # rapor şekilleri → sonuclar/sekiller/
pytest -q testler                               # birim testleri
```
Tek bir eğitim: `python betikler/03_egit.py --kosul PGC --derinlik 17 --tohum 0` (varsayılan 8000 adım, yığın 32,
Adam 3·10⁻⁴, kosinüs; `--cihaz mps|cuda|cpu`). Kuyruk 5 koşul × 3 tohum DnCNN-17 ile G ve Gerçek için 3 tohum
DnCNN-8 eğitir; tohum 0, 1, 2 sırasıyla ilerlediği için yarıda kesilse bile tamamlanan tohumlar bütün koşulları içerir.

Değerlendirme çıktıları:
* `sonuclar/test_sonuclari.csv`: blok düzeyinde PSNR, SSIM ve süre (yöntem × koşul × derinlik × tohum × görüntü × blok)
* `sonuclar/tablolar/ozet_tablo.{csv,md}`: ortalama ± std (3 tohum)
* `sonuclar/tablolar/wilcoxon.{csv,md}`: eşleştirilmiş Wilcoxon + Holm
* `sonuclar/tablolar/acik_kapama.csv`: açık kapama oranı ve %95 bootstrap güven aralığı
* `sonuclar/tablolar/en_kotu_ornekler.csv`, `sonuclar/parlaklik_doku.csv`, `sonuclar/degerlendirme_bilgi.json`
* `sonuclar/sekiller/sekil01…09.png`

## Notebook
`BIL458_Proje_Notebook.ipynb`, ders şablonunun 0–10 numaralı bölümlerini izler. İlk kod hücresindeki bayrak kipi seçer:

* `HIZLI = True` (varsayılan, ≈ 3–5 dk, yalnız CPU): hazır veri, depodaki 21 model ve değerlendirme çıktıları kullanılır.
  Sonuçların bir kısmı notebook koduyla yeniden hesaplanır ve kayıtlı değerlerle aynı olduğu `assert` ile gösterilir;
  eğitim döngüsü kısa bir CPU eğitimiyle (100 adım) çalıştırılır; birim testleri ve `pytest` çalışır.
* `HIZLI = False` (TAM kip, ≈ 14 saat, GPU önerilir): eksik olan her şey baştan üretilir (veri indirme, parametreler,
  klasik ayar, 21 eğitim, değerlendirme). Var olan dosyalar yeniden üretilmez.

```bash
jupyter notebook BIL458_Proje_Notebook.ipynb                                   # Kernel → Restart & Run All
jupyter nbconvert --to notebook --execute --inplace BIL458_Proje_Notebook.ipynb  # komut satırından
BIL458_KIP=TAM jupyter nbconvert --to notebook --execute --inplace BIL458_Proje_Notebook.ipynb
```
Yöntemin kodu notebook'a `gurultu/` modüllerinden `notebook_olustur.py` ile kopyalanır ve her hücre, tanımlarının
modüldekilerle birebir aynı olduğunu çalışırken doğrular. Modül değiştirilirse notebook yeniden üretilmelidir:
`python notebook_olustur.py` (çıktısız notebook yazar; ardından yukarıdaki `nbconvert` komutu).
Veri ya da sonuç eksikse ilgili hücre ne yapılması gerektiğini yazar ve notebook devam eder (HIZLI kipte veri zorunludur).

Ortam değişkenleri: `BIL458_SONUC` (sonuç klasörü, varsayılan `sonuclar/`), `BIL458_CIHAZ` (`cpu`, `mps`, `cuda`).

## Demo
**Notebook içinde:** Bölüm 10'daki `demo(path_to_image)` jpg, png ya da heic bir telefon fotoğrafını DnCNN-Gerçek ve
DnCNN-PGC ile işler, önce/sonra görüntülerini ve süreyi gösterir. Büyük fotoğraflar 512×512 karolar hâlinde işlenir
(sonuç tek parça işlemeyle aynıdır).

**Web arayüzü (Gradio):**
```bash
python demo_app.py                 # http://127.0.0.1:7860 tarayıcıda açılır
python demo_app.py --cihaz cpu --port 7861 --tarayicisiz
```
Görüntü yükleyin (jpg, png, heic), yöntemi seçin (DnCNN-Gerçek, PGC, PG, GC, G ya da klasik TV, NLM, Wiener), işlenecek
bölgeyi seçin (merkez 512, merkez 1024 ya da tam görüntü) ve sonucu önce/sonra kaydırıcısında görün. "Tüm yöntemlerle
karşılaştır" düğmesi bütün yöntemleri aynı kırpıntıda yan yana gösterir. `ornekler/` klasöründeki SIDD test kırpıntısı
örnek olarak hazırdır. Modeller `sonuclar/modeller/` klasöründen okunur (`BIL458_MODEL_KLASORU` ile değiştirilebilir);
bulunmayan yöntemler listede gösterilmez.

## Sonuçlar
Test kümesi (sahne 7 ve 8, 40 görüntü, 640 blok); PSNR ve SSIM, 3 tohum üzerinden ortalama ± std. Tablonun tamamı
`sonuclar/tablolar/ozet_tablo.md` dosyasında, istatistiksel testler `wilcoxon.md` dosyasındadır.

| Yöntem | PSNR (dB) | SSIM | Açık kapama oranı |
|---|---|---|---|
| Gürültülü girdi | 27,36 | 0,5344 | – |
| Wiener | 33,42 | 0,7649 | – |
| TV | 34,37 | 0,8262 | – |
| NLM | 33,12 | 0,8392 | – |
| DnCNN-G | 33,94 ± 0,08 | 0,8334 ± 0,0005 | 0 (tanım gereği) |
| DnCNN-GC | 35,11 ± 0,08 | 0,8483 ± 0,0023 | 0,47 (%95 GA 0,35–0,57) |
| DnCNN-PG | 34,99 ± 0,14 | 0,8506 ± 0,0024 | 0,42 (%95 GA 0,35–0,50) |
| DnCNN-PGC | 36,22 ± 0,06 | 0,8694 ± 0,0030 | 0,91 (%95 GA 0,85–0,96) |
| DnCNN-Gerçek | 36,44 ± 0,15 | 0,8641 ± 0,0041 | 1 (tanım gereği) |
| DnCNN-G (D=8) | 34,57 ± 0,08 | 0,8522 ± 0,0020 | – |
| DnCNN-Gerçek (D=8) | 36,60 ± 0,04 | 0,8737 ± 0,0023 | – |

Ana bulgular: beyaz Gauss gürültüsüyle eğitilen DnCNN-G ile gerçek çiftlerle eğitilen DnCNN-Gerçek arasındaki açık 2,50 dB'dir; sinyale bağlı varyans ve uzamsal/kanal ilintisini birlikte içeren DnCNN-PGC bu açığın %91'ini kapatır. İki bileşenin etkisi benzer büyüklükte ve yaklaşık toplanır; kalan açık düşük ISO görüntülerinde toplanır. Klasik yöntemlerin süreleri CPU'da, DnCNN'inki Apple M4 GPU'da (MPS) ölçülmüştür (bkz. `ozet_tablo.md`). Yorum ve hipotez kararları raporun 4. ve 5. bölümlerindedir.

## Tekrar üretilebilirlik
* Tohumlar 0, 1, 2; aynı tohumda beş koşul aynı başlangıç ağırlıklarını ve aynı yama/artırma sırasını görür.
* Bölünme, gürültü parametreleri, klasik ayar ve modeller depodadır; HIZLI kip yalnız `01_veri_hazirla.py` ile üretilen
  `veri/islenmis/` klasörünü ister.
* MPS ve CPU arasında kayan nokta farkları 8 bit nicelemede tek tük pikseli değiştirebilir; notebook bu nedenle yeniden
  hesaplama denetimlerinde küçük bir tolerans (PSNR 5·10⁻³ dB) kullanır.

## Yapay zekâ kullanımı
Projede Anthropic'in Claude modeli (Claude Code masaüstü uygulaması) kodlama ve yazım yardımcısı olarak kullanıldı: konu önerisi ve deney tasarımının ayrıntılandırılması, `gurultu/` paketi, betikler, testler, notebook üreticisi ve demo uygulaması, eğitim ve değerlendirmenin çalıştırılması, analiz, tablo ve şekiller, rapor taslağı, sunum ve demo videosu. Konu, görev dağılımı ve teslim kararları ekibindir. Ayrıntılar raporun 6. bölümünde.

## Kaynaklar
* A. Abdelhamed, S. Lin, M. S. Brown. A High-Quality Denoising Dataset for Smartphone Cameras. CVPR 2018.
* K. Zhang, W. Zuo, Y. Chen, D. Meng, L. Zhang. Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising. IEEE TIP 2017.
* A. Foi, M. Trimeche, V. Katkovnik, K. Egiazarian. Practical Poissonian-Gaussian Noise Modeling and Fitting for Single-Image Raw-Data. IEEE TIP 2008.
* Diğer kaynaklar: `rapor/kaynaklar.md`.

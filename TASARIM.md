# BIL458 Dönem Projesi: Sentetikten Gerçeğe Gürültü Giderme — Kod Tasarımı

Bu belge kodun tek doğru kaynağıdır. Tüm kod, yorum, çıktı metni, grafik etiketi **Türkçe** olur.
Python: `../.venv/bin/python` (3.11, torch 2.15, MPS var). Proje kökü: bu dosyanın klasörü (`proje/`).
Donanım: MacBook Air M4, 16 GB bellek, **diskte yalnızca ~5 GB boş yer var** → büyük ara dosya yazma.

## 1. Araştırma sorusu ve deney düzeni
Yapay gürültüyle eğitilen bir gürültü giderici gerçek akıllı telefon gürültüsünde neden başarısız olur,
bu açığın ne kadarı gürültü modeliyle kapanır? DnCNN aynı temiz yamalarla 5 farklı gürültüyle eğitilir
(2×2 bileşen ablasyonu + gerçek):

| Koşul | Varyans | Uzamsal/kanal ilişkisi | Açıklama |
|---|---|---|---|
| `G`   | sabit (σ_i)            | yok | toplamsal beyaz Gauss, sRGB alanında |
| `GC`  | sabit (σ_i)            | var | Gauss + ilişkili alan, sRGB alanında |
| `PG`  | sinyale bağlı (a_i,b_i) | yok | Poisson-Gauss, doğrusal alanda, sonra sRGB gamma |
| `PGC` | sinyale bağlı (a_i,b_i) | var | PG + ilişkili alan |
| `Gercek` | — | — | SIDD gerçek gürültülü/temiz çiftleri |

Her yama kendi kaynak görüntüsünün parametreleriyle gürültülenir (σ_i, a_i, b_i o görüntüden kestirilir).
Böylece koşullar yalnızca gürültünün **yapısında** ayrışır, gücünde değil.
Derinlik ablasyonu: `G` ve `Gercek` için DnCNN-8 (varsayılan DnCNN-17). Tohumlar: **0, 1, 2** (hoca şablonu).
Klasik temel çizgiler: yerel uyarlamalı Wiener, TV (Chambolle), NLM (OpenCV). Ayrıca "Gürültülü girdi" (hiçbir şey yapmama).

## 2. Veri (hazır)
`betikler/01_veri_hazirla.py` SIDD-Small sRGB'nin 160 çiftini işledi → `veri/islenmis/<ad>.npz`. Anahtarlar:
- `yama_gurultulu, yama_temiz`: uint8 [300,64,64,3]; `yama_konum` [300,2]
- `blok_gurultulu, blok_temiz`: uint8 [16,256,256,3]; `blok_konum`
- `demo_gurultulu, demo_temiz`: uint8 [512,512,3] (merkez kırpıntı)
- `kutu_say, kutu_s1, kutu_s2, kutu_sx`: float [3,64] — doğrusal alanda temiz yoğunluk kutusuna göre
  gürültünün (lin(y)−lin(x)) sayı, toplam, kare toplamı ve kutudaki lin(x) toplamı (tam görüntü, kırpılmış pikseller hariç)
- `meta`: JSON dizgesi: ad, ornek, sahne(1–10), telefon(GP/IP/S6/N6/G4), iso, enstantane, sicaklik, parlaklik(L/N/H),
  yukseklik, genislik, srgb_std[3], srgb_std_tum, girdi_psnr
Ad biçimi: `[örnek]_[sahne]_[telefon]_[ISO]_[enstantane]_[sıcaklık]_[parlaklık]`.

**Bölünme** `veri/bolunme.json`: `{"egitim": [...adlar], "dogrulama": [...], "test": [...], "sahneler": {...}}`.
Sahne düzeyinde yapılır (aynı sahne yalnızca bir kümede). **Kesin bölünme (7 Ara, dosya yazıldı): eğitim sahneleri 1,2,3,4,5,9,10 (101 çift); doğrulama sahne 6 (19 çift); test sahneleri 7,8 (40 çift). Üç kümede de beş telefon var.**
**Gürültü parametreleri yalnızca eğitim görüntülerinden kestirilir.** Klasik yöntem ayarı yalnızca doğrulama bloklarıyla yapılır.
Test bloklarına yalnızca son değerlendirmede dokunulur. (SIDD'nin resmi "validation" blokları eğitim sahneleriyle örtüştüğü için kullanılmaz.)

## 3. Matematik (rapordaki denklem numaraları — kodda yorum olarak aynı numarayı yaz)
x: temiz sRGB ∈[0,1]^{H×W×3}, y: gürültülü, n = y − x.
- (1) sRGB→doğrusal: `lin(x) = x/12.92 (x≤0.04045), ((x+0.055)/1.055)^2.4` ; ters: `srgb(l) = 12.92 l (l≤0.0031308), 1.055 l^{1/2.4} − 0.055`
- (2) G: `y = Q(clip(x + σ_i ε))`, ε~N(0,I) iid
- (3) PG: `l = lin(x)`, `l_y = l + sqrt(a_ic·l + b_ic) ⊙ ε`, `y = Q(clip(srgb(clip(l_y,0,1))))` (kanal başına a,b)
- (4) İlişkili alan: `η = L · (h ⊛ ε)` — h: k×k uzamsal çekirdek (Σh²=1, her kanala aynı, depthwise), L: kanal korelasyon matrisi C'nin Cholesky'si (C = L Lᵀ).
  Kovaryans: Cov(η_c(p), η_c'(p+Δ)) = C_cc' · ρ_h(Δ), ρ_h = h'nin öz-ilintisi (ayrılabilir uzay-kanal modeli).
  GC: (2)'de ε yerine η; PGC: (3)'te ε yerine η.
- (5) Q: 8 bit niceleme `round(255·y)/255`; clip: [0,1].
- (6) NLF uydurma: doğrusal alanda kutu b için v_b = s2/say − (s1/say)², l̄_b = sx/say; ağırlıklı (√say) negatif olmayan
  en küçük kareler `v_b ≈ a·l̄_b + b` (scipy.optimize.nnls), yalnız say ≥ 2000 ve 0.002 < l̄_b < 0.9 kutular.
- (7) Öz-ilinti: normalize artık z (GC için z=n/σ_i, sRGB; PGC için z=(lin(y)−lin(x))/sqrt(a·lin(x)+b)).
  64×64 eğitim yamalarında ortalaması çıkarılmış z için FFT ile dairesel olmayan öz-ilinti (sıfır dolgulu, örtüşme sayısına bölünmüş),
  |Δ|≤r=4 penceresinde kanal ve yama ortalaması → R (9×9), R[0,0]=1. Kanal korelasyonu C: sıfır gecikmede 3×3 korelasyon matrisi.
- (8) Çekirdek tasarımı: R'yi N×N (N=64) ızgaraya merkezli koy, S = max(Re FFT(R), 0) (Wiener–Hinçin), h = IFFT(√S) merkeze kaydır,
  k×k (k=9) kırp, Σh²=1 normalize. Doğrulama: h'nin öz-ilintisi R ile karşılaştırılır (hata raporlanır).
- (9) DnCNN artık öğrenme: `x̂ = y − f_θ(y)`, kayıp `ℒ(θ) = (1/2N) Σ ||f_θ(y_i) − (y_i − x_i)||²` (kodda MSE kullan, ölçek fark etmez).
  Mimari: Conv(3→64)+ReLU, (D−2)×[Conv(64→64)+BN+ReLU], Conv(64→3); 3×3, padding 1. He başlatma.
- (10) PSNR = 10 log10(1/MSE) (veri aralığı 1). SSIM: skimage `structural_similarity(channel_axis=-1, data_range=1.0)`.
- (11) Klasik: Wiener (Lee): `x̂ = μ + max(σ²_yerel − ν², 0)/σ²_yerel · (y − μ)` (scipy.signal.wiener, kanal başına, pencere w, ν = k·σ̂);
  TV (ROF): `min_u ||u − y||²/2 + λ TV(u)` (skimage denoise_tv_chambolle, λ = k·σ̂, channel_axis=-1);
  NLM: `x̂(p) = Σ_q w(p,q) y(q)`, `w ∝ exp(−||P(p)−P(q)||²/h²)` (cv2.fastNlMeansDenoisingColored, h = hColor = k·σ̂·255, şablon 7, arama 21).
  σ̂: `skimage.restoration.estimate_sigma(y, channel_axis=-1, average_sigmas=True)` (kör kestirim). k ve w doğrulamada ızgarayla seçilir.
- (12) Açık kapama oranı: `(PSNR_M − PSNR_G)/(PSNR_Gercek − PSNR_G)`.
- Karmaşıklık: DnCNN çıkarımı O(H·W·k²·C²·D); NLM O(H·W·s²·t²); TV O(H·W·T); Wiener O(H·W·w²).

## 4. Modüller (`gurultu/` paketi)
Her modülün başında kısa Türkçe açıklama, her fonksiyonda docstring. Hücre hücre notebook'a kopyalanacağı için
modüller **paket içi göreli import kullanmasın**; sadece `numpy, scipy, torch, cv2, skimage, pandas, matplotlib` ve
gerektiğinde `from gurultu.X import ...` biçiminde mutlak import. Yan etkisiz olsunlar (import edince iş yapmasın).

### `veri.py`
`KOK, VERI, ISLENMIS, SONUC` yolları; `meta_tablosu()` (pandas, `veri/meta.csv` önbellek); `bolunme_yukle()`;
`egitim_yamalari(adlar) -> (g, t, kaynak)` uint8 [N,64,64,3] ×2 ve int kaynak indisi;
`bloklar(adlar, en_fazla=None) -> (g, t, goruntu_idx)`; `demo_kirpinti(ad)`; `kutu_istatistikleri(ad)`; `to_float(u8)`.

### `gurultu_modeli.py`
`srgb_to_lin / lin_to_srgb` (numpy ve torch sürümleri), `pg_uydur`, `normalize_artik_srgb`, `normalize_artik_lin`,
`ozilinti(z, r=4)`, `kanal_korelasyonu(z)`, `cekirdek_tasarla(R, k=9)`, `cekirdek_ozilinti(h, r=4)`,
`parametreleri_kestir(egitim_adlari) -> dict` ve `parametreleri_kaydet/yukle` (`veri/gurultu_parametreleri.json`:
görüntü başına sigma, a[3], b[3], uydurma R²; global h_srgb, C_srgb, h_lin, C_lin, çekirdek uyum hatası).
Torch üretici: `sentetik_gurultulu(temiz[B,3,H,W], kosul, sigma[B], a[B,3], b[B,3], h, L, gen) -> y[B,3,H,W]` (MPS'te çalışmalı;
ilişkili alan için ε [B,3,H+k−1,W+k−1] → `conv2d(groups=3)` valid → `einsum` ile L). Numpy sarmalayıcı `sentetik_ornek_np(...)`.

### `model.py`
`DnCNN(derinlik=17, kanal=64)`, `parametre_sayisi(m)`, `mac_sayisi(derinlik, kanal, H, W)` (analitik).

### `egitim.py`
`egit(kosul, derinlik, tohum, adim, yigin=32, lr=1e-3, cihaz="mps", ...) -> dict`:
eğitim yamalarını belleğe al, her adımda rastgele B yama + rastgele dihedral (8) artırma (gürültülü/temize aynı),
`Gercek` ise kayıtlı gürültülüyü, değilse `sentetik_gurultulu` ile cihazda üretilen gürültülüyü kullan.
Adam, CosineAnnealingLR(T_max=adim, eta_min=1e-5). Her 50 adımda eğitim kaybı, her `val_her` adımda doğrulama sahnesinin sabit
48 bloğunda (256×256) PSNR kaydı (yalnız öğrenme eğrisi için; **model seçimi yok, son ağırlık kullanılır**).
Çıktılar: `sonuclar/modeller/{kosul}_d{derinlik}_s{tohum}.pt` (state_dict + yapılandırma),
`sonuclar/loglar/egitim_{kosul}_d{derinlik}_s{tohum}.json` (kayıp eğrisi, doğrulama eğrisi, süre, cihaz).
Tekrarlanabilirlik: `random`, `numpy`, `torch` tohumları; batch örnekleme numpy RNG(tohum).

### `klasik.py`, `metrik.py`, `analiz.py`, `cizim.py` → Bölüm 6.

## 5. Betikler (`betikler/`)
- `02_bolunme_ve_parametreler.py`: (bölünme zaten varsa dokunma) gürültü parametrelerini eğitim kümesinden kestir, JSON yaz, özet yazdır.
- `03_egit.py --kosul PGC --derinlik 17 --tohum 0 --adim N` ; `03_kuyruk.sh`: tüm 21 eğitimi sırayla çalıştırır, var olan .pt'yi atlar,
  `caffeinate -i` ile, log'u `sonuclar/loglar/kuyruk.log`'a yazar.
- `04_klasik_ayar.py`, `05_degerlendir.py`, `06_sekiller.py` (Bölüm 6).

## 6. Değerlendirme ve analiz (B ajanı)
- `metrik.py`: `psnr`, `ssim`, `sure_olc`.
- `klasik.py`: `wiener(y,k,w)`, `tv(y,k)`, `nlm(y,k)`, `IZGARA`, `ayarla(...)` → `sonuclar/klasik_ayar.json`.
- `analiz.py`: `dncnn_yukle`, `dncnn_uygula(model, bloklar_float, cihaz, yigin=8)`;
  `degerlendir_hepsi()` → `sonuclar/test_sonuclari.csv` (satır = yöntem × koşul × derinlik × tohum × görüntü × blok: psnr, ssim, sure_ms);
  `ozet_tablo(df)` (görüntü ortalaması → tohum ortalaması ± std; klasikler deterministik, std=0 olarak açıkça işaretlenir);
  `wilcoxon_tablosu(df, ciftler)` (görüntü başına tohum-ortalaması PSNR, eşleştirilmiş iki yönlü Wilcoxon, Holm düzeltmesi, medyan fark);
  `parlaklik_doku_analizi(...)` (temiz luma'nın 8 sabit aralığı ve Sobel büyüklüğünün 8 nicel aralığı için yöntem başına PSNR);
  `en_kotu_ornekler(df, yontem, n=5)`; `acik_kapama(ozet)` (Denklem 12).
- `cizim.py` (300 dpi PNG, `sonuclar/sekiller/`, Türkçe etiket): akış diyagramı (Şekil 1), NLF uyumu, öz-ilinti gerçek vs model,
  gürültü örnekleri (aynı temiz yamada Gerçek/G/GC/PG/PGC artıkları), öğrenme eğrileri (tohum ortalaması ± std gölgesi),
  sonuç çubuk grafiği (hata çubuklu), parlaklık/doku eğrileri, nitel karşılaştırma, en kötü 5 örnek.

## 7. Sonra (C ajanı): notebook, demo, birim testleri
Notebook hocanın şablonundaki 0–10 bölüm sırasını izler, modül kodlarını hücrelere gömer (kendi kendine yeter),
`HIZLI=True` iken kayıtlı veri/modelleri kullanır, yoksa veriyi indirir ve kısa eğitim yapar. Demo: tek hücre `demo(yol)` + `demo_app.py` (Gradio).

## 8. Uygulamada tasarımdan sapmalar (7 Ara 2026, kesin)
Bunlar rapora ve notebook'a aynen yansıtılmalı.
1. **DnCNN son evrişimi sıfırla başlatılır** (diğerleri He). Gerekçe: He ile başlatılan son katman başlangıçta f(y) std ≈ 0.159 üretiyordu (gerçek gürültü std ≈ 0.054); kayıp ilk adımlarda kimlik kaybının ~24 katıydı ve 300 adımda kimlik düzeyinin altına inmedi. Sıfır başlatmayla başlangıçta x̂ = y olur.
2. **Öğrenme oranı 3e-4** (tasarımda 1e-3), Adam + kosinüs (eta_min 1e-5). 1e-3'te ağ "sıfır artık" düzlüğünde uzun süre kalıyordu (Gercek 1000 adım: 1e-3 → 32.57 dB, 3e-4 → 34.08 dB doğrulama).
3. **Adım sayısı 8000** (yığın 32, yama 64 → 256k yama ≈ 8.4 dönem). 1000 adımda doğrulama PSNR hâlâ hızla artıyordu. Süre: DnCNN-17 ≈ 45 dk, DnCNN-8 ≈ 17 dk; 21 eğitim ≈ 13 saat (MacBook Air M4, MPS, fp32; fp16 ve channels_last hızlandırmadı).
4. Sapma (bias) yalnız ilk ve son evrişimde; BN'li ara evrişimlerde yok (BN zaten kaydırma içerir).
5. Sentetik koşullarda önce gürültü eklenir, sonra gürültülü/temiz çift birlikte dihedral artırılır.
6. Öz-ilinti ve kanal korelasyonu, kırpılmış pikseller maskelenerek hesaplanır; NNLS satırları √(kutu sayısı) ile ağırlıklı.
7. Doğrulama eğrisi: 19 doğrulama görüntüsünden sırayla seçilen 48 blok (yalnız öğrenme eğrisi için; model seçimi yok, son ağırlıklar kullanılır).
8. **Klasik yöntem ayarı:** ilk ızgara k ∈ [0.25, 3.0], Wiener w ∈ {3,5,7}; seçilen değer üst sınırdaysa ızgara bir kez genişletilir (k ∈ {3.5,…,12}, w ∈ {9,11,13,15,19}). Seçilenler (sahne 6, 304 blok): Wiener k=4, w=11 (36.70 dB); TV k=8 (37.33 dB, ızgara 280/304 blokluk sabit tohumlu alt kümede); NLM k=3.5 (35.18 dB). Girdi 27.83 dB. σ̂: estimate_sigma algoritması (db2 HH, MAD/0.6745) numpy ile. Wiener kenarı yansımalı dolgu.
9. Metrikten önce tüm çıktılar 8 bite nicemlenir (5); PSNR en fazla 100 dB'e kırpılır.

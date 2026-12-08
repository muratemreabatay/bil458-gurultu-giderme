# 2. Yöntem

## 2.1 Problem tanımı

Temiz sRGB görüntü $x ∈ [0, 1]^{H×W×3}$, aynı sahnenin gürültülü çekimi $y$ ve gürültü $n = y − x$ olsun. Gürültü giderici $g$, $x̂ = g(y)$ kestirimini üretir; öğrenmeli bir $g$, $(x, y)$ çiftleriyle eğitilir. Bu çalışmada ağ ve eğitim protokolü sabit tutulur, yalnızca eğitimde $y$'yi üreten gürültü modeli değiştirilir. Sinyale bağlı gürültü doğrusal yoğunluk alanında tanımlandığı için sRGB değerleri standart aktarım eğrisiyle doğrusallaştırılır; ters dönüşüm $srgb(·)$ ile gösterilir ve telefonların ton eşlemesi için bir yaklaşımdır:

$$ lin(x) = x / 12,92   (x ≤ 0,04045);     lin(x) = ((x + 0,055) / 1,055)^{2,4}   (x > 0,04045) $$ (1)

## 2.2 Sentetik gürültü modelleri

Dört sentetik koşul 2×2 bir düzen oluşturur: varyans sabit ya da sinyale bağlıdır, gürültü beyaz ya da ilintilidir. Her eğitim yaması, alındığı $i$ görüntüsünden kestirilen parametrelerle gürültülenir; böylece koşullar gürültünün gücünde değil, yapısında ayrışır. G koşulunda $σ_i$, $i$ görüntüsündeki gerçek gürültünün sRGB standart sapmasıdır:

$$ y = Q(clip(x + σ_{i} ε)),     ε ∼ 𝒩(0, I) $$ (2)

PG koşulunda Poisson–Gauss modeli [@foi2008], Poisson bileşeninin Gauss yaklaşımıyla doğrusal alanda uygulanır; $a_{ic}$ ve $b_{ic}$, $c$ kanalının sinyale bağlı (atış) ve sabit (okuma) varyans terimleri, $⊙$ öğe öğe çarpımdır:

$$ l = lin(x),     l_{y} = l + √(a_{ic} l + b_{ic}) ⊙ ε,     y = Q(clip(srgb(clip(l_{y})))) $$ (3)

GC ve PGC koşulları (2) ve (3)'te $ε$ yerine ilintili bir alan $η$ kullanır. $h$ her kanala uygulanan $k × k$ uzamsal çekirdek, $⊛$ evrişim, $L$ ise kanal ilintisi matrisi $C$'nin Cholesky çarpanıdır; böylece $η$ birim varyanslıdır ve kovaryansı $C_{cc'} ρ_h(Δ)$ biçiminde ayrışır ($ρ_h$: $h$'nin öz-ilintisi):

$$ η = L · (h ⊛ ε),     C = L L^{T},     Σ h^{2} = 1 $$ (4)

Bütün koşullarda değerler kırpılır ve gerçek görüntüler gibi 8 bite nicelenir:

$$ clip(u) = min(max(u, 0), 1),     Q(u) = round(255 u) / 255 $$ (5)

Gerçek koşulunda ise SIDD'nin kayıtlı gürültülü yamaları kullanılır; bu koşul ulaşılabilecek başarımın başvuru düzeyidir.

## 2.3 Gürültü parametrelerinin kestirimi

Parametreler yalnızca eğitim görüntülerinden kestirilir; $σ_i$, $n$'nin standart sapmasıdır. Gürültü düzeyi fonksiyonu (NLF) için $lin(x)$ 64 eşit kutuya ayrılır ve kırpılmamış piksellerden her $κ$ kutusunda gürültü varyansı $v_κ$, ortalama yoğunluk $l̄_κ$ ve piksel sayısı $m_κ$ hesaplanır. Yeterince dolu kutularla ($m_κ ≥ 2000$, $0,002 < l̄_κ < 0,9$) her kanal için ağırlıklı, negatif olmayan en küçük kareler problemi çözülür:

$$ (a_{ic}, b_{ic}) = argmin_{a, b ≥ 0} Σ_{κ} m_{κ} (v_{κ} − a l̄_{κ} − b)^{2} $$ (6)

Uzamsal ilinti normalize artıkta ölçülür: GC için $z = n / σ_i$, PGC için $z = (lin(y) − lin(x)) / √(a_{ic} lin(x) + b_{ic})$. 64 × 64 eğitim yamalarında ortalaması çıkarılmış $z̃$'nin öz-ilintisi sıfır dolgulu FFT ile hesaplanır ve yamalar ile kanallar üzerinden havuzlanır ($Ω_j(Δ)$: örtüşen piksel çiftleri, $r = 4$):

$$ R(Δ) = P(Δ) / P(0),     P(Δ) = Σ_{j,c} Σ_{p} z̃_{jc}(p) z̃_{jc}(p + Δ) / Σ_{j,c} |Ω_{j}(Δ)|,     |Δ_{x}|, |Δ_{y}| ≤ r $$ (7)

$C$, aynı artıkların sıfır gecikmedeki 3 × 3 ilinti matrisidir. $R$'yi gerçekleyen çekirdek, Wiener–Hinçin bağıntısına göre güç spektrumunun karekökünden elde edilir: $R$ 64 × 64 sıfır dolgulu bir ızgaranın merkezine konur, $𝓕$ ayrık Fourier dönüşümüdür, sonuç $k = 9$ için kesilip normalize edilir:

$$ S = max(Re 𝓕{R}, 0),     h = kırp_{k×k}(𝓕^{−1}{√S}) / ‖kırp_{k×k}(𝓕^{−1}{√S})‖ $$ (8)

## 2.4 Mimari, kayıp fonksiyonu ve eğitim

DnCNN [@zhang2017] $D$ adet 3 × 3 evrişimden oluşur: Conv(3→64) + ReLU, $D − 2$ adet Conv(64→64) + yığın normalleştirme [@ioffe2015] + ReLU ve Conv(64→3); sapma terimi yalnızca ilk ve son evrişimdedir. Ağ gürültüyü kestirir (artık öğrenme); $N$ yığındaki yama sayısıdır:

$$ x̂ = y − f_{θ}(y),     ℒ(θ) = (1 / 2N) Σ_{j=1}^{N} ‖f_{θ}(y_{j}) − (y_{j} − x_{j})‖^{2} $$ (9)

Ağırlıklar He yöntemiyle [@he2015], son evrişim ise sıfırla başlatılır; böylece eğitim $x̂ = y$ kimlik eşlemesinden başlar. Adam [@kingma2015] ve yeniden başlatmasız kosinüs takvimi [@loshchilov2017] kullanılır. Aynı tohumda bütün koşullar aynı başlangıç ağırlıklarını ve yama/artırma sırasını paylaşır, yalnızca gürültüde ayrışır. Model seçimi yapılmaz, son ağırlıklar değerlendirilir. Eğitim Algoritma 1'de, deneyin akışı {sekil:akis} içinde özetlenmiştir.

::algoritma
Algoritma 1: Gürültü koşulu $M$ ile DnCNN eğitimi (tek tohum)
**Girdi:** eğitim yamaları {($x_j$, $y_j^{gerçek}$, $i_j$)}, parametreler {$σ_i$, $a_i$, $b_i$}, $h$, $L$, koşul $M$, adım $T$, yığın $B$, öğrenme oranı $η_0$
1: $θ$ ← He başlatma (son katman 0); Adam($η_0$); kosinüs takvimi ($T$ adım)
2: **for** $t = 1 … T$ **do**
3:     rastgele $B$ yama seç; her yamanın kaynak görüntüsü $i_j$
4:     **if** $M$ = Gerçek **then** $y_j$ ← kayıtlı SIDD yaması **else** $y_j$ ← (2)–(5) ile $M$ koşulunda üret
5:     $(x_j, y_j)$ çiftine aynı rastgele dihedral dönüşümü uygula (8 seçenek)
6:     $ℒ$ ← (9); $θ$ ← Adam($θ$, $∇_θ ℒ$); öğrenme oranını güncelle
7:     **if** $t$ mod $V$ = 0 **then** doğrulama PSNR'ını kaydet (yalnızca izleme)
8: **return** son $θ$
::son

::sekil akis | Deneyin akış diyagramı. Gürültü parametreleri yalnızca eğitim kümesinden kestirilir, klasik yöntemler doğrulama kümesinde ayarlanır; test kümesine yalnızca son değerlendirmede dokunulur.

## 2.5 Değerlendirme ölçütleri ve klasik temel çizgiler

Bütün çıktılar önce (5) ile 8 bite nicelenir. PSNR veri aralığı 1 ile hesaplanır ve özdeş görüntüde 100 dB ile sınırlanır:

$$ PSNR(x̂, x) = 10 log_{10}(1 / MSE(x̂, x)),     MSE(x̂, x) = (1 / 3HW) Σ_{p,c} (x̂_{c}(p) − x_{c}(p))^{2} $$ (10)

SSIM [@wang2004] 7 × 7 pencerede kanal başına hesaplanıp ortalanır; süre blok başına ölçülür. Eğitim gerektirmeyen üç klasik temel çizgi şunlardır:

$$ Wiener: x̂ = μ + max(s^{2} − ν^{2}, 0) / s^{2} · (y − μ) \\ TV: x̂ = argmin_{u} ½ ‖u − y‖^{2} + λ TV(u) \\ NLM: x̂(p) = Σ_{q} w(p, q) y(q),     w(p, q) ∝ exp(−‖P(p) − P(q)‖^{2} / h_{NLM}^{2}) $$ (11)

Wiener (Lee) süzgecinde [@lee1980] $μ$ ve $s^2$, $w × w$ penceredeki yerel ortalama ve varyanstır. TV, Rudin–Osher–Fatemi modelidir [@rudin1992] ve Chambolle algoritmasıyla çözülür [@chambolle2004]. NLM'de [@buades2005] 7 × 7 yamalar 21 × 21 pencerede aranır. Üç yöntemin gücü de kör kestirilen gürültü düzeyiyle ölçeklenir ($ν = λ = k σ̂$, $h_{NLM} = 255 k σ̂$); $σ̂$, en ince ölçekteki db2 dalgacık katsayılarının MAD / 0,6745 değeridir [@donoho1994]. $k$ ve $w$ yalnızca doğrulama bloklarında ızgara aramasıyla seçilir.

## 2.6 Açık kapama oranı ve istatistiksel sınama

Bir $M$ koşulunun, beyaz Gauss modeli ile gerçek veri arasındaki açığın ne kadarını kapattığı şöyle ölçülür ($γ_M = 0$: DnCNN-G'den farksız, $γ_M = 1$: DnCNN-Gerçek'e eşit):

$$ γ_{M} = (PSNR_{M} − PSNR_{G}) / (PSNR_{Gerçek} − PSNR_{G}) $$ (12)

%95 güven aralığı, test görüntüleri 2000 kez yeniden örneklenerek (bootstrap) bulunur. Yöntem çiftleri, görüntü başına (blok ve tohum ortalamalı) PSNR üzerinde iki yönlü Wilcoxon işaretli sıralar testiyle karşılaştırılır [@wilcoxon1945]; p değerleri Holm yöntemiyle düzeltilir [@holm1979] (α = 0,05) ve etki büyüklüğü olarak $r = (W^+ − W^−) / (W^+ + W^−)$ kullanılır. PSNR ayrıca temiz görüntünün parlaklığına (BT.601 luma, sekiz eşit aralık) ve dokusuna (Sobel gradyanının sekiz nicel dilimi) göre kırılır.

## 2.7 Karmaşıklık analizi ve araç seçimi

DnCNN çıkarımı $O(H W k^2 C^2 D)$ işlem gerektirir ($k = 3$, $C = 64$): 256 × 256 blokta DnCNN-17 için {{mac17}} milyar, DnCNN-8 için {{mac8}} milyar çarp-topla (MAC) işlemi; parametre sayısı DnCNN-17'de {{param17}}, DnCNN-8'de {{param8}} olur. Eğitim $O(T B · 64^2 k^2 C^2 D)$ maliyetlidir; yama başına $O(64^2 k_h^2)$ ($k_h = 9$) gürültü üretimi bunun yanında küçük kalır. Wiener $O(H W w^2)$, TV $O(H W T_{TV})$ ($T_{TV}$ yineleme), NLM $O(H W s^2 t^2)$ ($s = 21$, $t = 7$) maliyetlidir. Ağ ve gürültü üreteci, Apple M4 grafik işlemcisinde (MPS) çalışabilmesi için PyTorch ile yazılmıştır [@paszke2019]; SSIM ve TV için scikit-image [@vanderwalt2014], Wiener, NNLS ve Wilcoxon için SciPy, NLM için OpenCV gibi sınanmış başvuru uygulamaları seçilmiştir. Ortamda PyWavelets bulunmadığından yalnızca $σ̂$, skimage ile aynı algoritmayla NumPy'de yazılmıştır.

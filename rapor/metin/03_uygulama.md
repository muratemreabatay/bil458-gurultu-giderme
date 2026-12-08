# 3. Uygulama

## 3.1 Veri seti, lisans ve bölünme

Deneylerde SIDD veri setinin [@abdelhamed2018] sRGB biçimindeki küçük sürümü (SIDD-Small) kullanılmıştır: {{n_sahne}} sahnenin {{n_telefon}} akıllı telefonla farklı ISO ve ışık koşullarında çekilmiş {{n_cift}} gürültülü/temiz çifti ({{telefon_dagilimi}}). ISO değerleri {{iso_min}}–{{iso_max}} arasındadır; ışık düzeyine göre {{isik_dagilimi}} görüntü vardır. Gürültülü görüntülerin PSNR'ı {{girdi_psnr_min}}–{{girdi_psnr_max}} dB aralığındadır (ortanca {{girdi_psnr_medyan}} dB). Proje sayfasına göre veri seti MIT lisanslıdır [@siddweb]. Resmî sunucuya çalışma sırasında (Aralık 2026) erişilemediği için aynı klasör yapısını taşıyan Hugging Face aynası kullanılmıştır [@hfayna]; aynanın kartında lisans "other" olarak işaretli olduğundan resmî sayfadaki lisans esas alınmıştır. Arşiv akış hâlinde okunmuş; her çiftten {{yama_goruntu}} eğitim yaması ({{yama_boy}} × {{yama_boy}}), {{blok_goruntu}} değerlendirme bloğu ({{blok_boy}} × {{blok_boy}}) ve NLF için kutu istatistikleri saklanmıştır ({{islenmis_gb}} GB). Görüntüler ağa 8 bit sRGB değerleri [0, 1] aralığına ölçeklenerek verilir.

Aynı sahne SIDD'de birçok kez çekildiği için görüntü düzeyinde rastgele bir bölünme test sahnesinin içeriğini eğitime sızdırır. Bu nedenle bölünme sahne düzeyindedir: eğitim sahne {{egitim_sahneleri}} ({{n_egitim}} çift), doğrulama sahne {{dogrulama_sahnesi}} ({{n_dogrulama}} çift), test sahne {{test_sahneleri}} ({{n_test}} çift). Test ve doğrulama sahneleri beş telefonun hepsini içerir. SIDD'nin resmî doğrulama blokları eğitim sahneleriyle örtüştüğü için kullanılmamıştır.

## 3.2 Kestirilen parametreler ve klasik yöntemlerin ayarı

Eğitim görüntülerinde $σ_i$, 8 bit ölçekte {{sigma_min}} ile {{sigma_max}} arasındadır (ortanca {{sigma_med}}). NLF uydurmasında (6) kanal başına $R^2$'nin ortancası {{r2_med}} olmuş, kanalların %{{b0_oran}} kadarında okuma terimi $b$ sıfıra oturmuştur. Gürültü belirgin biçimde ilintilidir: sRGB alanında birinci gecikmedeki öz-ilinti yatay {{R1_yatay}}, dikey {{R1_dikey}}, çapraz {{R1_capraz}}; kanal ilintileri R–G {{C_RG}}, R–B {{C_RB}}, G–B {{C_GB}} değerindedir. Tasarlanan çekirdeklerin öz-ilintisi ile ölçülen $R$ arasındaki en büyük mutlak fark sRGB alanında {{uyum_srgb}}, doğrusal alanda {{uyum_lin}} olmuştur.

Klasik yöntemlerin $k$ (Wiener için ayrıca $w$) değerleri, doğrulama kümesinin {{val_blok}} bloğunda ortalama PSNR'ı en büyük yapacak biçimde ızgara aramasıyla seçilmiştir. Başlangıç ızgarası ($k ≤ 3$, $w ≤ 7$) sınırına düşen değerler için ızgara bir kez genişletilmiştir ($k ≤ 12$, $w ≤ 19$). {{izgara_genisletme_cumlesi}} {{tv_altkume_cumlesi}} Doğrulamada girdi PSNR'ı {{val_girdi_psnr}} dB iken Wiener {{wiener_psnr}} dB, TV {{tv_psnr}} dB, NLM {{nlm_psnr}} dB vermiştir. Seçilen $k$ değerlerinin ({tablo:deney}) 1'den büyük olması, $σ̂$'nın gürültüyü küçük kestirdiğini gösterir (doğrulamada $σ̂$ ortalaması {{sigma_hat_ort}}, gerçek standart sapma {{val_sigma_gercek}}; 8 bit ölçek): en ince dalgacık ölçeği ilintili gürültünün düşük frekanslı kısmını görmez.

## 3.3 Eğitim ayrıntıları ve varsayımlar

Bütün DnCNN modelleri {tablo:deney}'deki protokolle eğitilmiştir; {{adim}} adım, eğitim yamalarının yaklaşık {{donem}} kez görülmesine karşılık gelir. Gerçek koşuluyla 1000 adımlık ön denemede doğrulama PSNR'ı $η_0 = 10^{−3}$ ile {{on_deneme_lr3}} dB, $η_0 = 3·10^{−4}$ ile {{on_deneme_lr4}} dB olmuş ve PSNR hâlâ arttığı için adım sayısı {{adim}} seçilmiştir. He başlatmalı son katman başlangıçta standart sapması {{he_artik_std}} olan bir artık üretirken gerçek gürültünün standart sapması yaklaşık {{gercek_gurultu_std}} olduğundan son katman sıfırla başlatılmıştır. Doğrulama PSNR'ı her {{val_her}} adımda sabit {{val_blok_egitim}} blokta izlenir. DnCNN-17 beş koşulda, DnCNN-8 ise G ve Gerçek koşullarında üçer tohumla eğitilmiştir (toplam {{n_model_beklenen}} model). {{egitim_suresi_cumlesi}} Temel varsayımlar şunlardır: (i) SIDD'nin çok sayıda kareden elde edilen temiz referansları gürültüsüzdür [@abdelhamed2018]; (ii) gürültü parametreleri görüntü içinde sabittir, çekirdek ve kanal ilintisi bütün telefonlar için ortaktır; (iii) sRGB eğrisi (1) ton eşlemeye yeterli bir yaklaşımdır; (iv) 256 × 256 bloklar tam görüntüyü temsil eder.

::tablo deney [3119,6519] | Deney düzeneği.
| Özellik | Değer |
| Veri seti | SIDD-Small, sRGB [@abdelhamed2018]; MIT lisansı [@siddweb]; Hugging Face aynası [@hfayna] |
| Görüntü çifti (eğitim / doğr. / test) | {{n_egitim}} / {{n_dogrulama}} / {{n_test}} (sahne {{egitim_sahneleri_kisa}} / {{dogrulama_sahnesi}} / {{test_sahneleri_kisa}}) |
| Girdi boyutu | Eğitim: {{egitim_yama}} yama ({{yama_boy}} × {{yama_boy}}); doğrulama: {{dogrulama_blok}}, test: {{test_blok}} blok ({{blok_boy}} × {{blok_boy}}) |
| Ağ | DnCNN-17 ({{param17}} parametre) ve DnCNN-8 ({{param8}}); 64 kanal, 3 × 3 çekirdek |
| Optimizasyon | Adam, $η_0$ = {{lr}}, kosinüs ($η_{min}$ = {{eta_min}}), yığın {{yigin}}, {{adim}} adım, tohum 0, 1, 2; model seçimi yok |
| Artırma / gürültü | Dihedral dönüşüm (8 seçenek, çiftin iki üyesine aynı); sentetik gürültü her adımda GPU'da (2)–(5) |
| Klasik yöntemler | Wiener ($k$ = {{wiener_k}}, $w$ = {{wiener_w}}), TV ($k$ = {{tv_k}}), NLM ($k$ = {{nlm_k}}); doğrulamada ızgara araması |
| Donanım / yazılım | {{donanim}}; {{surumler}} |
::son

**Kod yapısı.** Kod, bir Python paketi (`gurultu/`) ve bu paketi sırayla çağıran betiklerden (`betikler/`) oluşur: `veri.py` veriyi ve bölünmeyi yükler, `gurultu_modeli.py` (1)–(8) denklemlerini, `model.py` DnCNN'i, `egitim.py` Algoritma 1'i, `klasik.py` klasik yöntemleri ve ızgara aramasını, `metrik.py` ölçütleri, `analiz.py` değerlendirme ve istatistikleri, `cizim.py` şekilleri içerir. Koddaki yorumlar denklem numaralarını taşır; birim testleri `testler/` klasöründedir (Bölüm 6), kritik fonksiyonlar Ek A'dadır.

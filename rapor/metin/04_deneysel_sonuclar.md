<!--
Sayılar sonuç dosyalarından otomatik gelir ({{...}} yuvaları); yorumlar 8 Ara 2026 test sonuçlarına göre yazıldı. Kaynak dosyalar:
sonuclar/tablolar/{ozet_tablo,wilcoxon,acik_kapama}.csv, sonuclar/test_sonuclari.csv,
sonuclar/parlaklik_doku.csv, sonuclar/loglar/egitim_*.json, sonuclar/sekiller/*.png
Sayfa sınırı nedeniyle parlaklık/doku şekli (sekil07) rapora alınmadı; sayıları 5.1'de.
-->
# 4. Deneysel Sonuçlar

Sayılar test kümesinin {{n_test}} görüntüsündeki {{test_blok}} blok üzerinden, önce görüntü içinde sonra görüntüler arasında ortalanarak hesaplanmıştır; DnCNN değerleri üç tohumun ortalama ± standart sapmasıdır.

## 4.1 Öğrenme eğrileri

{sekil:ogrenme} eğitim kaybını ve doğrulama PSNR'ını gösterir. Son doğrulama PSNR'ı DnCNN-G için {{val_son_G}} dB, DnCNN-PGC için {{val_son_PGC}} dB, DnCNN-Gerçek için {{val_son_Gercek}} dB'dir; son dört doğrulama noktası arasındaki en büyük değişim {{val_son_degisim}} dB'dir. Doğrulama eğrileri son 2000 adımda belirgin biçimde yataylaşmış ve hiçbir modelde belirgin bir düşüş göstermemiştir; eğitim kaybı da azalmayı sürdürdüğünden aşırı öğrenme belirtisi yoktur. Kayıp değerleri koşullar arasında karşılaştırılamaz, çünkü her koşulun eğitim gürültüsü farklıdır. D = 8 modellerinin hem eğitim kaybı hem doğrulama PSNR'ı eğitimin büyük bölümünde D = 17'den iyidir; yani derin ağ bu adım bütçesinde daha yavaş yakınsamaktadır (Bölüm 4.3). Doğrulama sahnesinde DnCNN-PGC, DnCNN-Gerçek'in biraz önündedir, testte ise sıra tersine döner; tek sahnelik doğrulama kümesi bu kadar küçük farkları ayırmaya yetmez. Bu nedenle model seçimi yapılmamış, son ağırlıklar kullanılmıştır.

::sekil ogrenme | Eğitim kaybı (solda, logaritmik eksen) ve doğrulama PSNR'ı (sağda); üç tohumun ortalaması ± bir standart sapma. Kesikli çizgiler D = 8 modelleridir.

## 4.2 Ana sonuçlar

{tablo:ana} ana sonuçları verir. Klasik temsilci, doğrulamada en yüksek PSNR'ı veren TV'dir (Bölüm 3.2); TV testte {{psnr_TV}} dB vermiştir. DnCNN-G {{psnr_G}} ± {{std_G}} dB, DnCNN-PGC {{psnr_PGC}} ± {{std_PGC}} dB, DnCNN-Gerçek {{psnr_Gercek}} ± {{std_Gercek}} dB elde etmiştir; DnCNN-Gerçek ile DnCNN-G arasındaki açık {{acik_db}} dB'dir. Açık kapama oranı (12) DnCNN-GC için {{oran_GC}} (%95 GA {{ga_GC}}), DnCNN-PG için {{oran_PG}} ({{ga_PG}}), DnCNN-PGC için {{oran_PGC}} ({{ga_PGC}}) değerindedir. PSNR sıralaması DnCNN-G < DnCNN-PG < DnCNN-GC < DnCNN-PGC < DnCNN-Gerçek biçimindedir. Koşullar arasındaki farklar (1–2,5 dB) tohumlar arası standart sapmanın (0,06–0,15 dB) on katından büyüktür; yalnızca DnCNN-PGC ile DnCNN-Gerçek arasındaki fark bu std ile aynı mertebededir ve eşleştirilmiş sınamayla değerlendirilmiştir (Bölüm 4.4). Klasik temsilci TV, DnCNN-G'nin {{tv_g_fark}} dB önündedir. SSIM'de DnCNN-PGC, DnCNN-Gerçek'i geçer; NLM de PSNR'da DnCNN-G'nin gerisindeyken SSIM'de onu geçer, çünkü dokuyu daha iyi korur ({sekil:nitel}). Süre açısından DnCNN-17 bir bloğu GPU'da TV ve NLM'nin CPU'daki süresinden kısa sürede işler; Wiener en hızlı yöntemdir.

::tablo ana | Test kümesi sonuçları (ortalama ± std, üç tohum; † deterministik). Kazanç, girdiye göre PSNR artışıdır; süre blok başına ortancadır (klasik: CPU, σ̂ dahil; DnCNN: {{cihaz_dncnn}}, yığın {{deg_yigin}}).

## 4.3 Ablasyon çalışması

{tablo:ablasyon} iki ablasyonu birlikte verir. Tam model DnCNN-PGC'den ilinti çıkarıldığında (DnCNN-PG) PSNR {{d_PG_PGC}} dB, sinyale bağlı varyans çıkarıldığında (DnCNN-GC) {{d_GC_PGC}} dB, ikisi birden çıkarıldığında (DnCNN-G) {{d_G_PGC}} dB değişmiştir. D = 17'den 8'e inildiğinde parametre sayısı {{param17}} → {{param8}}, blok başına işlem {{mac17}} → {{mac8}} milyar MAC olur; PSNR DnCNN-G'de {{d_G8}} dB, DnCNN-Gerçek'te {{d_Gercek8}} dB değişir. İki bileşenin etkisi benzer büyüklüktedir; ilintinin katkısı biraz daha büyüktür. Tek tek çıkarmanın kayıpları toplamı ({{tek_kayip_toplam}} dB) ikisini birden çıkarmanın kaybına çok yakındır; etkileşim {{etkilesim}} dB'dir, yani iki bileşenin etkisi yaklaşık toplanır. Derinlik ablasyonu D = 8'in lehine çıkmıştır. D = 8'in eğitim kaybı da daha düşük olduğundan bu fark aşırı öğrenmeden değil, D = 17'nin {{adim}} adımda daha yavaş yakınsamasından kaynaklanır ({sekil:ogrenme}). Asıl önemli bulgu, DnCNN-Gerçek ile DnCNN-G arasındaki açığın D = 8'de de {{acik_d8}} dB olarak sürmesidir: DnCNN-G'nin başarısızlığı kapasite eksikliğinden değil, eğitim gürültüsünün yanlış modellenmesinden kaynaklanır. D = 8 ayrıca blok başına {{hiz_kat}} kat daha hızlıdır.

::tablo ablasyon | Ablasyon çalışması. Δ, aynı tohumdaki başvuru modeline göre PSNR farkıdır (ortalama ± std); başvuru, gürültü modeli satırlarında DnCNN-PGC, derinlik satırlarında aynı koşulun D = 17 modelidir.

## 4.4 İstatistiksel sınama

{tablo:wilcoxon} eşleştirilmiş Wilcoxon sınamalarını verir. İlk satır H1'i, sonraki beş satır H2'yi, DnCNN-Gerçek – DnCNN-PGC satırı H3'ü sınar; ardından üç DnCNN modeli klasik temsilci TV ile, son iki satırda D = 8 modelleri D = 17 ile karşılaştırılır. Holm düzeltmesi bütün karşılaştırmalara birlikte uygulanmıştır; {{wil_sayi}} karşılaştırmanın {{wil_anlamli}} tanesinde fark anlamlıdır (α = 0,05). H1'i sınayan karşılaştırmada fark büyük ve tutarlıdır ({{wil_Gercek_G}}). H2'nin beş karşılaştırmasının hepsi anlamlıdır; DnCNN-PG, DnCNN-G'yi 40 görüntünün tamamında geçer ({{wil_PG_G}}). H3'ün karşılaştırmasında DnCNN-Gerçek'in üstünlüğü küçük ama anlamlıdır ({{wil_Gercek_PGC}}). Anlamlı çıkmayan tek karşılaştırma DnCNN-G ile TV'dir ({{wil_G_TV}}): DnCNN-G 40 görüntünün yalnızca 15'inde öndedir, ancak fark yönü görüntüye göre değişir (Bölüm 5.1).

::tablo wilcoxon | Eşleştirilmiş iki yönlü Wilcoxon testi (n = {{n_test}} görüntü; blok ve tohum ortalamalı PSNR; Holm düzeltmeli p). r = (W⁺ − W⁻)/(W⁺ + W⁻); pozitif değer A'nın daha iyi olduğunu gösterir.

## 4.5 Nitel karşılaştırma

{sekil:nitel} iki test bloğunda bütün yöntemlerin çıktılarını gösterir: birincisi düşük ışıkta çekilmiş ve girdi PSNR'ı alt çeyreğe yakın, ikincisi girdi PSNR'ı ortancaya yakın bir bloktur. (a) bloğunda DnCNN-G ve DnCNN-PG çıktılarında girdideki tanecikli, renkli ve düşük frekanslı gürültünün bir kısmı kalmıştır: ilintisiz gürültüyle eğitilen bu modeller kümelenmiş gürültüyü sinyal sanmaktadır. İlinti içeren DnCNN-GC ve DnCNN-PGC bu kalıntıyı büyük ölçüde temizler; DnCNN-PGC bu blokta DnCNN-Gerçek'i bile geçer. Aynı blokta TV, DnCNN-G'nin yaklaşık 4 dB önündedir. (b) bloğunda ince kumaş dokusu öne çıkar: Wiener ve TV dokuyu bulanıklaştırır, NLM dokuyu daha iyi korur. Bu blokta DnCNN-G ve DnCNN-PG, DnCNN-GC, DnCNN-PGC ve DnCNN-Gerçek'ten iyidir; ilintili gürültüyle eğitilen modeller düşük gürültüde ince dokunun bir kısmını gürültü sanıp düzleştirmektedir.

::sekil nitel | Nitel karşılaştırma. Her blokta üst satır gürültülü girdi, klasik yöntemler ve temiz referans; alt satır beş DnCNN koşulu (en küçük tohumlu model). Değerler PSNR (dB) / SSIM'dir.

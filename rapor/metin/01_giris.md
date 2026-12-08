# 1. Giriş

Akıllı telefon kameralarının algılayıcıları küçüktür; özellikle düşük ışıkta ve yüksek ISO değerlerinde belirgin bir gürültü oluşur. Bu nedenle gürültü giderme her telefonun görüntü işleme hattında yer alır ve sonraki görme görevleri için bir ön adımdır. Artık öğrenmesini yığın normalleştirmesiyle birleştiren DnCNN, toplamsal beyaz Gauss gürültüsünde BM3D'den daha yüksek PSNR elde etmiştir [@zhang2017; @dabov2007]. Ancak bu tür ağlar çoğunlukla temiz görüntülere eklenen yapay beyaz Gauss gürültüsüyle eğitilir ve gerçek fotoğraflarda aynı başarıyı göstermez.

Gerçek kamera gürültüsü beyaz Gauss modelinden iki açıdan ayrılır. Ham algılayıcı verisinde varyans sinyale bağlıdır ve Poisson–Gauss modeliyle iyi betimlenir [@foi2008]. Kamera içindeki işlemler (renk ara değerlemesi, gürültü azaltma, ton eşleme, sıkıştırma) ise gürültüyü sRGB görüntüde hem uzamsal olarak hem de renk kanalları arasında ilintili hâle getirir [@guo2019]. Gerçek fotoğraflardan oluşan DND veri setinde, sentetik Gauss gürültüsünde başarılı birçok yöntem BM3D'nin gerisinde kalmıştır [@plotz2017]. SIDD veri seti ise beş akıllı telefonla çekilmiş gerçek gürültülü/temiz çiftler sunar [@abdelhamed2018].

Gerçek çiftlerle eğitim en gerçekçi gürültüyü sağlar, ancak çift toplamak zahmetlidir ve veri belirli telefonlarla sınırlı kalır. Diğer yol daha gerçekçi sentetik gürültüdür: kamera hattını adım adım benzetmek [@guo2019], gürültüyü ters işlemle elde edilen ham alanda eklemek [@brooks2019] ya da daha çok gürültü kaynağını içeren fiziksel bir model kullanmak [@wei2020]. Bu modeller etkilidir, fakat ham veri ya da kamera hattı bilgisi gerektirir ve bileşenlerin katkısı çoğu zaman ayrı ayrı ölçülmez. Wiener süzgeci [@lee1980], toplam değişinti [@rudin1992] ve yerel olmayan ortalamalar [@buades2005] gibi klasik yöntemler eğitim gerektirmez ve yorumlanabilirdir; ancak gürültünün yapısını tek bir düzey parametresiyle hesaba katarlar.

Bu çalışmada yalın, iyi bilinen ve tek bir dizüstü bilgisayarda eğitilebilen DnCNN seçilmiştir. Ağ ve eğitim protokolü sabit tutulup yalnızca eğitim gürültüsü değiştirildiğinde başarım farkları doğrudan gürültü modeline bağlanabilir. Gürültü modeli yalnızca sRGB çiftlerinden kestirilen iki bileşenden (sinyale bağlı varyans, uzamsal/kanal ilintisi) oluşur ve bileşenlerin katkısı 2×2 bir ablasyonla ayrı ayrı ölçülür.

**Araştırma sorusu.** Yapay gürültüyle eğitilen bir DnCNN, gerçek akıllı telefon gürültüsünde gerçek çiftlerle eğitilen aynı ağın ne kadar gerisinde kalır ve bu açığın ne kadarı gürültü modeline sinyale bağlı varyans ve uzamsal/kanal ilintisi eklenerek kapatılabilir?

**Hipotezler.**

- **H1.** Beyaz Gauss gürültüsüyle eğitilen DnCNN-G, gerçek çiftlerle eğitilen DnCNN-Gerçek'in test PSNR'ının belirgin biçimde gerisinde kalır.
- **H2.** Sinyale bağlı varyans (DnCNN-PG) ve ilinti (DnCNN-GC) bileşenlerinin her biri DnCNN-G'yi iyileştirir; ikisi birlikte (DnCNN-PGC) en yüksek sentetik başarımı verir.
- **H3.** İki bileşen birlikte de açığı tamamen kapatmaz (açık kapama oranı < 1), çünkü model kamera hattının yerel işlemlerini içermez.
- **H4.** Sinyale bağlı varyansın katkısı karanlık bölgelerde aydınlık bölgelere göre daha büyüktür.

**Katkılar.**

- Aynı yamalar, başlangıç ağırlıkları ve protokolle beş gürültü koşulunun (2×2 bileşen ablasyonu ve gerçek veri) üç tohumla denetimli karşılaştırılması.
- Gürültü parametrelerinin yalnızca eğitim çiftlerinden kestirilmesi ve ölçülen öz-ilintiyi yeniden üreten çekirdeğin Wiener–Hinçin bağıntısıyla tasarlanması.
- Sızıntısız bölünme üzerinde açık kapama oranı, Wilcoxon + Holm sınaması, parlaklık kırılımı ve başarısızlık analizi; ayarlanmış klasik temel çizgiler ve birim testli, yeniden üretilebilir kod.

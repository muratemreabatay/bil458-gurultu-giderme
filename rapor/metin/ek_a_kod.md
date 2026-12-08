<!--
Ek A: kritik fonksiyonlar kaynak dosyalardan AST ile otomatik çıkarılır (docstring'ler atılır).
En fazla 2–3 sayfa; sayfa sınırı nedeniyle yalnızca gürültü modelinin özgün kısımları alındı
(NLF uydurması, DnCNN ve eğitim döngüsü kod deposunda). Tam kod notebook ve kod deposunda.
-->
::sayfa

# Ek A. Kod

Aşağıda gürültü modelinin kritik fonksiyonları, açıklama metinleri (docstring) çıkarılmış olarak verilmiştir; satır sonlarındaki yorumlar rapordaki denklem numaralarını gösterir. NLF uydurması, DnCNN, eğitim döngüsü, birim testleri ve çalıştırma adımları kod deposunda ({{depo}}) ve notebook'tadır.

::kod gurultu/gurultu_modeli.py:ozilinti | A.1 Öz-ilinti kestirimi, Denklem (7)
::kod gurultu/gurultu_modeli.py:cekirdek_tasarla | A.2 Wiener–Hinçin çekirdek tasarımı, Denklem (8)
::kod gurultu/gurultu_modeli.py:sentetik_gurultulu | A.3 Sentetik gürültü üreteci, Denklem (2)–(5)

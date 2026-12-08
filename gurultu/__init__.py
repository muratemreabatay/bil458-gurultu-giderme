"""BIL458 dönem projesi: sentetikten gerçeğe gürültü giderme.

Modüller (her biri tek başına okunabilir, içe aktarılınca iş yapmaz):
  * veri.py           : yollar, meta tablosu, bölünme, yama/blok okuma
  * gurultu_modeli.py : sRGB eğrisi, NLF uydurma, öz-ilinti, çekirdek tasarımı, sentetik gürültü üreticisi
  * model.py          : DnCNN
  * egitim.py         : eğitim döngüsü
  * klasik.py, metrik.py, analiz.py, cizim.py : değerlendirme ve şekiller

Paket bilerek hiçbir alt modülü otomatik içe aktarmaz.
"""

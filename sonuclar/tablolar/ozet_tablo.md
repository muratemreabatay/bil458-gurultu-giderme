| Yöntem | Tohum | PSNR (dB) | SSIM | Kazanç (dB) | Süre (ms/blok, medyan) |
|---|---|---|---|---|---|
| Gürültülü girdi | det. | 27,36 ± 0,00 † | 0,5344 ± 0,0000 † | 0,00 | 0,0 |
| Wiener | det. | 33,42 ± 0,00 † | 0,7649 ± 0,0000 † | 6,06 | 6,9 |
| TV | det. | 34,37 ± 0,00 † | 0,8262 ± 0,0000 † | 7,02 | 42,1 |
| NLM | det. | 33,12 ± 0,00 † | 0,8392 ± 0,0000 † | 5,76 | 68,5 |
| DnCNN-G | 3 | 33,94 ± 0,08 | 0,8334 ± 0,0005 | 6,58 | 32,8 |
| DnCNN-GC | 3 | 35,11 ± 0,08 | 0,8483 ± 0,0023 | 7,76 | 32,4 |
| DnCNN-PG | 3 | 34,99 ± 0,14 | 0,8506 ± 0,0024 | 7,63 | 32,4 |
| DnCNN-PGC | 3 | 36,22 ± 0,06 | 0,8694 ± 0,0030 | 8,87 | 32,7 |
| DnCNN-Gerçek | 3 | 36,44 ± 0,15 | 0,8641 ± 0,0041 | 9,08 | 32,3 |
| DnCNN-G (D=8) | 3 | 34,57 ± 0,08 | 0,8522 ± 0,0020 | 7,21 | 13,6 |
| DnCNN-Gerçek (D=8) | 3 | 36,60 ± 0,04 | 0,8737 ± 0,0023 | 9,24 | 13,9 |

† Deterministik yöntem: tohumdan bağımsız tek çalıştırma, std = 0. DnCNN satırlarında ± tohumlar arası standart sapmadır (görüntü ortalaması → tohum ortalaması).

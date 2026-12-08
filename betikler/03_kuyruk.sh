#!/bin/bash
# Tüm 21 DnCNN eğitimini sırayla çalıştırır (15 × DnCNN-17: 5 koşul × 3 tohum; 6 × DnCNN-8: G, Gercek × 3 tohum).
#   * Var olan sonuclar/modeller/*.pt atlanır (yarıda kalan kuyruk aynı komutla sürdürülür).
#   * Bir eğitim hata verirse kuyruk durmaz; hata log'a yazılır, sonraki eğitime geçilir.
#   * Mac'in uyumaması için kendini `caffeinate -i` altında yeniden başlatır.
#   * Çıktı: sonuclar/loglar/kuyruk.log (ayrıca her eğitimin JSON log'u).
# Sıra tohum dışta: önce tohum 0'ın 7 eğitimi, sonra 1, sonra 2 → gece yarıda kesilse bile
# tamamlanmış tohumlar bütün koşulları içerir.
#
# Adım sayısı (hız ölçümü, MacBook Air M4, MPS, fp32, yığın 32, yama 64):
#   DnCNN-17: soğukken 245 ms/adım, fansız kasa ısındıktan sonra (~10–15 dk) 300–335 ms/adım
#   (veri hattı dahil); DnCNN-8: ~125–140 ms/adım. Doğrulama (48 blok) d17'de ~2 sn × 20.
#   ADIM=5000 → DnCNN-17 ≈ 5000 × 0.32–0.34 sn + ~1 dk ≈ 28–30 dk; DnCNN-8 ≈ 12–13 dk.
#   Toplam ≈ 15 × 29 + 6 × 12.5 ≈ 510 dk ≈ 8.5 saat (kötümser 9 saat).
#   7 Ara kararı: 1000 adımda doğrulama PSNR hâlâ hızla artıyordu → ADIM=8000 (≈ 13 saat:
#   DnCNN-17 ≈ 45 dk, DnCNN-8 ≈ 17 dk). Ortam değişkeniyle değiştirilebilir:  ADIM=4000 bash betikler/03_kuyruk.sh
# Kullanım (proje/ klasöründen ya da herhangi bir yerden):  bash betikler/03_kuyruk.sh

set -u
BETIK_KLASORU="$(cd "$(dirname "$0")" && pwd)"
KOK="$(dirname "$BETIK_KLASORU")"
if [ -z "${KUYRUK_KAFEIN:-}" ]; then
    export KUYRUK_KAFEIN=1
    exec caffeinate -i /bin/bash "$0" "$@"
fi

ADIM="${ADIM:-8000}"
if [ -z "${PY:-}" ]; then
    # Varsayılan sıra: proje klasöründeki .venv, bir üstteki .venv, sonra PATH'teki python3
    for ADAY in "$KOK/.venv/bin/python" "$KOK/../.venv/bin/python"; do
        if [ -x "$ADAY" ]; then PY="$ADAY"; break; fi
    done
    PY="${PY:-$(command -v python3)}"
fi
LOG="$KOK/sonuclar/loglar/kuyruk.log"
mkdir -p "$KOK/sonuclar/loglar" "$KOK/sonuclar/modeller"

zaman() { date "+%Y-%m-%d %H:%M:%S"; }
echo "$(zaman) Kuyruk başladı: ADIM=$ADIM, python=$PY" | tee -a "$LOG"

basarili=0; atlanan=0; hatali=0
for TOHUM in 0 1 2; do
    for IS in "G 17" "Gercek 17" "PG 17" "GC 17" "PGC 17" "G 8" "Gercek 8"; do
        set -- $IS; KOSUL=$1; DERINLIK=$2
        PT="$KOK/sonuclar/modeller/${KOSUL}_d${DERINLIK}_s${TOHUM}.pt"
        if [ -f "$PT" ]; then
            echo "$(zaman) Atlandı (var): $(basename "$PT")" | tee -a "$LOG"
            atlanan=$((atlanan + 1)); continue
        fi
        echo "$(zaman) Başlıyor: $KOSUL d$DERINLIK s$TOHUM" | tee -a "$LOG"
        if "$PY" "$BETIK_KLASORU/03_egit.py" --kosul "$KOSUL" --derinlik "$DERINLIK" \
                --tohum "$TOHUM" --adim "$ADIM" >> "$LOG" 2>&1; then
            echo "$(zaman) Bitti: $KOSUL d$DERINLIK s$TOHUM" | tee -a "$LOG"
            basarili=$((basarili + 1))
        else
            echo "$(zaman) HATA: $KOSUL d$DERINLIK s$TOHUM (çıkış kodu $?), sonrakine geçiliyor" | tee -a "$LOG"
            hatali=$((hatali + 1))
        fi
    done
done
echo "$(zaman) Kuyruk bitti: $basarili başarılı, $atlanan atlandı, $hatali hatalı" | tee -a "$LOG"

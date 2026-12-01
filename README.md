# MSE-1063 GeoNova — Kavşak Trafik Durumu Analizi ve Otomatik Rapor Üretimi

**CEN 401 Bitirme Tezi I** | RTEÜ Bilgisayar Mühendisliği | 2026-2027 Güz

## Proje

Görüntü-dil modelleri (VLM) ile hava ve uydu görüntülerinden kavşak trafik durumu analizi ve otomatik Türkçe rapor üretimi.

| Alan | Bilgi |
|---|---|
| Takım | MSE-1063 (GeoNova) |
| Üyeler | M. E. Akbulut (Kpt.) · İ. Acınan · B. Aydın |
| Danışman | Dr. Öğr. Üyesi Mehmet Sevri |

## Yöntem

İki aşamalı hibrit hat:

1. **Algı katmanı:** YOLOv8 + VisDrone-DET ince ayar → araç tespiti, sınıflandırma, kol atama → JSON
2. **Raporlama katmanı:** LLaVA-1.5-7B + LoRA/QLoRA → Türkçe yapılandırılmış rapor + çözüm seçenekleri
3. **Doğrulama:** Rapordaki sayılar algı çıktısıyla karşılaştırılır

Karşılaştırma tabanı: GeoChat (saf VLM)

## Kurulum

```bash
pip install -r requirements.txt
```

Gereksinimler: Python 3.11+, PyTorch (CUDA), Ultralytics

## Veri Seti

VisDrone2019-DET (Zhu vd., IEEE TPAMI, 2022). Veri seti `datasets/` altına indirilir (.gitignore ile hariç tutulmuştur).

Annotation dönüştürme ve istatistik:
```bash
python scripts/prepare_visdrone.py --data-dir datasets/VisDrone
```

## Deneyler

### Sıfır-atış değerlendirme
```bash
python scripts/eval_zeroshot.py --data configs/visdrone.yaml
```

### İnce ayar (EVREN / Colab)

Colab notebook ile:
```
notebooks/train_colab.ipynb
```
Veya doğrudan script:
```bash
python scripts/train_yolo.py --epochs 20 --batch 16
```

## Sonuçlar

| Deney | mAP50 | mAP50-95 | P | R | Ortam |
|---|---|---|---|---|---|
| Sıfır-atış (6 COCO sınıfı) | 0.135 | 0.076 | 0.314 | 0.161 | RTX 3050 Laptop |
| İnce ayar (10 VisDrone sınıfı) | 0.279 | 0.156 | 0.415 | 0.303 | Colab T4 |

Deney sonuçları `results/` dizininde JSON formatında saklanır:
- `results/zeroshot/` — sıfır-atış değerlendirme (yerel RTX 3050, COCO→VisDrone eşleştirmeli)
- `results/finetune/` — ince ayar eğitimi (Colab T4, 20 epoch)
- `results/visdrone_stats_train.json` — train kümesi istatistikleri

## Depo Yapısı

```
configs/visdrone.yaml         # VisDrone veri seti yapılandırması
scripts/prepare_visdrone.py   # Annotation dönüştürme + istatistik
scripts/eval_zeroshot.py      # Sıfır-atış değerlendirme (yerel)
scripts/train_yolo.py         # İnce ayar eğitimi
notebooks/train_colab.ipynb   # EVREN/Colab ince ayar notebook
results/                      # Metrikler, eğitim eğrileri, görseller
```

## YZ Kullanımı

Kod yazımında Claude Code (Anthropic) kullanılmıştır. YZ ile yazılan dosyalar başlıklarında `[AI-assist]` notu içerir. Commit mesajlarında YZ yardımı belirtilmiştir.

## Lisans

Akademik kullanım. VisDrone veri seti kendi lisansına tabidir.

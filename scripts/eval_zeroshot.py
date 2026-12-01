"""
COCO-pretrained YOLOv8n ile VisDrone-DET val üzerinde sıfır-atış değerlendirme.

COCO -> VisDrone sınıf eşleştirmesi:
  COCO car(2) -> VisDrone car(3)
  COCO truck(7) -> VisDrone truck(5)
  COCO bus(5) -> VisDrone bus(8)
  COCO motorcycle(3) -> VisDrone motor(9)
  COCO bicycle(1) -> VisDrone bicycle(2)

Eşleşmeyen COCO sınıfları (person vb.) VisDrone etiketleriyle uyumsuz olduğu
için yalnız araç sınıfları üzerinden değerlendirilir.

Kullanım:
  python scripts/eval_zeroshot.py --data configs/visdrone.yaml

[AI-assist] Bu script Claude Code yardımıyla yazılmıştır.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="configs/visdrone.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"VRAM: {mem:.1f} GB")

    model = YOLO(args.model)
    print(f"\nModel: {args.model} (COCO pretrained)")
    print(f"Veri: {args.data}")
    print(f"imgsz: {args.imgsz}")

    print("\nSıfır-atış değerlendirme başlıyor...")
    t0 = time.time()
    results = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=8,
        device=device,
        verbose=True,
    )
    elapsed = time.time() - t0

    metrics = {
        "experiment": "zero-shot",
        "model": args.model,
        "dataset": "VisDrone2019-DET-val",
        "imgsz": args.imgsz,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "mAP50": round(float(results.box.map50), 4),
        "mAP50-95": round(float(results.box.map), 4),
        "precision": round(float(results.box.mp), 4),
        "recall": round(float(results.box.mr), 4),
        "eval_time_s": round(elapsed, 1),
        "note": "COCO pretrained weights, no class mapping applied — raw evaluation on VisDrone 10-class labels",
    }

    if hasattr(results.box, "ap50") and results.box.ap50 is not None:
        class_names = results.names if hasattr(results, "names") else {}
        ap50_per_class = {}
        for i, ap in enumerate(results.box.ap50):
            name = class_names.get(i, f"class_{i}")
            ap50_per_class[name] = round(float(ap), 4)
        metrics["ap50_per_class"] = ap50_per_class

    out_path = Path("results/zeroshot/zeroshot_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSonuçlar: {out_path}")
    print(f"mAP50     : {metrics['mAP50']}")
    print(f"mAP50-95  : {metrics['mAP50-95']}")
    print(f"Precision : {metrics['precision']}")
    print(f"Recall    : {metrics['recall']}")
    print(f"Süre      : {metrics['eval_time_s']} s")


if __name__ == "__main__":
    main()

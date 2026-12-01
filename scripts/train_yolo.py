"""
YOLOv8n ince ayar — VisDrone2019-DET.

RTX 3050 Laptop (4 GB VRAM) için optimize edilmiş parametreler:
  imgsz=640, batch=4, epochs=10-20

Kullanım:
  python scripts/train_yolo.py --epochs 10 --batch 4

[AI-assist] Bu script Claude Code yardımıyla yazılmıştır.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="configs/visdrone.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", type=str, default="runs/visdrone")
    parser.add_argument("--name", type=str, default="finetune")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz : {device}")
    if device == "cuda":
        print(f"GPU   : {torch.cuda.get_device_name(0)}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"VRAM  : {mem_gb:.1f} GB")

    model = YOLO(args.model)
    print(f"\nModel : {args.model}")
    print(f"Veri  : {args.data}")
    print(f"Epochs: {args.epochs}, Batch: {args.batch}, imgsz: {args.imgsz}")

    t0 = time.time()
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        patience=0,
        workers=4,
        amp=True,
        close_mosaic=5,
        plots=True,
    )
    train_time = time.time() - t0

    val_results = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
    )

    metrics = {
        "experiment": "finetune",
        "model": args.model,
        "dataset": "VisDrone2019-DET",
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "train_time_s": round(train_time, 1),
        "mAP50": round(float(val_results.box.map50), 4),
        "mAP50-95": round(float(val_results.box.map), 4),
        "precision": round(float(val_results.box.mp), 4),
        "recall": round(float(val_results.box.mr), 4),
    }

    if device == "cuda":
        metrics["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 0)

    if hasattr(val_results.box, "ap50") and val_results.box.ap50 is not None:
        class_names = val_results.names if hasattr(val_results, "names") else {}
        ap50_per_class = {}
        for i, ap in enumerate(val_results.box.ap50):
            name = class_names.get(i, f"class_{i}")
            ap50_per_class[name] = round(float(ap), 4)
        metrics["ap50_per_class"] = ap50_per_class

    out_path = Path("results/finetune_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSonuçlar: {out_path}")
    print(f"mAP50     : {metrics['mAP50']}")
    print(f"mAP50-95  : {metrics['mAP50-95']}")
    print(f"Precision : {metrics['precision']}")
    print(f"Recall    : {metrics['recall']}")
    print(f"Eğitim süresi: {metrics['train_time_s']} s")

    run_dir = Path(args.project) / args.name
    result_dir = Path("results")
    for fname in ["results.csv", "results.png", "confusion_matrix.png",
                   "P_curve.png", "R_curve.png", "F1_curve.png", "PR_curve.png"]:
        src = run_dir / fname
        if src.exists():
            shutil.copy2(src, result_dir / fname)
            print(f"  Kopyalandı: {result_dir / fname}")


if __name__ == "__main__":
    main()

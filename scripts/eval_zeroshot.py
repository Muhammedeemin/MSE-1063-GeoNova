"""
COCO-pretrained YOLOv8n ile VisDrone-DET val uzerinde sifir-atis degerlendirme.

VisDrone etiketleri COCO sinif indekslerine donusturulur:
  pedestrian(0), people(1) -> person(0)
  bicycle(2)               -> bicycle(1)
  car(3), van(4)           -> car(2)
  motor(9)                 -> motorcycle(3)
  bus(8)                   -> bus(5)
  truck(5)                 -> truck(7)
  tricycle(6), awning-tricycle(7) -> cikarilir (COCO karsiligi yok)

Kullanim:
  python scripts/eval_zeroshot.py

[AI-assist] Bu script Claude Code yardimiyla yazilmistir.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO

VISDRONE_TO_COCO = {
    0: 0,   # pedestrian -> person
    1: 0,   # people -> person
    2: 1,   # bicycle -> bicycle
    3: 2,   # car -> car
    4: 2,   # van -> car
    5: 7,   # truck -> truck
    8: 5,   # bus -> bus
    9: 3,   # motor -> motorcycle
}
DROPPED_CLASSES = {6, 7}  # tricycle, awning-tricycle


def remap_labels(src_dir: Path, dst_dir: Path) -> int:
    """VisDrone YOLO labels -> COCO-indexed labels. Returns file count."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for lbl in sorted(src_dir.glob("*.txt")):
        lines_out = []
        for line in lbl.read_text().strip().splitlines():
            parts = line.split()
            cls_id = int(parts[0])
            if cls_id in DROPPED_CLASSES:
                continue
            coco_id = VISDRONE_TO_COCO.get(cls_id)
            if coco_id is None:
                continue
            parts[0] = str(coco_id)
            lines_out.append(" ".join(parts))
        if lines_out:
            (dst_dir / lbl.name).write_text("\n".join(lines_out) + "\n")
        else:
            (dst_dir / lbl.name).write_text("")
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--visdrone-val",
        type=str,
        default="datasets/VisDrone/VisDrone2019-DET-val",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"VRAM: {mem:.1f} GB")

    val_dir = Path(args.visdrone_val)
    src_labels = val_dir / "labels"
    src_images = val_dir / "images"
    if not src_labels.exists() or not src_images.exists():
        raise FileNotFoundError(f"Val labels/images not found: {val_dir}")

    # Remap labels to COCO indices
    dst_root = Path("datasets/VisDrone/val_coco_idx")
    dst_labels = dst_root / "labels"
    if dst_labels.exists():
        shutil.rmtree(dst_labels)
    n = remap_labels(src_labels, dst_labels)
    print(f"\n{n} etiket dosyasi COCO indekslerine donusturuldu -> {dst_labels}")

    # Symlink images (or copy path reference via yaml)
    dst_images = dst_root / "images"
    if not dst_images.exists():
        try:
            dst_images.symlink_to(src_images.resolve(), target_is_directory=True)
            print(f"Symlink: {dst_images} -> {src_images.resolve()}")
        except OSError:
            # Windows may not support symlinks; use the same images path in yaml
            print("Symlink olusturulamadi; YAML'da images yolu dogrudan kullanilacak.")

    # Create temporary YAML config with COCO 80-class names
    yaml_path = Path("configs/visdrone_val_cocoidx.yaml")
    images_path = src_images.resolve().as_posix()
    labels_path = dst_labels.resolve().as_posix()
    yaml_content = f"""# VisDrone val with COCO class indices (auto-generated)
path: {dst_root.resolve().as_posix()}
train: images
val: images

names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: airplane
  5: bus
  6: train
  7: truck
  8: boat
  9: traffic light
  10: fire hydrant
  11: stop sign
  12: parking meter
  13: bench
  14: bird
  15: cat
  16: dog
  17: horse
  18: sheep
  19: cow
  20: elephant
  21: bear
  22: zebra
  23: giraffe
  24: backpack
  25: umbrella
  26: handbag
  27: tie
  28: suitcase
  29: frisbee
  30: skis
  31: snowboard
  32: sports ball
  33: kite
  34: baseball bat
  35: baseball glove
  36: skateboard
  37: surfboard
  38: tennis racket
  39: bottle
  40: wine glass
  41: cup
  42: fork
  43: knife
  44: spoon
  45: bowl
  46: banana
  47: apple
  48: sandwich
  49: orange
  50: broccoli
  51: carrot
  52: hot dog
  53: pizza
  54: donut
  55: cake
  56: chair
  57: couch
  58: potted plant
  59: bed
  60: dining table
  61: toilet
  62: tv
  63: laptop
  64: mouse
  65: remote
  66: keyboard
  67: cell phone
  68: microwave
  69: oven
  70: toaster
  71: sink
  72: refrigerator
  73: book
  74: clock
  75: vase
  76: scissors
  77: teddy bear
  78: hair drier
  79: toothbrush
"""
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"YAML: {yaml_path}")

    # If symlink failed, patch images path
    if not dst_images.exists():
        (dst_root / "images").mkdir(parents=True, exist_ok=True)
        # Copy images as last resort
        print("Goruntu klasorunu kopyaliyorum (symlink basarisiz)...")
        if dst_images.exists():
            shutil.rmtree(dst_images)
        shutil.copytree(src_images, dst_images)

    model = YOLO(args.model)
    print(f"\nModel: {args.model} (COCO pretrained)")
    print(f"imgsz: {args.imgsz}")
    print("Yalniz COCO siniflarinda degerlendirme: person, bicycle, car, motorcycle, bus, truck")

    print("\nSifir-atis degerlendirme basliyor...")
    t0 = time.time()
    results = model.val(
        data=str(yaml_path),
        imgsz=args.imgsz,
        batch=8,
        device=device,
        verbose=True,
        classes=[0, 1, 2, 3, 5, 7],
    )
    elapsed = time.time() - t0

    coco_eval_classes = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    metrics = {
        "experiment": "zero-shot",
        "model": args.model,
        "dataset": "VisDrone2019-DET-val",
        "imgsz": args.imgsz,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "eval_classes": list(coco_eval_classes.values()),
        "mAP50": round(float(results.box.map50), 4),
        "mAP50-95": round(float(results.box.map), 4),
        "precision": round(float(results.box.mp), 4),
        "recall": round(float(results.box.mr), 4),
        "eval_time_s": round(elapsed, 1),
        "class_mapping": {
            "pedestrian+people -> person": "VisDrone 0,1 -> COCO 0",
            "bicycle -> bicycle": "VisDrone 2 -> COCO 1",
            "car+van -> car": "VisDrone 3,4 -> COCO 2",
            "motor -> motorcycle": "VisDrone 9 -> COCO 3",
            "bus -> bus": "VisDrone 8 -> COCO 5",
            "truck -> truck": "VisDrone 5 -> COCO 7",
        },
        "note": (
            "VisDrone labels remapped to COCO class indices before evaluation. "
            "tricycle(6) and awning-tricycle(7) dropped — no COCO equivalent. "
            "pedestrian+people merged into person; car+van merged into car. "
            "Evaluation restricted to classes=[0,1,2,3,5,7]."
        ),
    }

    eval_class_ids = [0, 1, 2, 3, 5, 7]
    if hasattr(results.box, "ap50") and results.box.ap50 is not None:
        names = results.names if hasattr(results, "names") else {}
        ap50_per_class = {}
        for i, ap in enumerate(results.box.ap50):
            if i < len(eval_class_ids):
                cls_id = eval_class_ids[i]
                name = names.get(cls_id, f"class_{cls_id}")
                ap50_per_class[name] = round(float(ap), 4)
        metrics["ap50_per_class"] = ap50_per_class

    out_path = Path("results/zeroshot/zeroshot_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSonuclar: {out_path}")
    print(f"mAP50     : {metrics['mAP50']}")
    print(f"mAP50-95  : {metrics['mAP50-95']}")
    print(f"Precision : {metrics['precision']}")
    print(f"Recall    : {metrics['recall']}")
    print(f"Sure      : {metrics['eval_time_s']} s")
    if "ap50_per_class" in metrics:
        print("AP50 per class:")
        for cls, ap in metrics["ap50_per_class"].items():
            print(f"  {cls}: {ap}")


if __name__ == "__main__":
    main()

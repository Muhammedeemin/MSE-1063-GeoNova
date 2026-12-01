"""
VisDrone2019-DET annotation -> YOLO format converter + dataset statistics.

VisDrone annotation format (her satır):
  bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion

object_category: 0=ignored, 1=pedestrian, 2=people, 3=bicycle, 4=car,
  5=van, 6=truck, 7=tricycle, 8=awning-tricycle, 9=bus, 10=motor, 11=others

YOLO'ya dönüşümde: ignored(0) ve others(11) atlanır, kalan 10 sınıf 0-9 arası yeniden numaralandırılır.

Kullanım:
  python scripts/prepare_visdrone.py --data-dir datasets/VisDrone

[AI-assist] Bu script Claude Code yardımıyla yazılmıştır.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

VISDRONE_TO_YOLO = {
    1: 0,   # pedestrian
    2: 1,   # people
    3: 2,   # bicycle
    4: 3,   # car
    5: 4,   # van
    6: 5,   # truck
    7: 6,   # tricycle
    8: 7,   # awning-tricycle
    9: 8,   # bus
    10: 9,  # motor
}

CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]


def convert_annotation(ann_path: Path, label_path: Path, img_w: int, img_h: int) -> list[int]:
    """Tek bir annotation dosyasını YOLO formatına çevirir. Sınıf sayıları döner."""
    counts = []
    lines = []
    for raw in ann_path.read_text(encoding="utf-8").strip().splitlines():
        parts = raw.strip().split(",")
        if len(parts) < 8:
            continue
        cat = int(parts[5])
        if cat not in VISDRONE_TO_YOLO:
            continue
        cls_id = VISDRONE_TO_YOLO[cat]
        bx, by, bw, bh = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
        x_center = (bx + bw / 2) / img_w
        y_center = (by + bh / 2) / img_h
        w_norm = bw / img_w
        h_norm = bh / img_h
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        w_norm = max(0.0, min(1.0, w_norm))
        h_norm = max(0.0, min(1.0, h_norm))
        if w_norm <= 0 or h_norm <= 0:
            continue
        lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")
        counts.append(cls_id)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
    return counts


def get_image_size(img_path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(img_path) as im:
        return im.size  # (width, height)


def process_split(data_dir: Path, split_name: str) -> dict:
    """Bir split (train/val) için annotation dönüştürme ve istatistik."""
    split_dir = data_dir / split_name
    ann_dir = split_dir / "annotations"
    img_dir = split_dir / "images"
    label_dir = split_dir / "labels"

    if not ann_dir.exists():
        print(f"  [!] {ann_dir} bulunamadı, atlanıyor.")
        return {}

    ann_files = sorted(ann_dir.glob("*.txt"))
    total_boxes = Counter()
    img_count = 0
    objects_per_image = []

    for ann_file in ann_files:
        img_name = ann_file.stem + ".jpg"
        img_path = img_dir / img_name
        if not img_path.exists():
            img_name = ann_file.stem + ".png"
            img_path = img_dir / img_name
        if not img_path.exists():
            continue

        img_w, img_h = get_image_size(img_path)
        label_path = label_dir / (ann_file.stem + ".txt")
        counts = convert_annotation(ann_file, label_path, img_w, img_h)
        total_boxes.update(counts)
        objects_per_image.append(len(counts))
        img_count += 1

    total = sum(total_boxes.values())
    avg_obj = total / img_count if img_count > 0 else 0

    stats = {
        "split": split_name,
        "images": img_count,
        "total_boxes": total,
        "avg_objects_per_image": round(avg_obj, 1),
        "class_distribution": {CLASS_NAMES[k]: v for k, v in sorted(total_boxes.items())},
    }

    print(f"\n  {split_name}:")
    print(f"    Görüntü sayısı   : {img_count}")
    print(f"    Toplam kutu      : {total}")
    print(f"    Ort. nesne/görüntü: {avg_obj:.1f}")
    for cls_id in range(10):
        name = CLASS_NAMES[cls_id]
        cnt = total_boxes.get(cls_id, 0)
        pct = cnt / total * 100 if total > 0 else 0
        print(f"    {name:20s}: {cnt:>7d}  ({pct:5.1f}%)")

    return stats


def main():
    parser = argparse.ArgumentParser(description="VisDrone2019-DET → YOLO format converter")
    parser.add_argument("--data-dir", type=str, default="datasets/VisDrone",
                        help="VisDrone veri seti kök dizini")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    print(f"VisDrone veri dizini: {data_dir.resolve()}")

    all_stats = []
    for split in ["VisDrone2019-DET-train", "VisDrone2019-DET-val"]:
        stats = process_split(data_dir, split)
        if stats:
            all_stats.append(stats)

    out_path = Path("results/visdrone_stats.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nİstatistikler kaydedildi: {out_path}")


if __name__ == "__main__":
    main()

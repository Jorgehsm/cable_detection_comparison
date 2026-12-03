import json
import shutil
from pathlib import Path

coco_dir = Path("coco_annotations")
yolo_labels_dir = Path("yolo_annotationn/labels")

if yolo_labels_dir.exists():
    shutil.rmtree(yolo_labels_dir)

for split in ["train", "val", "test"]:
    json_path = coco_dir / f"{split}.json"
    if not json_path.exists():
        continue

    out_dir = yolo_labels_dir / split
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = {img["id"]: img for img in data["images"]}
    anns_by_img = {img_id: [] for img_id in images}

    for ann in data["annotations"]:
        if ann.get("category_id") == 0 and ann.get("segmentation"):
            anns_by_img[ann["image_id"]].append(ann)

    for img_id, img_info in images.items():
        w, h = img_info["width"], img_info["height"]
        stem = Path(img_info["file_name"]).stem
        lines = []

        for ann in anns_by_img[img_id]:
            for seg in ann["segmentation"]:
                if len(seg) < 6:  # Polígono válido precisa de pelo menos 3 pontos (6 valores)
                    continue
                norm_pts = []
                for i in range(0, len(seg), 2):
                    nx = max(0.0, min(1.0, seg[i] / w))
                    ny = max(0.0, min(1.0, seg[i + 1] / h))
                    norm_pts.append(f"{nx:.6f} {ny:.6f}")
                lines.append("0 " + " ".join(norm_pts))

        with open(out_dir / f"{stem}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
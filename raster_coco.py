import json
from pathlib import Path
import cv2
import numpy as np
from pycocotools.coco import COCO


def rasterize_coco_semantic(
    json_path: Path,
    output_masks_dir: Path,
    pixel_value: int = 1,  # Use 1 para treino (CrossEntropy/BCE) ou 255 para visualização
):
  output_masks_dir.mkdir(parents=True, exist_ok=True)
  coco = COCO(str(json_path))

  img_ids = coco.getImgIds()

  for img_id in img_ids:
    img_info = coco.loadImgs(img_id)[0]
    h, w = img_info["height"], img_info["width"]
    img_name = Path(img_info["file_name"]).stem

    # Inicializa máscara preta (fundo = 0)
    semantic_mask = np.zeros((h, w), dtype=np.uint8)

    # Busca todas as anotações dessa imagem (como o JSON já está filtrado, só há 'cable')
    ann_ids = coco.getAnnIds(imgIds=img_id)
    anns = coco.loadAnns(ann_ids)

    for ann in anns:
      instance_mask = coco.annToMask(ann)
      # Funde todas as instâncias de cabo em uma única classe semântica
      semantic_mask[instance_mask == 1] = pixel_value

    # Salva obrigatoriamente em PNG (sem compressão com perda, para não alterar os IDs dos pixels)
    out_path = output_masks_dir / f"{img_name}.png"
    cv2.imwrite(str(out_path), semantic_mask)

  print(f"[OK] {json_path.name}: {len(img_ids)} máscaras geradas em {output_masks_dir}")


if __name__ == "__main__":
  base_dir = Path(".")
  jsons_dir = base_dir / "coco_annotations"
  out_base = Path("semantic_masks")

  for split in ["train", "val", "test"]:
    rasterize_coco_semantic(
        json_path=jsons_dir / f"{split}.json",
        output_masks_dir=out_base / split,
        pixel_value=1,
    )
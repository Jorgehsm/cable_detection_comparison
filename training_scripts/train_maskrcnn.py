from pathlib import Path
import cv2
import numpy as np
from pycocotools.coco import COCO
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


class CocoCableDataset(Dataset):

  def __init__(self, img_dir, json_path):
    self.img_dir = Path(img_dir)
    self.coco = COCO(str(json_path))
    # Filtra imagens que possuem pelo menos 1 anotação válida para evitar erro de target vazio no treino
    self.img_ids = [
        img_id
        for img_id in self.coco.getImgIds()
        if len(self.coco.getAnnIds(imgIds=img_id)) > 0
    ]

  def __len__(self):
    return len(self.img_ids)

  def __getitem__(self, idx):
    img_id = self.img_ids[idx]
    img_info = self.coco.loadImgs(img_id)[0]
    img_path = self.img_dir / Path(img_info["file_name"]).name

    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.as_tensor(img / 255.0, dtype=torch.float32).permute(
        2, 0, 1
    )

    ann_ids = self.coco.getAnnIds(imgIds=img_id)
    anns = self.coco.loadAnns(ann_ids)

    boxes, labels, masks = [], [], []
    for ann in anns:
      x, y, w, h = ann["bbox"]
      if w <= 1 or h <= 1:
        continue
      boxes.append([x, y, x + w, y + h])
      labels.append(1)  # 0 é background no torchvision; 1 = cable
      masks.append(self.coco.annToMask(ann))

    target = {
        "boxes": torch.as_tensor(boxes, dtype=torch.float32),
        "labels": torch.as_tensor(labels, dtype=torch.int64),
        "masks": torch.as_tensor(np.array(masks), dtype=torch.uint8),
        "image_id": torch.tensor([img_id]),
    }
    return img_tensor, target


def get_maskrcnn_model(num_classes=2):  # 1 classe (cable) + background
  model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(
      weights="DEFAULT",
      min_size=720,  # Mantém a altura nativa sem upscaling artificial
      max_size=1280,  # Mantém a largura nativa
  )
  in_features = model.roi_heads.box_predictor.cls_score.in_features
  model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

  in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
  model.roi_heads.mask_predictor = MaskRCNNPredictor(
      in_features_mask, 256, num_classes
  )
  return model

def collate_fn(batch):
  return tuple(zip(*batch))

if __name__ == "__main__":
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  base = Path(".")

  train_ds = CocoCableDataset(
      base / "sized_data", base / "coco_annotations/train.json"
  )
  train_loader = DataLoader(
      train_ds, batch_size=16, num_workers=12, persistent_workers=True, pin_memory=True, shuffle=True, collate_fn=collate_fn
  )

  model = get_maskrcnn_model(num_classes=2).to(device)
  optimizer = torch.optim.AdamW(
      model.parameters(), lr=2e-4, weight_decay=1e-4
  )

  for epoch in range(1, 51):
    model.train()
    total_loss = 0.0
    for imgs, targets in train_loader:
      imgs = [img.to(device) for img in imgs]
      targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

      optimizer.zero_grad()
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss_dict = model(imgs, targets)
        losses = sum(loss for loss in loss_dict.values())

      losses.backward()
      optimizer.step()
      total_loss += losses.item()

    print(
        f"Epoch {epoch:03d} | Mask R-CNN Loss: {total_loss/len(train_loader):.4f}"
    )

  torch.save(model.state_dict(), "maskrcnn_cable.pth")
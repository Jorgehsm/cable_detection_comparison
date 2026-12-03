from pathlib import Path
from semantic_dataset import PowerlineSemanticDataset
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation

MODEL_NAME = "nvidia/segformer-b1-finetuned-ade-512-512"  # Opções: mit-b0 (leve) até mit-b5 (pesado)

if __name__ == "__main__":
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  base = Path(".")

  train_ds = PowerlineSemanticDataset(
      base / "sized_data", base / "semantic_masks/train", is_train=True
  )
  val_ds = PowerlineSemanticDataset(
      base / "sized_data", base / "semantic_masks/val", is_train=False
  )

  train_loader = DataLoader(
      train_ds, batch_size=8, shuffle=True, num_workers=8, pin_memory=True
  )
  val_loader = DataLoader(
      val_ds, batch_size=8, shuffle=False, num_workers=8, pin_memory=True
  )

  model = SegformerForSemanticSegmentation.from_pretrained(
      MODEL_NAME, num_labels=1, ignore_mismatched_sizes=True
  ).to(device)

  dice_loss = smp.losses.DiceLoss(mode="binary")
  bce_loss = torch.nn.BCEWithLogitsLoss()
  # Transformers funcionam melhor com LR menor (6e-5)
  optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=1e-2)
  scaler = torch.amp.GradScaler("cuda")

  best_iou = 0.0
  for epoch in range(1, 51):
    model.train()
    train_loss = 0.0
    for imgs, masks in train_loader:
      imgs, masks = imgs.to(device), masks.to(device)
      optimizer.zero_grad()
      with torch.amp.autocast("cuda"):
        outputs = model(pixel_values=imgs)
        # SegFormer gera logits em 1/4 da resolução; interpola para 640x640
        logits = F.interpolate(
            outputs.logits,
            size=masks.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        loss = 0.5 * dice_loss(logits, masks) + 0.5 * bce_loss(logits, masks)

      scaler.scale(loss).backward()
      scaler.step(optimizer)
      scaler.update()
      train_loss += loss.item()

    model.eval()
    inter, union = 0, 0
    with torch.no_grad():
      for imgs, masks in val_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        with torch.amp.autocast("cuda"):
          logits = F.interpolate(
              model(pixel_values=imgs).logits,
              size=masks.shape[-2:],
              mode="bilinear",
              align_corners=False,
          )
        preds = (torch.sigmoid(logits) > 0.5).float()
        inter += (preds * masks).sum().item()
        union += ((preds + masks) > 0).float().sum().item()

    val_iou = inter / (union + 1e-6)
    print(
        f"[SegFormer] Epoch {epoch:03d} | Loss:"
        f" {train_loss/len(train_loader):.4f} | Val IoU: {val_iou:.4f}"
    )

    if val_iou > best_iou:
      best_iou = val_iou
      model.save_pretrained("segformer_cable_best")
from pathlib import Path
from semantic_dataset import PowerlineSemanticDataset
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

ARCH = "deeplabv3plus"  # Troque entre "unet" e "deeplabv3plus" para o segundo modelo
ENCODER = "resnet34"  # Ex: "resnet34", "resnet50" ou "efficientnet-b3"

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
      train_ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True
  )
  val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=4)

  if ARCH == "unet":
    model = smp.Unet(
        encoder_name=ENCODER, encoder_weights="imagenet", in_channels=3, classes=1
    )
  else:
    model = smp.DeepLabV3Plus(
        encoder_name=ENCODER, encoder_weights="imagenet", in_channels=3, classes=1
    )

  model = model.to(device)

  # Combinação Dice + BCE: essencial para cabos finos não sumirem no gradiente
  dice_loss = smp.losses.DiceLoss(mode="binary")
  bce_loss = torch.nn.BCEWithLogitsLoss()
  optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
  scaler = torch.amp.GradScaler("cuda")

  best_iou = 0.0
  for epoch in range(1, 81):
    model.train()
    train_loss = 0.0
    for imgs, masks in train_loader:
      imgs, masks = imgs.to(device), masks.to(device)
      optimizer.zero_grad()
      with torch.amp.autocast("cuda"):
        logits = model(imgs)
        loss = 0.5 * dice_loss(logits, masks) + 0.5 * bce_loss(logits, masks)
      scaler.scale(loss).backward()
      scaler.step(optimizer)
      scaler.update()
      train_loss += loss.item()

    # Validação (IoU)
    model.eval()
    inter, union = 0, 0
    with torch.no_grad():
      for imgs, masks in val_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = (torch.sigmoid(model(imgs)) > 0.5).float()
        inter += (preds * masks).sum().item()
        union += ((preds + masks) > 0).float().sum().item()

    val_iou = inter / (union + 1e-6)
    print(f"[{ARCH}] Epoch {epoch:03d} | Loss: {train_loss/len(train_loader):.4f} | "f" Val IoU: {val_iou:.4f}")

    if val_iou > best_iou:
      best_iou = val_iou
      print(f"New best: Epoch {epoch:03d} | Loss: {train_loss/len(train_loader):.4f} | "f" Val IoU: {val_iou:.4f}")
      torch.save(model.state_dict(), f"{ARCH}_{ENCODER}_best.pth")
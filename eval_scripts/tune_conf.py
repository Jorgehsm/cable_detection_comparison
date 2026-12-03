from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from ultralytics import YOLO


def build_maskrcnn(num_classes=2):
  model = maskrcnn_resnet50_fpn_v2(
      weights=None, weights_backbone=None, min_size=720, max_size=1280
  )
  in_features = model.roi_heads.box_predictor.cls_score.in_features
  model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
  in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
  model.roi_heads.mask_predictor = MaskRCNNPredictor(
      in_features_mask, 256, num_classes
  )
  return model


def get_val_pairs(base):
  images_dir = base / "sized_data"
  masks_dir = base / "semantic_masks" / "val"  # Usa VAL, nunca TEST
  pairs = []
  for m_path in sorted(masks_dir.glob("*.png")):
    matches = list(images_dir.glob(f"{m_path.stem}.*"))
    if matches:
      pairs.append((matches[0], m_path))
  return pairs


def sweep_thresholds(predictions_cache, thresholds):
  print(
      f"\n{'CONF':>6} | {'IoU':>7} | {'Dice':>7} | {'Precision':>9} |"
      f" {'Recall':>7}"
  )
  print("-" * 48)

  best_conf = None
  best_iou = -1.0

  for conf in thresholds:
    tp, fp, fn = 0, 0, 0
    for scores, inst_masks, gt_mask in predictions_cache:
      keep = scores >= conf
      if keep.sum() > 0:
        pred_mask = (inst_masks[keep].max(dim=0).values > 0.5).float()
      else:
        pred_mask = torch.zeros_like(gt_mask)

      tp += (pred_mask * gt_mask).sum().item()
      fp += (pred_mask * (1 - gt_mask)).sum().item()
      fn += ((1 - pred_mask) * gt_mask).sum().item()

    iou = tp / (tp + fp + fn + 1e-6)
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-6)
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)

    marker = ""
    if iou > best_iou:
      best_iou = iou
      best_conf = conf
      marker = " <-- BEST"

    print(
        f"{conf:6.2f} | {iou:7.4f} | {dice:7.4f} | {prec:9.4f} |"
        f" {rec:7.4f}{marker}"
    )

  return best_conf, best_iou


def evaluate_yolo_val(weights_path, val_pairs, device, thresholds):
  print(f"\n{'='*50}\nCalibrando YOLO26-seg (Conjunto VAL)\n{'='*50}")
  model = YOLO(str(weights_path))
  model.to(device)

  cache = []
  with torch.no_grad():
    for img_path, mask_path in val_pairs:
      gt_np = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
      gt_np = cv2.resize(gt_np, (1280, 736), interpolation=cv2.INTER_NEAREST)
      gt_mask = torch.from_numpy((gt_np > 0).astype(np.float32)).to(device)

      img_bgr = cv2.imread(str(img_path))
      # Roda com conf=0.05 (limiar mínimo da varredura) em FP32 para compatibilidade com GTX 1050
      res = model.predict(
          img_bgr,
          imgsz=1280,
          conf=0.05,
          retina_masks=True,
          verbose=False,
      )[0]

      if res.masks is not None and len(res.masks.data) > 0:
        scores = res.boxes.conf.to(device)
        masks = res.masks.data.float().to(device)
        if masks.shape[-2:] != (736, 1280):
          masks = F.interpolate(
              masks.unsqueeze(1),
              size=(736, 1280),
              mode="bilinear",
              align_corners=False,
          ).squeeze(1)
      else:
        scores = torch.empty((0,), device=device)
        masks = torch.empty((0, 736, 1280), device=device)

      # Move para CPU se a VRAM de 2GB da GTX 1050 ficar apertada
      cache.append((scores.cpu(), (masks > 0.5).cpu(), gt_mask.cpu()))

  best_conf, best_iou = sweep_thresholds(cache, thresholds)
  print(f"\n>>> Melhor CONF para YOLO26-seg: {best_conf:.2f} (Val IoU: {best_iou:.4f})")


def evaluate_maskrcnn_val(weights_path, val_pairs, device, thresholds):
  print(f"\n{'='*50}\nCalibrando Mask R-CNN (Conjunto VAL)\n{'='*50}")
  model = build_maskrcnn(num_classes=2)
  ckpt = torch.load(weights_path, map_location=device, weights_only=True)
  model.load_state_dict(
      ckpt["model_state_dict"]
      if isinstance(ckpt, dict) and "model_state_dict" in ckpt
      else ckpt
  )
  model.to(device)
  model.eval()

  # Reduz o limiar interno do box_score_thresh para 0.05 para capturar todos os candidatos
  model.roi_heads.score_thresh = 0.05

  cache = []
  with torch.no_grad():
    for img_path, mask_path in val_pairs:
      gt_np = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
      gt_np = cv2.resize(gt_np, (1280, 736), interpolation=cv2.INTER_NEAREST)
      gt_mask = torch.from_numpy((gt_np > 0).astype(np.float32))

      img_bgr = cv2.imread(str(img_path))
      img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
      img_rgb = cv2.resize(img_rgb, (1280, 736), interpolation=cv2.INTER_LINEAR)
      img_tensor = (
          torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).to(device)
      )

      out = model([img_tensor])[0]
      scores = out["scores"].cpu()
      masks = (
          (out["masks"][:, 0] > 0.5).cpu()
          if len(scores) > 0
          else torch.empty((0, 736, 1280), dtype=torch.bool)
      )

      cache.append((scores, masks, gt_mask))

  best_conf, best_iou = sweep_thresholds(cache, thresholds)
  print(f"\n>>> Melhor CONF para Mask R-CNN: {best_conf:.2f} (Val IoU: {best_iou:.4f})")


if __name__ == "__main__":
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  base = Path(".")
  val_pairs = get_val_pairs(base)
  print(f"Imagens encontradas na validação: {len(val_pairs)}")

  # Grade de valores de confiança de 0.10 até 0.30 com passo de 0.01
  thresholds = np.arange(0.00, 0.20, 0.01)

  yolo_weights = (
      base / "results" / "yolo" / "segment" / "runs_powerline" / "yolo26_seg" / "weights" / "best.pt"
  )
  maskrcnn_weights = base / "results" / "maskrcnn" / "maskrcnn_cable.pth"

  if yolo_weights.exists():
    evaluate_yolo_val(yolo_weights, val_pairs, device, thresholds)
  if maskrcnn_weights.exists():
    evaluate_maskrcnn_val(maskrcnn_weights, val_pairs, device, thresholds)
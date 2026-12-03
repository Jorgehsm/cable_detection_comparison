from pathlib import Path
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


def build_maskrcnn(num_classes=2):
  # Caso tenha treinado com maskrcnn_resnet50_fpn (v1), troque a linha abaixo
  model = maskrcnn_resnet50_fpn_v2(
      weights=None,
      weights_backbone=None,
      min_size=720,
      max_size=1280,
  )
  in_features = model.roi_heads.box_predictor.cls_score.in_features
  model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

  in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
  model.roi_heads.mask_predictor = MaskRCNNPredictor(
      in_features_mask, 256, num_classes
  )
  return model


if __name__ == "__main__":
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  base = Path(r"C:\Users\Jorge H\RNA\prepared_dataset")

  # Ajuste o caminho para o .pth salvo no treino do Mask R-CNN
  weights_path = base / "results" / "maskrcnn" / "maskrcnn_cable.pth"
  images_dir = base / "sized_data"
  masks_dir = base / "semantic_masks" / "test"

  CONF_THRESH = 0.05

  model = build_maskrcnn(num_classes=2)
  checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
  if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
  else:
    model.load_state_dict(checkpoint)

  model.to(device)
  model.eval()

  # Lista pares de imagem e máscara do conjunto de teste
  mask_files = sorted(masks_dir.glob("*.png"))
  test_pairs = []
  for m_path in mask_files:
    matches = list(images_dir.glob(f"{m_path.stem}.*"))
    if matches:
      test_pairs.append((matches[0], m_path))

  print(f"Total de imagens de teste encontradas: {len(test_pairs)}")

  # Warm-up para medir latência real
  dummy = [torch.rand(3, 736, 1280, device=device)]
  with torch.no_grad(), torch.amp.autocast("cuda"):
    for _ in range(30):
      _ = model(dummy)
  torch.cuda.synchronize()

  tp, fp, fn, tn = 0, 0, 0, 0
  latencies = []

  with torch.no_grad():
    for img_path, mask_path in test_pairs:
      # Carrega máscara Ground Truth em (736, 1280)
      gt_np = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
      gt_np = cv2.resize(gt_np, (1280, 736), interpolation=cv2.INTER_NEAREST)
      gt_mask = torch.from_numpy((gt_np > 0).astype(np.float32)).to(device)

      # Carrega imagem RGB normalizada em [0, 1] no formato (3, 736, 1280)
      img_bgr = cv2.imread(str(img_path))
      img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
      img_rgb = cv2.resize(img_rgb, (1280, 736), interpolation=cv2.INTER_LINEAR)
      img_tensor = (
          torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).to(device)
      )

      torch.cuda.synchronize()
      t0 = time.perf_counter()

      with torch.amp.autocast("cuda"):
        outputs = model([img_tensor])[0]

      keep = outputs["scores"] >= CONF_THRESH
      if keep.sum() > 0:
        # outputs["masks"] possui shape (N, 1, 736, 1280)
        inst_masks = outputs["masks"][keep, 0]
        pred_mask = (inst_masks.max(dim=0).values > 0.5).float()
      else:
        pred_mask = torch.zeros((736, 1280), device=device, dtype=torch.float32)

      torch.cuda.synchronize()
      latencies.append((time.perf_counter() - t0) * 1000.0)

      tp += (pred_mask * gt_mask).sum().item()
      fp += (pred_mask * (1 - gt_mask)).sum().item()
      fn += ((1 - pred_mask) * gt_mask).sum().item()
      tn += ((1 - pred_mask) * (1 - gt_mask)).sum().item()

  iou = tp / (tp + fp + fn + 1e-6)
  dice = (2 * tp) / (2 * tp + fp + fn + 1e-6)
  precision = tp / (tp + fp + 1e-6)
  recall = tp / (tp + fn + 1e-6)
  mean_ms = np.mean(latencies)
  params_m = sum(p.numel() for p in model.parameters()) / 1e6

  print(
      f"\nParams: {params_m:.2f}M | Latency: {mean_ms:.2f} ms"
      f" ({1000/mean_ms:.1f} FPS)"
  )
  print(
      f"IoU: {iou:.4f} | Dice: {dice:.4f} | Precision: {precision:.4f} |"
      f" Recall: {recall:.4f}"
  )

  # Matriz de Confusão
  cm = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
  cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)

  print("\nMatriz de Confusão (Contagem de Pixels):")
  print(cm)
  print("\nMatriz de Confusão Normalizada (% por classe real):")
  print(np.round(cm_norm * 100, 2))

  labels = [
      [
          f"TN\n{tn:,}\n({cm_norm[0,0]*100:.2f}%)",
          f"FP\n{fp:,}\n({cm_norm[0,1]*100:.2f}%)",
      ],
      [
          f"FN\n{fn:,}\n({cm_norm[1,0]*100:.2f}%)",
          f"TP\n{tp:,}\n({cm_norm[1,1]*100:.2f}%)",
      ],
  ]

  plt.figure(figsize=(6, 5))
  sns.heatmap(
      cm_norm,
      annot=labels,
      fmt="",
      cmap="Blues",
      cbar=True,
      vmin=0.0,
      vmax=1.0,
      xticklabels=["Fundo (Previsto)", "Cabo (Previsto)"],
      yticklabels=["Fundo (Real)", "Cabo (Real)"],
  )
  plt.title("Matriz de Confusão - Mask R-CNN")
  plt.tight_layout()
  plt.savefig("confusion_matrix_maskrcnn.png", dpi=300)
  plt.close()
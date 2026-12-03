from pathlib import Path
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from ultralytics import YOLO


if __name__ == "__main__":
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  base = Path(r"C:\Users\Jorge H\RNA\prepared_dataset")

  # Ajuste o caminho para o best.pt gerado pelo treino do YOLO26-seg
  weights_path = base / "results" / "yolo" / "segment" / "runs_powerline" / "yolo26_seg-4" / "weights" / "best.pt"
  images_dir = base / "sized_data"
  masks_dir = base / "semantic_masks" / "test"

  CONF_THRESH = 0.07
  IMGSZ = 1280

  model = YOLO(str(weights_path))
  model.to(device)

  # Lista todas as máscaras do conjunto de teste e localiza as imagens correspondentes
  mask_files = sorted(masks_dir.glob("*.png"))
  test_pairs = []
  for m_path in mask_files:
    # Procura a imagem correspondente em sized_data (.jpg, .png, .jpeg)
    matches = list(images_dir.glob(f"{m_path.stem}.*"))
    if matches:
      test_pairs.append((matches[0], m_path))

  print(f"Total de imagens de teste encontradas: {len(test_pairs)}")

  # Warm-up para medir latência real (com tensor dummy na resolução 736x1280)
  dummy = np.zeros((736, 1280, 3), dtype=np.uint8)
  for _ in range(30):
    _ = model.predict(
        dummy, imgsz=IMGSZ, conf=CONF_THRESH, quantize="fp16", verbose=False
    )
  torch.cuda.synchronize()

  tp, fp, fn, tn = 0, 0, 0, 0
  latencies = []

  with torch.no_grad():
    for img_path, mask_path in test_pairs:
      # Carrega máscara Ground Truth e redimensiona para 736x1280 (padrão do PowerlineSemanticDataset)
      gt_np = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
      gt_np = cv2.resize(gt_np, (1280, 736), interpolation=cv2.INTER_NEAREST)
      gt_mask = torch.from_numpy((gt_np > 0).astype(np.float32)).to(device)

      img_bgr = cv2.imread(str(img_path))

      torch.cuda.synchronize()
      t0 = time.perf_counter()

      results = model.predict(
          img_bgr,
          imgsz=IMGSZ,
          conf=CONF_THRESH,
          quantize="fp16",  # Equivalente ao amp.autocast (FP16)
          retina_masks=True,  # Máscaras na resolução nativa de entrada para preservar cabos finos
          verbose=False,
      )

      res = results[0]
      if res.masks is not None and len(res.masks.data) > 0:
        # Une todas as máscaras de instância em uma única máscara semântica binária
        inst_masks = res.masks.data.float()  # Shape: (N, H_mask, W_mask)
        if inst_masks.shape[-2:] != (736, 1280):
          inst_masks = F.interpolate(
              inst_masks.unsqueeze(1),
              size=(736, 1280),
              mode="bilinear",
              align_corners=False,
          ).squeeze(1)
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
  params_m = sum(p.numel() for p in model.model.parameters()) / 1e6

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
  plt.title("Matriz de Confusão - YOLO26-seg")
  plt.tight_layout()
  plt.savefig("confusion_matrix_yolo26_seg.png", dpi=300)
  plt.close()
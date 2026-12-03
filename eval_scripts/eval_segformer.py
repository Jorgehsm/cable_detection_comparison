from pathlib import Path
import time
import numpy as np
from semantic_dataset import PowerlineSemanticDataset
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation
import matplotlib.pyplot as plt
import seaborn as sns

if __name__ == "__main__":
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  base = Path(r"C:\Users\Jorge H\RNA\prepared_dataset")

  test_ds = PowerlineSemanticDataset(
      base / "sized_data", base / "semantic_masks/test", is_train=False
  )
  test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4)

  model_path = base / "results" / "segformer_cable_best"
  model = SegformerForSemanticSegmentation.from_pretrained(
      model_path
  ).to(device)
  model.eval()

  # Warm-up para medir latência real
  dummy = torch.randn(1, 3, 736, 1280, device=device)
  with torch.no_grad(), torch.amp.autocast("cuda"):
    for _ in range(30):
      _ = model(pixel_values=dummy)
  torch.cuda.synchronize()

  tp, fp, fn, tn = 0, 0, 0, 0
  latencies = []

  with torch.no_grad():
    for imgs, masks in test_loader:
      imgs, masks = imgs.to(device), masks.to(device)

      torch.cuda.synchronize()
      t0 = time.perf_counter()
      with torch.amp.autocast("cuda"):
        logits = F.interpolate(
            model(pixel_values=imgs).logits,
            size=masks.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
      torch.cuda.synchronize()
      latencies.append((time.perf_counter() - t0) * 1000.0)

      preds = (torch.sigmoid(logits) > 0.5).float()
      tp += (preds * masks).sum().item()
      fp += (preds * (1 - masks)).sum().item()
      fn += ((1 - preds) * masks).sum().item()
      tn += ((1 - preds) * (1 - masks)).sum().item()

  iou = tp / (tp + fp + fn + 1e-6)
  dice = (2 * tp) / (2 * tp + fp + fn + 1e-6)
  precision = tp / (tp + fp + 1e-6)
  recall = tp / (tp + fn + 1e-6)
  mean_ms = np.mean(latencies)
  params_m = sum(p.numel() for p in model.parameters()) / 1e6

  print(f"Params: {params_m:.2f}M | Latency: {mean_ms:.2f} ms ({1000/mean_ms:.1f} FPS)")
  print(f"IoU: {iou:.4f} | Dice: {dice:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f}")

  # Matriz no formato padrão: linhas = Real, colunas = Previsto
  # [[TN, FP],
  #  [FN, TP]]
  cm = np.array([[tn, fp], [fn, tp]], dtype=np.int64)

  # Normalização por linha (recall por classe) para evitar distorção pelo fundo
  cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)

  print("\nMatriz de Confusão (Contagem de Pixels):")
  print(cm)
  print("\nMatriz de Confusão Normalizada (% por classe real):")
  print(np.round(cm_norm * 100, 2))

  # Plotagem da figura
  labels = [
      [f"TN\n{tn:,}\n({cm_norm[0,0]*100:.2f}%)", f"FP\n{fp:,}\n({cm_norm[0,1]*100:.2f}%)"],
      [f"FN\n{fn:,}\n({cm_norm[1,0]*100:.2f}%)", f"TP\n{tp:,}\n({cm_norm[1,1]*100:.2f}%)"],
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
  plt.title("Matriz de Confusão - SegFormer")
  plt.tight_layout()
  plt.savefig("confusion_matrix_segformer.png", dpi=300)
  plt.close()
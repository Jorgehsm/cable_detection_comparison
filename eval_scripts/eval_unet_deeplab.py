from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

from semantic_dataset import PowerlineSemanticDataset

def evaluate_model(model_name, model, weights_path, test_loader, device, output_dir):
    print(f"\n{'='*60}")
    print(f"Avaliando: {model_name}")
    print(f"Pesos: {weights_path}")
    print(f"{'='*60}")

    # Carrega o state_dict (suporta tanto checkpoint direto quanto dicionário com 'model_state_dict')
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    # Warm-up para medir latência real
    dummy = torch.randn(1, 3, 736, 1280, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda"):
        for _ in range(30):
            _ = model(dummy)
    torch.cuda.synchronize()

    tp, fp, fn, tn = 0, 0, 0, 0
    latencies = []

    with torch.no_grad():
        for imgs, masks in test_loader:
            imgs, masks = imgs.to(device), masks.to(device)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda"):
                logits = model(imgs)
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
    plt.title(f"Matriz de Confusão - {model_name}")
    plt.tight_layout()

    safe_name = model_name.lower().replace("+", "plus").replace(" ", "_")
    save_path = output_dir / f"confusion_matrix_{safe_name}.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Figura salva em: {save_path}")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = Path(r"C:\Users\Jorge H\RNA\prepared_dataset")
    results_dir = base / "results"

    test_ds = PowerlineSemanticDataset(
        base / "sized_data", base / "semantic_masks/test", is_train=False
    )
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4)

    # Ajuste o encoder_name caso tenha treinado com resnet50 ou efficientnet-b3
    ENCODER = "resnet34"

    models_to_eval = [
        {
            "name": "U-Net",
            "arch": smp.Unet(encoder_name=ENCODER, encoder_weights=None, in_channels=3, classes=1),
            "weights": results_dir / "unet" / "unet_resnet34_best.pth",
        },
        {
            "name": "DeepLabV3+",
            "arch": smp.DeepLabV3Plus(encoder_name=ENCODER, encoder_weights=None, in_channels=3, classes=1),
            "weights": results_dir / "deeplabv3" / "deeplabv3plus_resnet34_best.pth",
        },
    ]

    for item in models_to_eval:
        if item["weights"].exists():
            evaluate_model(
                model_name=item["name"],
                model=item["arch"],
                weights_path=item["weights"],
                test_loader=test_loader,
                device=device,
                output_dir=Path.cwd(),
            )
        else:
            print(f"[AVISO] Arquivo não encontrado: {item['weights']}")
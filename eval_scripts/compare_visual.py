from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from transformers import SegformerForSemanticSegmentation
from ultralytics import YOLO

# Importa o dataset para garantir o exato mesmo pré-processamento (normalização ImageNet)
# usado em eval_unet_deeplab.py e eval_segformer.py
from semantic_dataset import PowerlineSemanticDataset


def build_maskrcnn(num_classes=2):
    model = maskrcnn_resnet50_fpn_v2(
        weights=None,
        weights_backbone=None,
        min_size=720,
        max_size=1280,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def create_overlay(img_rgb: np.ndarray, pred_mask: np.ndarray, gt_mask: np.ndarray = None, alpha: float = 0.55) -> np.ndarray:
    """
    Cria a sobreposição da máscara na imagem real (736x1280).
    - Se gt_mask for passado: Verde = TP (acerto), Vermelho = FP (falso alarme), Azul = FN (cabo perdido).
    - Se gt_mask for None: Pinta apenas a predição do modelo em verde neon.
    """
    overlay = img_rgb.copy()
    pred_bool = pred_mask > 0.5

    if gt_mask is None:
        overlay[pred_bool] = [0, 255, 80]
    else:
        gt_bool = gt_mask > 0.5
        tp = pred_bool & gt_bool
        fp = pred_bool & (~gt_bool)
        fn = (~pred_bool) & gt_bool

        overlay[fn] = [0, 140, 255]   # Azul: Cabo real não detectado (FN)
        overlay[fp] = [255, 40, 40]   # Vermelho: Fundo detectado como cabo (FP)
        overlay[tp] = [0, 255, 80]    # Verde: Acerto (TP)

    return cv2.addWeighted(overlay, alpha, img_rgb, 1 - alpha, 0)


def compute_image_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = pred_mask > 0.5
    gt = gt_mask > 0.5
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    return float(tp / (tp + fp + fn + 1e-6))


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #base = Path(r"C:\Users\Jorge H\RNA\prepared_dataset")
    base = Path(__file__).resolve().parent.parent
    results_dir = base / "results"
    images_dir = base / "sized_data"
    masks_dir = base / "semantic_masks" / "test"

    # =========================================================================
    # 1. ESCOLHA DA IMAGEM DE TESTE
    # =========================================================================
    # Você pode escolher pelo índice (ex: 0, 5, 12) ou definir o nome exato do arquivo:
    TARGET_IMAGE_STEM = None  # Ex: "1_00186" ou None para usar IMAGE_INDEX
    IMAGE_INDEX = 4

    test_ds = PowerlineSemanticDataset(images_dir, masks_dir, is_train=False)
    mask_files = sorted(masks_dir.glob("*.png"))

    if TARGET_IMAGE_STEM is not None:
        idx = next(i for i, p in enumerate(mask_files) if p.stem == TARGET_IMAGE_STEM)
    else:
        idx = IMAGE_INDEX

    mask_path = mask_files[idx]
    #img_path = list(images_dir.glob(f"{mask_path.stem}.*"))[0]
    valid_exts = {".jpg", ".jpeg", ".png"}
    img_path = [p for p in images_dir.glob(f"{mask_path.stem}.*") if p.suffix.lower() in valid_exts][0]
    print(f"Avaliando imagem [{idx}]: {img_path.name}")

    # Pasta onde as imagens comparativas serão salvas
    stem = img_path.stem
    out_dir = Path.cwd() / "visual_comparison" / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # Imagem original RGB redimensionada para 1280x736
    img_bgr = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (1280, 736), interpolation=cv2.INTER_LINEAR)

    # Máscara Ground Truth (736x1280)
    gt_np = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    gt_np = cv2.resize(gt_np, (1280, 736), interpolation=cv2.INTER_NEAREST)
    gt_bin = (gt_np > 0).astype(np.float32)

    # Tensor normalizado via PowerlineSemanticDataset (para U-Net, DeepLabV3+ e SegFormer)
    img_norm_tensor, _ = test_ds[idx]
    img_norm_tensor = img_norm_tensor.unsqueeze(0).to(device)

    predictions = {}

    with torch.no_grad():
        # ---------------------------------------------------------------------
        # 2. U-NET (ResNet-34)
        # ---------------------------------------------------------------------
        unet = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        ckpt = torch.load(results_dir / "unet" / "unet_resnet34_best.pth", map_location=device, weights_only=True)
        unet.load_state_dict(ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt)
        unet.to(device).eval()

        with torch.amp.autocast("cuda"):
            logits = unet(img_norm_tensor)
        predictions["U-Net (ResNet-34)"] = (torch.sigmoid(logits)[0, 0] > 0.5).cpu().numpy().astype(np.float32)

        # ---------------------------------------------------------------------
        # 3. DEEPLABV3+ (ResNet-34)
        # ---------------------------------------------------------------------
        deeplab = smp.DeepLabV3Plus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        ckpt = torch.load(results_dir / "deeplabv3" / "deeplabv3plus_resnet34_best.pth", map_location=device, weights_only=True)
        deeplab.load_state_dict(ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt)
        deeplab.to(device).eval()

        with torch.amp.autocast("cuda"):
            logits = deeplab(img_norm_tensor)
        predictions["DeepLabV3+ (ResNet-34)"] = (torch.sigmoid(logits)[0, 0] > 0.5).cpu().numpy().astype(np.float32)

        # ---------------------------------------------------------------------
        # 4. SEGFORMER (MiT-B1)
        # ---------------------------------------------------------------------
        segformer = SegformerForSemanticSegmentation.from_pretrained(results_dir / "segformer_cable_best").to(device)
        segformer.eval()

        with torch.amp.autocast("cuda"):
            outputs = segformer(pixel_values=img_norm_tensor)
            logits = F.interpolate(outputs.logits, size=(736, 1280), mode="bilinear", align_corners=False)
        predictions["SegFormer (MiT-B1)"] = (torch.sigmoid(logits)[0, 0] > 0.5).cpu().numpy().astype(np.float32)

        # ---------------------------------------------------------------------
        # 5. YOLO26s-seg (CONF_THRESH = 0.07)
        # ---------------------------------------------------------------------
        yolo_weights = results_dir / "yolo" / "segment" / "runs_powerline" / "yolo26_seg-4" / "weights" / "best.pt"
        yolo = YOLO(str(yolo_weights))
        yolo.to(device)

        res = yolo.predict(img_bgr, imgsz=1280, conf=0.07, retina_masks=True, verbose=False)[0]
        if res.masks is not None and len(res.masks.data) > 0:
            inst_masks = res.masks.data.float()
            if inst_masks.shape[-2:] != (736, 1280):
                inst_masks = F.interpolate(inst_masks.unsqueeze(1), size=(736, 1280), mode="bilinear", align_corners=False).squeeze(1)
            pred_yolo = (inst_masks.max(dim=0).values > 0.5).cpu().numpy().astype(np.float32)
        else:
            pred_yolo = np.zeros((736, 1280), dtype=np.float32)
        predictions["YOLO26s-seg (conf=0.07)"] = pred_yolo

        # ---------------------------------------------------------------------
        # 6. MASK R-CNN (CONF_THRESH = 0.05)
        # ---------------------------------------------------------------------
        maskrcnn = build_maskrcnn(num_classes=2)
        ckpt = torch.load(results_dir / "maskrcnn" / "maskrcnn_cable.pth", map_location=device, weights_only=True)
        maskrcnn.load_state_dict(ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt)
        maskrcnn.to(device).eval()

        img_tensor_01 = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).to(device)
        with torch.amp.autocast("cuda"):
            outputs = maskrcnn([img_tensor_01])[0]

        keep = outputs["scores"] >= 0.05
        if keep.sum() > 0:
            inst_masks = outputs["masks"][keep, 0]
            pred_mrcnn = (inst_masks.max(dim=0).values > 0.5).cpu().numpy().astype(np.float32)
        else:
            pred_mrcnn = np.zeros((736, 1280), dtype=np.float32)
        predictions["Mask R-CNN (conf=0.05)"] = pred_mrcnn

    # =========================================================================
    # 7. SALVAMENTO DAS IMAGENS INDIVIDUAIS E GRADE COMPARATIVA
    # =========================================================================
    stem = img_path.stem

    # Salva cada sobreposição individualmente em alta resolução
    for name, pred in predictions.items():
        safe_name = name.split(" ")[0].lower().replace("+", "plus").replace("-", "")
        # Versão 1: Diagnóstico de erro (Verde=TP, Vermelho=FP, Azul=FN)
        ov_diag = create_overlay(img_rgb, pred, gt_bin, alpha=0.6)
        cv2.imwrite(str(out_dir / f"{stem}_{safe_name}_diagnostico.png"), cv2.cvtColor(ov_diag, cv2.COLOR_RGB2BGR))

        # Versão 2: Apenas detecção pura em verde sobre a imagem real
        ov_clean = create_overlay(img_rgb, pred, gt_mask=None, alpha=0.6)
        cv2.imwrite(str(out_dir / f"{stem}_{safe_name}_predicao.png"), cv2.cvtColor(ov_clean, cv2.COLOR_RGB2BGR))

    # Gera figura comparativa 2x3 (Imagem Real/GT + 5 modelos)
    fig, axes = plt.subplots(2, 3, figsize=(18, 8.8))
    axes = axes.flatten()

    # Primeiro quadro: Imagem Real + Ground Truth destacado
    gt_overlay = create_overlay(img_rgb, gt_bin, gt_mask=None, alpha=0.6)
    axes[0].imshow(gt_overlay)
    axes[0].set_title(f"Ground Truth ({stem})", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    for i, (name, pred) in enumerate(predictions.items(), start=1):
        iou_val = compute_image_iou(pred, gt_bin)
        ov = create_overlay(img_rgb, pred, gt_bin, alpha=0.6)
        axes[i].imshow(ov)
        axes[i].set_title(f"{name} | IoU: {iou_val:.4f}", fontsize=11, fontweight="bold")
        axes[i].axis("off")

    fig.suptitle(
        "Comparativo Visual — Verde: Acerto (TP) | Vermelho: Falso Positivo (FP) | Azul: Cabo Perdido (FN)",
        fontsize=12,
    )
    plt.tight_layout()
    grid_path = out_dir / f"{stem}_comparativo_completo.png"
    plt.savefig(grid_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[OK] Arquivos salvos em: {out_dir}")
    print(f"[OK] Grade comparativa: {grid_path}")
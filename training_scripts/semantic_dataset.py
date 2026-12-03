from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class PowerlineSemanticDataset(Dataset):

  def __init__(self, img_dir, mask_dir, img_size=(1280, 736), is_train=True):
    self.img_dir = Path(img_dir)
    self.mask_dir = Path(mask_dir)
    self.mask_paths = sorted(list(self.mask_dir.glob("*.png")))
    self.img_size = img_size
    self.is_train = is_train

    # Normalização padrão ImageNet
    self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

  def __len__(self):
    return len(self.mask_paths)

  def __getitem__(self, idx):
    mask_path = self.mask_paths[idx]
    # Busca a imagem correspondente em sized_data (aceita .jpg ou .png)
    img_path = self.img_dir / f"{mask_path.stem}.jpg"
    if not img_path.exists():
      img_path = self.img_dir / f"{mask_path.stem}.png"

    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    # Redimensionamento: LINEAR para imagem, NEAREST para não sumir com cabos finos
    if (img.shape[1], img.shape[0]) != self.img_size:
      img = cv2.resize(img, self.img_size, interpolation=cv2.INTER_LINEAR)
      mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)

    if self.is_train and np.random.rand() > 0.5:
      img = np.fliplr(img).copy()
      mask = np.fliplr(mask).copy()

    img = (img.astype(np.float32) / 255.0 - self.mean) / self.std
    img_tensor = torch.from_numpy(img).permute(2, 0, 1)

    # Garante binário {0.0, 1.0} independentemente se a máscara foi salva como 1 ou 255
    mask_bin = (mask > 0).astype(np.float32)
    mask_tensor = torch.from_numpy(mask_bin).unsqueeze(0)  # Shape: (1, H, W)

    return img_tensor, mask_tensor
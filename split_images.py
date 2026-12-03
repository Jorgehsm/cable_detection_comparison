from pathlib import Path
import shutil


def split_images_from_txt(
    txt_dir: Path,
    images_src_dir: Path,
    yolo_images_dir: Path,
    move_files: bool = False,  # False = copia (mantém sized_data intacto para Mask R-CNN e semântica)
):
  valid_exts = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]

  for split in ["train", "val", "test"]:
    txt_path = txt_dir / f"{split}.txt"
    if not txt_path.exists():
      print(f"[AVISO] Arquivo não encontrado: {txt_path}")
      continue

    out_split_dir = yolo_images_dir / split
    out_split_dir.mkdir(parents=True, exist_ok=True)

    with open(txt_path, "r", encoding="utf-8") as f:
      # Pega o nome base sem extensão (ex: "04_2220.json" -> "04_2220")
      stems = [Path(line.strip()).stem for line in f if line.strip()]

    copied = 0
    missing = []

    for stem in stems:
      found_img = None
      for ext in valid_exts:
        candidate = images_src_dir / f"{stem}{ext}"
        if candidate.exists():
          found_img = candidate
          break

      if found_img:
        dst_path = out_split_dir / found_img.name
        if move_files:
          shutil.move(str(found_img), str(dst_path))
        else:
          shutil.copy2(found_img, dst_path)
        copied += 1
      else:
        missing.append(stem)

    print(f"[OK] {split}: {copied}/{len(stems)} imagens copiadas.")
    if missing:
      print(
          f"     [!] {len(missing)} imagens não encontradas em sized_data"
          f" (ex: {missing[:3]})"
      )


if __name__ == "__main__":
  base_dir = Path(__file__).resolve().parent

  split_images_from_txt(
      txt_dir=base_dir / "splitting_dataset_txt",
      images_src_dir=base_dir / "sized_data",
      yolo_images_dir=base_dir / "yolo_annotations" / "images",
      move_files=False,
  )
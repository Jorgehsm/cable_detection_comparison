from ultralytics import YOLO

if __name__ == "__main__":
  # Carrega pesos pré-treinados de segmentação (ex: yolo26s-seg.pt ou yolo26m-seg.pt)
  model = YOLO("yolo26s-seg.pt")

  model.train(
      data="yolo_annotations/data.yaml",
      epochs=100,
      imgsz=1280,
      batch=16,
      device=0,
      workers=12,
      project="runs_powerline",
      name="yolo26_seg",
      overlap_mask=True,
      # Reduz mosaic no final para não quebrar a continuidade de cabos finos
      close_mosaic=15,
  )
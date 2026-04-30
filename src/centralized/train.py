import time
from ultralytics import YOLO

in_time = time.time()
model = YOLO("training_weights/yolo11s.pt")

results = model.train(data="datasets/pcb-defect-dataset/global_data.yaml", epochs=300, imgsz=256, name="300e_training_2025_06_11")
print(f"FINAL TIME: {time.time() - in_time}s")
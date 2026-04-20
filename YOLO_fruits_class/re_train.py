from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data=r"C:\Users\Juan Valencia\Desktop\Vision Artificial\YOLO_fruits_class\Fruits-detection\data.yaml",
    epochs=40,
    imgsz=416,
    batch=16,
    name="frutas_model"
)

model.export(format="onnx")
from ultralytics import YOLO

# Load YOLOv8 model (use 'yolov8n.pt' for fast inference, or 'yolov8m.pt' for better accuracy)
model = YOLO("yolov8n.pt")  # You can try 'yolov8s.pt' for better accuracy

# Check model summary
model.info()

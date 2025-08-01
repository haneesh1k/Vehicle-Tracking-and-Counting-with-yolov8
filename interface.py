import cv2
import torch
import torchvision
import pandas as pd
import time
from datetime import datetime
from geopy.geocoders import Nominatim
from torchvision.transforms import ToTensor
import pytesseract
import os

# Load trained model
MODEL_PATH = "vehicle_detection_model.pth"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
in_features = model.roi_heads.box_predictor.cls_score.in_features
num_classes = 91  # Adjust based on dataset
model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# Data storage
output_file = "vehicle_data.xlsx"
df = pd.DataFrame(columns=["Timestamp", "Number Plate", "Speed (km/h)", "Vehicle Type", "Image Path", "Location"])

# Ensure output directory exists
os.makedirs("output_images", exist_ok=True)

# Set up Tesseract OCR
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def get_location():
    geolocator = Nominatim(user_agent="vehicle_tracking")
    try:
        location = geolocator.geocode("Your_Address_Here", timeout=10)
        return f"{location.latitude}, {location.longitude}" if location else "Unknown"
    except:
        return "Unknown"

def detect_number_plate(roi):
    """ Detect number plate using Tesseract OCR. """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    plate_text = pytesseract.image_to_string(gray, config="--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    return plate_text.strip()

def calculate_speed(prev_centroid, current_centroid, elapsed_time):
    if prev_centroid is None or elapsed_time == 0:
        return None
    distance_pixels = ((current_centroid[0] - prev_centroid[0]) ** 2 + (current_centroid[1] - prev_centroid[1]) ** 2) ** 0.5
    real_world_distance = distance_pixels * 0.01  # Example scaling factor
    speed_mps = real_world_distance / elapsed_time
    return speed_mps * 3.6  # Convert to km/h

def process_frame(frame, prev_frame_time, prev_centroids):
    frame = cv2.resize(frame, (640, 480))  # Resize for faster processing
    frame_tensor = ToTensor()(frame).to(device)
    with torch.no_grad():
        predictions = model([frame_tensor])

    boxes = predictions[0]['boxes'].cpu().numpy()
    scores = predictions[0]['scores'].cpu().numpy()
    labels = predictions[0]['labels'].cpu().numpy()

    vehicle_labels = [2, 3, 5, 7]  # COCO Dataset: Car, Motorcycle, Bus, Truck
    current_centroids = {}
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    location = get_location()

    for i, box in enumerate(boxes):
        if scores[i] > 0.7 and labels[i] in vehicle_labels:
            x1, y1, x2, y2 = map(int, box)
            centroid = ((x1 + x2) // 2, (y1 + y2) // 2)
            roi = frame[y1:y2, x1:x2]
            plate_number = detect_number_plate(roi)

            vehicle_type = "Car" if labels[i] == 2 else "Motorcycle" if labels[i] == 3 else "Bus" if labels[i] == 5 else "Truck"
            speed = calculate_speed(prev_centroids.get(i), centroid, time.time() - prev_frame_time)
            image_filename = f"vehicle_{timestamp.replace(':', '-')}.jpg"
            image_path = os.path.join("output_images", image_filename)
            cv2.imwrite(image_path, frame)

            new_row = {
                "Timestamp": timestamp,
                "Number Plate": plate_number,
                "Speed (km/h)": speed if speed is not None else "N/A",
                "Vehicle Type": vehicle_type,
                "Image Path": image_path,
                "Location": location
            }
            global df
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            current_centroids[i] = centroid

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{vehicle_type}, {plate_number}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return frame, current_centroids

# Start real-time detection
cap = cv2.VideoCapture(0)  # Change to video file path if needed
prev_frame_time = time.time()
prev_centroids = {}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame, prev_centroids = process_frame(frame, prev_frame_time, prev_centroids)
    prev_frame_time = time.time()
    
    # Display the frame
    cv2.imshow('Vehicle Tracking', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Save data to Excel
df.to_excel(output_file, index=False)
print(f"Data saved to {output_file}")

cap.release()
cv2.destroyAllWindows()

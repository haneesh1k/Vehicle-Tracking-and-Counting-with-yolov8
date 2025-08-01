import cv2
import torch
import pandas as pd
import time
from datetime import datetime
from geopy.geocoders import Nominatim
from ultralytics import YOLO
import pytesseract
import os

# Load YOLOv8 model (use 'yolov8n.pt' for fast inference, or 'yolov8m.pt' for better accuracy)
model = YOLO("yolov8n.pt")  # You can try 'yolov8s.pt' for better accuracy

# Data storage
output_file = "vehicle_data.xlsx"
df = pd.DataFrame(columns=["Timestamp", "Number Plate", "Speed (km/h)", "Vehicle Type", "Image Path", "Location"])

# Ensure output directory exists
os.makedirs("output_images", exist_ok=True)

# Set up Tesseract OCR (update path if needed)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Vehicle classes in COCO dataset
vehicle_classes = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

def get_location():
    """ Fetch location coordinates (update address if needed) """
    geolocator = Nominatim(user_agent="vehicle_tracking")
    try:
        location = geolocator.geocode("Your_Address_Here", timeout=10)
        return f"{location.latitude}, {location.longitude}" if location else "Unknown"
    except:
        return "Unknown"

def detect_number_plate(roi):
    """ Extract number plate text using Tesseract OCR """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    plate_text = pytesseract.image_to_string(gray, config="--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    return plate_text.strip()

def calculate_speed(prev_centroid, current_centroid, elapsed_time):
    """ Estimate vehicle speed """
    if prev_centroid is None or elapsed_time == 0:
        return None
    distance_pixels = ((current_centroid[0] - prev_centroid[0]) ** 2 + (current_centroid[1] - prev_centroid[1]) ** 2) ** 0.5
    real_world_distance = distance_pixels * 0.01  # Adjust scale factor based on camera setup
    speed_mps = real_world_distance / elapsed_time
    return speed_mps * 3.6  # Convert to km/h

# Start video capture
cap = cv2.VideoCapture(0)  # Change to video file path if needed
prev_frame_time = time.time()
prev_centroids = {}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)  # Perform YOLO detection
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    location = get_location()
    current_centroids = {}

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls.item())
            conf = box.conf.item()
            
            if class_id in vehicle_classes and conf > 0.5:  # Filter only vehicles
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                centroid = ((x1 + x2) // 2, (y1 + y2) // 2)
                roi = frame[y1:y2, x1:x2]
                plate_number = detect_number_plate(roi)

                vehicle_type = vehicle_classes[class_id]
                speed = calculate_speed(prev_centroids.get(class_id), centroid, time.time() - prev_frame_time)
                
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
                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                current_centroids[class_id] = centroid

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{vehicle_type}, {plate_number}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    prev_frame_time = time.time()
    prev_centroids = current_centroids

    # Show the frame
    cv2.imshow('Vehicle Tracking', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Save data to Excel
df.to_excel(output_file, index=False)
print(f"Data saved to {output_file}")

cap.release()
cv2.destroyAllWindows()

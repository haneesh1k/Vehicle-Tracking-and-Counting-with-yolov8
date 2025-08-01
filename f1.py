import cv2
import time
import threading
import queue
from ultralytics import YOLO

# Load YOLOv8 model (using lightweight model for speed)
model = YOLO("yolov8n.pt")

# Queues for frames and results
frame_queue = queue.Queue(maxsize=5)
result_queue = queue.Queue(maxsize=5)

stop_flag = False  # To stop threads gracefully

def capture_frames(source=0):
    cap = cv2.VideoCapture(source)
    while not stop_flag:
        ret, frame = cap.read()
        if not ret:
            break
        # Resize to lower resolution for faster processing
        frame = cv2.resize(frame, (320, 240))
        if not frame_queue.full():
            frame_queue.put(frame)
        else:
            # Drop frame if queue is full
            pass
    cap.release()

def detect_frames():
    while not stop_flag:
        if not frame_queue.empty():
            frame = frame_queue.get()
            # Run YOLO detection
            results = model(frame)
            # Annotate the frame with detections (using built-in plot method)
            annotated_frame = results[0].plot()
            if not result_queue.full():
                result_queue.put(annotated_frame)
        else:
            time.sleep(0.01)  # Brief sleep to reduce CPU load

# Start capture and detection threads
capture_thread = threading.Thread(target=capture_frames, args=(0,))
detect_thread = threading.Thread(target=detect_frames)

capture_thread.start()
detect_thread.start()

# Main loop to display frames
while True:
    if not result_queue.empty():
        output_frame = result_queue.get()
        cv2.imshow("YOLOv8 Detection", output_frame)
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        stop_flag = True
        break

cv2.destroyAllWindows()
capture_thread.join()
detect_thread.join()

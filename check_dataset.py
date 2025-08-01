import os
import json
import cv2
import matplotlib.pyplot as plt
import sys

# Fix Unicode issue in Windows
sys.stdout.reconfigure(encoding='utf-8')

# Define paths
image_dir = "C:/Users/91798/Downloads/vns/dataset/images"       # Change to your image folder
annotation_dir = "C:/Users/91798/Downloads/vns/dataset/annotations"  # Change to your annotation folder

# Get file lists
image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
annotation_files = sorted([f for f in os.listdir(annotation_dir) if f.endswith('.json')])

# Check if the number of images and annotations match
if len(image_files) == len(annotation_files):
    print(f"✅ Image-Annotation Count Match: {len(image_files)} samples.")
else:
    print(f"⚠️ Mismatch: {len(image_files)} images, {len(annotation_files)} annotations.")

# Function to validate bounding boxes
def check_bounding_boxes(image, annotations, img_name):
    img_h, img_w, _ = image.shape

    # Ensure annotations are in dictionary format
    if isinstance(annotations, list):
        objects = annotations  # Assume the list itself contains bounding box data
    elif isinstance(annotations, dict):
        objects = annotations.get("objects", [])  # Extract objects from dictionary
    else:
        print(f"⚠️ Unexpected format in {img_name}")
        return

    for obj in objects:
        try:
            # Extract the bounding box values correctly
            bbox = obj.get("bbox", {})
            xmin = int(bbox.get("xmin", 0))  # Default to 0 if not found
            ymin = int(bbox.get("ymin", 0))
            xmax = int(bbox.get("xmax", 0))
            ymax = int(bbox.get("ymax", 0))
            label = obj.get("label", "Unknown")

            # Check if bounding box is valid
            if xmin < 0 or ymin < 0 or xmax > img_w or ymax > img_h or xmin >= xmax or ymin >= ymax:
                print(f"⚠️ Invalid bounding box in {img_name}: {xmin, ymin, xmax, ymax}")
        except KeyError:
            print(f"⚠️ Missing bounding box keys in {img_name}")

# Select a random image for visualization
if len(image_files) > 0:
    img_name = image_files[0]  # Change this to visualize another image
    img_path = os.path.join(image_dir, img_name)
    ann_path = os.path.join(annotation_dir, img_name.replace(".jpg", ".json"))

    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB for correct display

    with open(ann_path, "r") as f:
        annotations = json.load(f)

    check_bounding_boxes(image, annotations, img_name)

    # Plot image with bounding boxes
    plt.figure(figsize=(6, 8))
    plt.imshow(image)
    plt.title(f"Sample Image: {img_name}")

    # Ensure annotations are a list before plotting
    objects = annotations if isinstance(annotations, list) else annotations.get("objects", [])

    for obj in objects:
        try:
            # Extract the bounding box values correctly
            bbox = obj.get("bbox", {})
            xmin = int(bbox.get("xmin", 0))
            ymin = int(bbox.get("ymin", 0))
            xmax = int(bbox.get("xmax", 0))
            ymax = int(bbox.get("ymax", 0))
            label = obj.get("label", "Unknown")
            plt.gca().add_patch(plt.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, edgecolor='lime', linewidth=2, fill=False))
            plt.text(xmin, ymin-5, label, color='lime', fontsize=10, bbox=dict(facecolor='black', alpha=0.5))
        except KeyError:
            print(f"⚠️ Missing bounding box data in {img_name}")

    plt.show()

else:
    print("No images found in the dataset.")

import os
import json
import cv2
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

# Define paths
DATA_DIR = "C:/Users/91798/Downloads/vns/dataset"
IMG_DIR = os.path.join(DATA_DIR, "images")
ANNOT_DIR = os.path.join(DATA_DIR, "annotations")
IMG_SIZE = (640, 480)

# Custom Dataset class
class VehicleDataset(Dataset):
    def __init__(self, img_dir, annot_dir, transform=None):
        self.img_dir = img_dir
        self.annot_dir = annot_dir
        self.transform = transform
        self.data = self._load_data()
        
        if len(self.data) == 0:
            raise ValueError(f"No valid images with annotations found in {img_dir}.")

    def _load_data(self):
        data = []
        for img_file in os.listdir(self.img_dir):
            if img_file.lower().endswith((".jpg", ".png", ".jpeg")):
                base_name, _ = os.path.splitext(img_file)
                annot_file = os.path.join(self.annot_dir, base_name + ".json")

                if os.path.exists(annot_file):
                    img_path = os.path.join(self.img_dir, img_file)
                    data.append((img_path, annot_file))
                else:
                    print(f"Warning: Annotation file not found for {img_file}")
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, annot_path = self.data[idx]

        # Load image
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Error reading image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, IMG_SIZE)

        # Load annotation
        with open(annot_path, "r") as f:
            annotation = json.load(f)

        boxes = []
        labels = []

        for shape in annotation.get("shapes", []):
            label = shape["label"]
            points = shape["points"]

            if len(points) == 2:
                x_min = min(points[0][0], points[1][0])
                y_min = min(points[0][1], points[1][1])
                x_max = max(points[0][0], points[1][0])
                y_max = max(points[0][1], points[1][1])
                boxes.append([x_min / IMG_SIZE[0], y_min / IMG_SIZE[1], x_max / IMG_SIZE[0], y_max / IMG_SIZE[1]])
                labels.append(1)  # You can customize labels for different vehicles

        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)

        target = {"boxes": boxes, "labels": labels}

        if self.transform:
            image = self.transform(image)

        return image, target

# Data preprocessing
transform = transforms.Compose([
    transforms.ToTensor(),
])

dataset = VehicleDataset(IMG_DIR, ANNOT_DIR, transform=transform)

def collate_fn(batch):
    return tuple(zip(*batch))

# Split dataset into training and testing
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

dataset_train, dataset_test = torch.utils.data.random_split(dataset, [train_size, test_size])

train_loader = DataLoader(dataset_train, batch_size=4, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(dataset_test, batch_size=1, shuffle=False, collate_fn=collate_fn)

print(f"Loaded {len(dataset)} samples: {len(dataset_train)} training and {len(dataset_test)} testing.")

import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor

class VehicleDataset(Dataset):
    def __init__(self, img_dir, annot_dir, transform=None):
        self.img_dir = img_dir
        self.annot_dir = annot_dir
        self.transform = transform

        # Collect all valid image-annotation pairs
        self.samples = []
        for img_file in os.listdir(img_dir):
            if img_file.endswith(('.jpg', '.png')):
                base_name = os.path.splitext(img_file)[0]
                annot_file = os.path.join(annot_dir, base_name + ".json")
                img_path = os.path.join(img_dir, img_file)

                if os.path.exists(annot_file):
                    self.samples.append((img_path, annot_file))
                else:
                    print(f"Warning: No annotation found for {img_file}. Skipping.")

        if len(self.samples) == 0:
            raise ValueError(f"No valid images with annotations found in {img_dir}.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, annotation_path = self.samples[idx]
        
        # Load image
        img = Image.open(img_path).convert("RGB")
        
        # Load annotation
        with open(annotation_path, 'r') as f:
            annotations = json.load(f)

        boxes = []
        labels = []

        # Process each annotation
        for ann in annotations:
            label = ann["label"]
            bbox = ann["bbox"]

            x_min = bbox["xmin"]
            y_min = bbox["ymin"]
            x_max = bbox["xmax"]
            y_max = bbox["ymax"]

            boxes.append([x_min, y_min, x_max, y_max])
            labels.append(label)

        # Convert to tensors
        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)

        target = {"boxes": boxes, "labels": labels}

        # Apply transformations
        if self.transform:
            img = self.transform(img)

        return img, target

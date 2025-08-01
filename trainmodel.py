import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from preproc import VehicleDataset  # Ensure this points to the correct dataset class

# Paths
IMG_DIR = "C:/Users/91798/Downloads/vns/dataset/images"
ANNOT_DIR = "C:/Users/91798/Downloads/vns/dataset/annotations"

# Hyperparameters
BATCH_SIZE = 1  # Reduced batch size to avoid memory issues
NUM_EPOCHS = 10
LEARNING_RATE = 0.0005  # Lowered learning rate for stability

# Custom collate function
def collate_fn(batch):
    return tuple(zip(*batch))

# Load dataset
print("Loading dataset...")
train_dataset = VehicleDataset(IMG_DIR, ANNOT_DIR, transform=ToTensor())
print("Dataset loaded successfully. Total samples:", len(train_dataset))

# Dynamically calculate num_classes
print("Counting labels...")
all_labels = []
for idx, (img, target) in enumerate(train_dataset):
    all_labels.extend(target["labels"].tolist())
    if idx % 10 == 0:  # Print every 10 images
        print(f"Processed {idx} images...")

num_classes = max(all_labels) + 1  # Add 1 for the background class
print(f"Number of classes (including background): {num_classes}")

# Validate labels
top_label = max(all_labels)
if top_label >= num_classes:
    raise ValueError(f"Found label {top_label} exceeding num_classes={num_classes - 1}. Check your annotations.")

# Split data into training and testing
train_size = int(0.8 * len(train_dataset))
test_size = len(train_dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(train_dataset, [train_size, test_size])

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    pin_memory=False  # Set to False for CPU training to reduce memory usage
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    pin_memory=False
)

# Model setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
model = fasterrcnn_resnet50_fpn(weights="DEFAULT")  # Updated for torchvision 0.13+

# Modify the model for your dataset
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)

# Enable gradient checkpointing to reduce memory usage
model.backbone.body.requires_grad_(False)  # Freeze the backbone

model.to(device)

# Optimizer
optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=0.0005)

# Test DataLoader
print("Testing DataLoader...")
for batch_idx, (images, targets) in enumerate(train_loader):
    print(f"Batch {batch_idx+1}: {len(images)} images loaded.")
    if batch_idx == 2:  # Stop after 3 batches
        break

# Training loop
print("Starting training...")
for epoch in range(NUM_EPOCHS):
    model.train()
    epoch_loss = 0.0

    for batch_idx, (images, targets) in enumerate(train_loader):
        # Move data to device
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        # Debugging: Check for NaN/Inf loss
        if torch.isnan(losses) or torch.isinf(losses):
            print(f"NaN/Inf loss detected at Epoch {epoch+1}, Batch {batch_idx}. Skipping batch.")
            continue

        epoch_loss += losses.item()

        # Backward pass
        losses.backward()
        optimizer.step()

        # Synchronize only if using CUDA
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        if batch_idx % 10 == 0:
            print(f"Epoch {epoch+1}, Batch {batch_idx}: Loss = {losses.item():.4f}")

    print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}], Total Loss: {epoch_loss:.4f}")

# Save the model
torch.save(model.state_dict(), "vehicle_detection_model.pth")
print("Model training complete and saved as 'vehicle_detection_model.pth'.")

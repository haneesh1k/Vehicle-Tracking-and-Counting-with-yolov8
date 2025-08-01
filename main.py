from preproc import VehicleDataset
from torchvision.transforms import ToTensor

IMG_DIR = "C:/Users/91798/Downloads/vns/dataset/images"
ANNOT_DIR = "C:/Users/91798/Downloads/vns/dataset/annotations"

dataset = VehicleDataset(IMG_DIR, ANNOT_DIR, transform=ToTensor())
print(f"Total samples: {len(dataset)}")

for img, target in dataset:
    print("Image shape:", img.shape)
    print("Bounding boxes:", target["boxes"])
    print("Labels:", target["labels"])
    break

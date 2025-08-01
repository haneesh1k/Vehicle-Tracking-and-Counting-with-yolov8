import torchvision.transforms as T

def Compose(transforms):
    return T.Compose(transforms)

class RandomHorizontalFlip(T.RandomHorizontalFlip):
    def __init__(self, p=0.5):
        super().__init__(p)

class ToTensor(T.ToTensor):
    def __init__(self):
        super().__init__()
import cv2
import numpy as np
import random
import numpy as np
from PIL import Image, ImageOps
import torch
import torchvision.transforms.functional as F
from torchvision import transforms

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # If using GPU:
    torch.cuda.manual_seed_all(seed)

seed_everything(42)

Weak_DA = transforms.Compose([
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.2
    ),
    transforms.GaussianBlur(kernel_size=5),
])

Move_DA = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),         # Random horizontal flip.
    transforms.RandomAffine(                        # Affine transform to simulate occlusion/rotation.
        degrees=15,
        translate=(0.1, 0.1),                       # Translation perturbation.
        scale=(0.8, 1.2),                           # Scale perturbation.
        shear=10                                    # Shear perturbation.
    ),
])

# Strong augmentation.
Strong_DA = transforms.Compose([
    transforms.RandomApply([
        transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)  # Color perturbation.
    ]),

    transforms.RandomApply([
        transforms.GaussianBlur(kernel_size=5)     # Blur perturbation.
    ]),

])

# img = Image.open("a_0017.jpg")
#
# for i in range(5):
#     weak_img = Weak_DA(img)
#     move_img = Move_DA(img)
#     strong_img = Strong_DA(move_img)
#
#     weak_img.save("./output/weak_b" + str(i) + "_0304.jpg")
#     move_img.save("./output/move_b" + str(i) + "_0304.jpg")
#     strong_img.save("./output/strong_b" + str(i) + "_0304.jpg")

import os
from pathlib import Path
from typing import List
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

DATA_ROOT = Path(r"D:\\cologne\\HyperNetwork\\Data")
TRAIN_DIR = DATA_ROOT / "train"
GOOD_CUT_DIR = TRAIN_DIR / "good_cut"
BAD_CUT_DIR = TRAIN_DIR / "bad_cut"

IMG_SIZE = 384

pil_augs = [
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.20, contrast=0.20),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
]

tensor_augs = [transforms.RandomErasing(p=0.10, scale=(0.02, 0.06), ratio=(0.3, 3.3))]

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
inv_normalize = transforms.Normalize(mean=[-m/s for m, s in zip(mean, std)], std=[1/s for s in std])

def augment_and_save(image_path: Path, num_augments: int):
    img = Image.open(image_path).convert("RGB")
    for i in range(num_augments):
        augmented = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE))] + pil_augs)(img)
        augmented = transforms.ToTensor()(augmented)
        augmented = transforms.Normalize(mean=mean, std=std)(augmented)
        for ta in tensor_augs:
            augmented = ta(augmented)
        augmented = inv_normalize(augmented)
        augmented = transforms.ToPILImage()(augmented)
        save_path = image_path.with_stem(f"{image_path.stem}_aug{i+1}")
        augmented.save(save_path)
        print(f"Saved augmented image: {save_path}")

def process_folder(folder: Path, num_augments: int):
    files = [f for f in folder.glob("*.png") if "_aug" not in f.stem]
    for file in files:
        augment_and_save(file, num_augments)

print("Augmenting good_cut folder with 12 augments...")
process_folder(GOOD_CUT_DIR, 12)  # 17 originals × 12 = 204 augments

print("Augmenting bad_cut folder with 4 augments...")
process_folder(BAD_CUT_DIR, 4)    # 38 originals × 4 = 152 augments

print("Augmentation complete.")
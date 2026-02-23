import os
from typing import List, Tuple

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from transformers import AutoImageProcessor


# ====================================================
# 1. SigLIP2 Processor Normalization
# ====================================================

def get_siglip2_normalization() -> Tuple[List[float], List[float]]:
    """Extract normalization stats from SigLIP2's image processor."""
    processor = AutoImageProcessor.from_pretrained(
        "google/siglip2-base-patch16-224"
    )
    return processor.image_mean, processor.image_std


# ====================================================
# 2. Data Augmentation Transforms
# ====================================================

def get_train_transform(mean: List[float], std: List[float]) -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1
        ),
        transforms.RandomRotation(30),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def get_val_transform(mean: List[float], std: List[float]) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


# ====================================================
# 3. PlantDiseaseDataset
# ====================================================

class PlantDiseaseDataset(Dataset):
    """Dataset for plant disease images using directory structure.

    Expects directory layout:
        data_dir/
            PlantName___DiseaseName/
                image1.jpg
                image2.jpg
            ...
    """

    def __init__(self, data_dir: str, transform: transforms.Compose) -> None:
        self.data_dir = data_dir
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []
        self.classes: List[str] = []
        self.class_to_idx: dict = {}

        self._load_samples()

    def _load_samples(self) -> None:
        class_dirs = sorted(
            d for d in os.listdir(self.data_dir)
            if os.path.isdir(os.path.join(self.data_dir, d))
        )

        self.classes = class_dirs
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_dirs)}

        for cls_name in class_dirs:
            cls_dir = os.path.join(self.data_dir, cls_name)
            for fname in sorted(os.listdir(cls_dir)):
                fpath = os.path.join(cls_dir, fname)
                if os.path.isfile(fpath) and fname.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
                ):
                    self.samples.append((fpath, self.class_to_idx[cls_name]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        pixel_values = self.transform(image)
        return pixel_values, label

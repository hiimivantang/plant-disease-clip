import copy
import os
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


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


# ====================================================
# 4. Device Detection
# ====================================================

def get_device() -> torch.device:
    """Auto-detect device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ====================================================
# 5. SigLIP2 Model Loading and Vision Encoder
# ====================================================

def load_siglip2_vision_encoder(
    device: torch.device,
) -> Tuple[nn.Module, nn.Module]:
    """Load SigLIP2 and extract vision encoder with a frozen copy.

    Returns:
        vision_encoder: The trainable vision encoder (moved to device).
        frozen_encoder: A frozen deep copy for regularization loss.
    """
    model = AutoModel.from_pretrained("google/siglip2-base-patch16-224")
    vision_encoder = model.vision_model

    # Create frozen copy for regularization before moving to device
    frozen_encoder = copy.deepcopy(vision_encoder)
    for param in frozen_encoder.parameters():
        param.requires_grad = False
    frozen_encoder.eval()

    vision_encoder.to(device)
    frozen_encoder.to(device)

    return vision_encoder, frozen_encoder


def extract_embeddings(
    vision_encoder: nn.Module, pixel_values: torch.Tensor
) -> torch.Tensor:
    """Extract 768-dimensional L2-normalized embeddings from vision encoder.

    Args:
        vision_encoder: SigLIP2 vision encoder module.
        pixel_values: Batch of images [B, 3, 224, 224].

    Returns:
        L2-normalized embeddings of shape [B, 768].
    """
    outputs = vision_encoder(pixel_values=pixel_values)
    embeddings = outputs.pooler_output  # [B, 768]
    embeddings = F.normalize(embeddings, p=2, dim=-1)
    return embeddings

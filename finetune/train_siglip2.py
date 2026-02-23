import copy
import math
import os
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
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


# ====================================================
# 6. Loss Functions
# ====================================================

class SupConLoss(nn.Module):
    """Supervised Contrastive Loss.

    For each anchor, positives are other samples in the batch with the same label.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute supervised contrastive loss.

        Args:
            embeddings: L2-normalized embeddings [B, D].
            labels: Class labels [B].

        Returns:
            Scalar loss.
        """
        device = embeddings.device
        batch_size = embeddings.shape[0]

        # Similarity matrix [B, B]
        sim_matrix = torch.matmul(embeddings, embeddings.T) / self.temperature

        # Mask of positive pairs (same label, excluding self)
        labels = labels.view(-1, 1)
        mask_pos = torch.eq(labels, labels.T).float().to(device)
        mask_self = torch.eye(batch_size, device=device)
        mask_pos = mask_pos - mask_self  # exclude self-comparisons

        # Number of positives per anchor
        num_positives = mask_pos.sum(dim=1)

        # For numerical stability, subtract max from logits
        logits_max = sim_matrix.max(dim=1, keepdim=True).values.detach()
        logits = sim_matrix - logits_max

        # Mask out self-similarity from denominator
        exp_logits = torch.exp(logits) * (1 - mask_self)
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)

        # Mean log-likelihood over positives
        mean_log_prob = (mask_pos * log_prob).sum(dim=1) / (num_positives + 1e-8)

        # Only include anchors that have at least one positive
        valid = (num_positives > 0).float()
        loss = -(valid * mean_log_prob).sum() / (valid.sum() + 1e-8)

        return loss


class ClassificationHead(nn.Module):
    """Linear classification head mapping embeddings to class logits."""

    def __init__(self, embed_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.fc(embeddings)


def compute_regularization_loss(
    finetuned_embeds: torch.Tensor, frozen_embeds: torch.Tensor
) -> torch.Tensor:
    """MSE between fine-tuned and frozen original embeddings."""
    return F.mse_loss(finetuned_embeds, frozen_embeds)


def compute_total_loss(
    embeddings: torch.Tensor,
    frozen_embeddings: torch.Tensor,
    labels: torch.Tensor,
    classification_head: ClassificationHead,
    supcon_loss_fn: SupConLoss,
    ce_weight: float = 0.5,
    reg_lambda: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute combined loss: SupCon + CE + regularization.

    Args:
        embeddings: L2-normalized embeddings from fine-tuned encoder [B, 768].
        frozen_embeddings: L2-normalized embeddings from frozen encoder [B, 768].
        labels: Class labels [B].
        classification_head: Linear head for cross-entropy loss.
        supcon_loss_fn: Supervised contrastive loss module.
        ce_weight: Weight for cross-entropy loss.
        reg_lambda: Weight for regularization loss.

    Returns:
        Tuple of (total_loss, supcon_loss, ce_loss, reg_loss).
    """
    supcon_loss = supcon_loss_fn(embeddings, labels)
    ce_loss = F.cross_entropy(classification_head(embeddings), labels)
    reg_loss = compute_regularization_loss(embeddings, frozen_embeddings)

    total_loss = supcon_loss + ce_weight * ce_loss + reg_lambda * reg_loss

    return total_loss, supcon_loss, ce_loss, reg_loss


# ====================================================
# 7. Layer-wise Learning Rates and Optimizer
# ====================================================

def create_layerwise_param_groups(
    vision_encoder: nn.Module,
    classification_head: ClassificationHead,
    base_lr: float = 5e-5,
    lr_decay_factor: float = 0.8,
    weight_decay: float = 1e-4,
) -> List[Dict]:
    """Create parameter groups with layer-wise learning rate decay.

    SigLIP2's vision encoder has 12 transformer layers. Earlier layers get
    lower learning rates: layer i gets lr * (decay_factor ^ (num_layers - 1 - i)).
    The final layer norm and classification head get the base learning rate.

    Args:
        vision_encoder: SigLIP2 vision encoder module.
        classification_head: Linear classification head.
        base_lr: Base learning rate for the top layers.
        lr_decay_factor: Multiplicative decay per layer (applied from top to bottom).
        weight_decay: Weight decay for AdamW.

    Returns:
        List of parameter group dicts for the optimizer.
    """
    num_layers = 12
    param_groups: List[Dict] = []
    assigned_params: set = set()

    # Encoder layers with decayed LR (layer 0 = earliest, layer 11 = latest)
    for layer_idx in range(num_layers):
        layer_lr = base_lr * (lr_decay_factor ** (num_layers - 1 - layer_idx))
        layer_module = vision_encoder.encoder.layers[layer_idx]
        layer_params = [p for p in layer_module.parameters() if p.requires_grad]
        if layer_params:
            param_groups.append({
                "params": layer_params,
                "lr": layer_lr,
                "weight_decay": weight_decay,
            })
            for p in layer_params:
                assigned_params.add(id(p))

    # Remaining vision encoder params (embeddings, final layer norm, etc.) get base LR
    remaining_params = [
        p for p in vision_encoder.parameters()
        if p.requires_grad and id(p) not in assigned_params
    ]
    if remaining_params:
        param_groups.append({
            "params": remaining_params,
            "lr": base_lr,
            "weight_decay": weight_decay,
        })

    # Classification head gets base LR
    head_params = [p for p in classification_head.parameters() if p.requires_grad]
    if head_params:
        param_groups.append({
            "params": head_params,
            "lr": base_lr,
            "weight_decay": weight_decay,
        })

    return param_groups


def create_optimizer_and_scheduler(
    param_groups: List[Dict],
    num_training_steps: int,
    warmup_steps: int = 100,
) -> Tuple[AdamW, LambdaLR]:
    """Create AdamW optimizer with cosine annealing and linear warmup.

    Args:
        param_groups: Parameter groups with per-group learning rates.
        num_training_steps: Total number of optimizer steps (after grad accumulation).
        warmup_steps: Number of linear warmup steps.

    Returns:
        Tuple of (optimizer, scheduler).
    """
    optimizer = AdamW(param_groups)

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, warmup_steps))
        # Cosine annealing after warmup
        progress = float(current_step - warmup_steps) / float(
            max(1, num_training_steps - warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = LambdaLR(optimizer, lr_lambda)

    return optimizer, scheduler

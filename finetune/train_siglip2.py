import argparse
import copy
import math
import os
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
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


# ====================================================
# 8. Checkpointing
# ====================================================

def save_checkpoint(
    path: str,
    epoch: int,
    vision_encoder: nn.Module,
    optimizer: AdamW,
    scheduler: LambdaLR,
    train_loss: float,
    val_loss: float,
    config: Dict,
) -> None:
    """Save a training checkpoint.

    Args:
        path: File path to save the checkpoint.
        epoch: Current epoch number.
        vision_encoder: Vision encoder to save state_dict from.
        optimizer: Optimizer to save state from.
        scheduler: Scheduler to save state from.
        train_loss: Training loss at this checkpoint.
        val_loss: Validation loss at this checkpoint.
        config: Full training configuration dict.
    """
    checkpoint = {
        "epoch": epoch,
        "vision_encoder_state_dict": vision_encoder.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "config": config,
    }
    torch.save(checkpoint, path)


# ====================================================
# 9. Training and Validation Loops
# ====================================================

def train_one_epoch(
    vision_encoder: nn.Module,
    frozen_encoder: nn.Module,
    classification_head: ClassificationHead,
    supcon_loss_fn: SupConLoss,
    optimizer: AdamW,
    scheduler: LambdaLR,
    train_loader: DataLoader,
    device: torch.device,
    grad_accum_steps: int = 8,
    ce_weight: float = 0.5,
    reg_lambda: float = 0.1,
) -> float:
    """Run one training epoch with gradient accumulation and optional mixed precision.

    Args:
        vision_encoder: Trainable SigLIP2 vision encoder.
        frozen_encoder: Frozen copy for regularization loss.
        classification_head: Linear head for cross-entropy loss.
        supcon_loss_fn: Supervised contrastive loss module.
        optimizer: AdamW optimizer with layer-wise LR.
        scheduler: LR scheduler (warmup + cosine).
        train_loader: Training data loader.
        device: Target device.
        grad_accum_steps: Number of gradient accumulation steps.
        ce_weight: Weight for cross-entropy loss.
        reg_lambda: Weight for regularization loss.

    Returns:
        Average training loss for the epoch.
    """
    vision_encoder.train()
    classification_head.train()

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    total_loss = 0.0
    num_batches = 0
    optimizer.zero_grad()

    pbar = tqdm(train_loader, desc="Training", leave=False)
    for batch_idx, (pixel_values, labels) in enumerate(pbar):
        pixel_values = pixel_values.to(device)
        labels = labels.to(device)

        with torch.amp.autocast("cuda", enabled=use_amp):
            embeddings = extract_embeddings(vision_encoder, pixel_values)
            with torch.no_grad():
                frozen_embeds = extract_embeddings(frozen_encoder, pixel_values)

            loss, _, _, _ = compute_total_loss(
                embeddings,
                frozen_embeds,
                labels,
                classification_head,
                supcon_loss_fn,
                ce_weight=ce_weight,
                reg_lambda=reg_lambda,
            )
            loss = loss / grad_accum_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == len(train_loader):
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps
        num_batches += 1
        pbar.set_postfix(loss=f"{loss.item() * grad_accum_steps:.4f}")

    return total_loss / max(num_batches, 1)


def validate(
    vision_encoder: nn.Module,
    frozen_encoder: nn.Module,
    classification_head: ClassificationHead,
    supcon_loss_fn: SupConLoss,
    val_loader: DataLoader,
    device: torch.device,
    ce_weight: float = 0.5,
    reg_lambda: float = 0.1,
) -> float:
    """Run validation loop.

    Args:
        vision_encoder: SigLIP2 vision encoder.
        frozen_encoder: Frozen copy for regularization loss.
        classification_head: Linear classification head.
        supcon_loss_fn: Supervised contrastive loss module.
        val_loader: Validation data loader.
        device: Target device.
        ce_weight: Weight for cross-entropy loss.
        reg_lambda: Weight for regularization loss.

    Returns:
        Average validation loss.
    """
    vision_encoder.eval()
    classification_head.eval()

    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(val_loader, desc="Validation", leave=False)
    with torch.no_grad():
        for pixel_values, labels in pbar:
            pixel_values = pixel_values.to(device)
            labels = labels.to(device)

            embeddings = extract_embeddings(vision_encoder, pixel_values)
            frozen_embeds = extract_embeddings(frozen_encoder, pixel_values)

            loss, _, _, _ = compute_total_loss(
                embeddings,
                frozen_embeds,
                labels,
                classification_head,
                supcon_loss_fn,
                ce_weight=ce_weight,
                reg_lambda=reg_lambda,
            )

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(num_batches, 1)


def train(
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 5e-5,
    data_dir: str = "kaggle-data",
    output_dir: str = "checkpoints",
    grad_accum_steps: int = 8,
    temperature: float = 0.07,
    reg_lambda: float = 0.1,
    ce_weight: float = 0.5,
    lr_decay_factor: float = 0.8,
    warmup_steps: int = 100,
    num_workers: int = 4,
) -> None:
    """Full training pipeline.

    Args:
        epochs: Number of training epochs.
        batch_size: Batch size per step.
        lr: Base learning rate.
        data_dir: Root data directory containing train/ and valid/ subdirs.
        output_dir: Directory for saving checkpoints.
        grad_accum_steps: Gradient accumulation steps.
        temperature: SupCon loss temperature.
        reg_lambda: Regularization loss weight.
        ce_weight: Cross-entropy loss weight.
        lr_decay_factor: Layer-wise LR decay factor.
        warmup_steps: Number of LR warmup steps.
        num_workers: DataLoader workers (auto-set to 0 for MPS).
    """
    device = get_device()
    print(f"Using device: {device}")

    # Create output directory for checkpoints
    os.makedirs(output_dir, exist_ok=True)

    # Build config dict for checkpoint metadata
    config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "data_dir": data_dir,
        "output_dir": output_dir,
        "grad_accum_steps": grad_accum_steps,
        "temperature": temperature,
        "reg_lambda": reg_lambda,
        "ce_weight": ce_weight,
        "lr_decay_factor": lr_decay_factor,
        "warmup_steps": warmup_steps,
        "num_workers": num_workers,
    }

    # Print full configuration
    print("\n=== Training Configuration ===")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()

    # Auto-set num_workers to 0 for MPS (multiprocessing not well supported)
    if device.type == "mps":
        num_workers = 0
        config["num_workers"] = 0
        print("MPS detected: setting num_workers=0")

    # Load normalization stats and create datasets
    print("Loading SigLIP2 normalization stats...")
    mean, std = get_siglip2_normalization()

    train_transform = get_train_transform(mean, std)
    val_transform = get_val_transform(mean, std)

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "valid")

    print(f"Loading training data from {train_dir}...")
    train_dataset = PlantDiseaseDataset(train_dir, train_transform)
    print(f"Loading validation data from {val_dir}...")
    val_dataset = PlantDiseaseDataset(val_dir, val_transform)

    num_classes = len(train_dataset.classes)
    print(f"Found {len(train_dataset)} train / {len(val_dataset)} val samples across {num_classes} classes")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Load model
    print("Loading SigLIP2 vision encoder...")
    vision_encoder, frozen_encoder = load_siglip2_vision_encoder(device)

    # Create loss and classification head
    supcon_loss_fn = SupConLoss(temperature=temperature).to(device)
    classification_head = ClassificationHead(768, num_classes).to(device)

    # Create optimizer and scheduler
    param_groups = create_layerwise_param_groups(
        vision_encoder, classification_head,
        base_lr=lr, lr_decay_factor=lr_decay_factor,
    )
    num_training_steps = (len(train_loader) // grad_accum_steps) * epochs
    optimizer, scheduler = create_optimizer_and_scheduler(
        param_groups, num_training_steps, warmup_steps=warmup_steps,
    )

    print(f"\nStarting training for {epochs} epochs...")
    print(f"  Batches per epoch: {len(train_loader)}")
    print(f"  Optimizer steps per epoch: {len(train_loader) // grad_accum_steps}")
    print(f"  Total optimizer steps: {num_training_steps}")
    print()

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        train_loss = train_one_epoch(
            vision_encoder, frozen_encoder, classification_head,
            supcon_loss_fn, optimizer, scheduler, train_loader, device,
            grad_accum_steps=grad_accum_steps,
            ce_weight=ce_weight, reg_lambda=reg_lambda,
        )

        val_loss = validate(
            vision_encoder, frozen_encoder, classification_head,
            supcon_loss_fn, val_loader, device,
            ce_weight=ce_weight, reg_lambda=reg_lambda,
        )

        epoch_time = time.time() - epoch_start
        current_lr = scheduler.get_last_lr()[-1]

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_path = os.path.join(output_dir, "siglip2_plant_best.pt")
            save_checkpoint(
                best_path, epoch, vision_encoder, optimizer, scheduler,
                train_loss, val_loss, config,
            )
            print(f"  Best model saved to {best_path}")

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss: {train_loss:.4f} | "
            f"val_loss: {val_loss:.4f}{' *' if improved else ''} | "
            f"lr: {current_lr:.2e} | "
            f"time: {epoch_time:.1f}s"
        )

    # Save final model after all epochs
    final_path = os.path.join(output_dir, "siglip2_plant_final.pt")
    save_checkpoint(
        final_path, epochs, vision_encoder, optimizer, scheduler,
        train_loss, val_loss, config,
    )
    print(f"\nFinal model saved to {final_path}")
    print(f"Best validation loss: {best_val_loss:.4f}")


# ====================================================
# 10. CLI Arguments
# ====================================================

def main() -> None:
    """Parse CLI arguments and launch training."""
    parser = argparse.ArgumentParser(
        description="Fine-tune SigLIP2 vision encoder on plant disease dataset"
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs (default: 10)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size per step (default: 32)")
    parser.add_argument("--lr", type=float, default=5e-5, help="Base learning rate (default: 5e-5)")
    parser.add_argument("--data-dir", type=str, default="kaggle-data", help="Root data directory (default: kaggle-data)")
    parser.add_argument("--output-dir", type=str, default="checkpoints", help="Checkpoint output directory (default: checkpoints)")
    parser.add_argument("--grad-accum-steps", type=int, default=8, help="Gradient accumulation steps (default: 8)")
    parser.add_argument("--temperature", type=float, default=0.07, help="SupCon loss temperature (default: 0.07)")
    parser.add_argument("--reg-lambda", type=float, default=0.1, help="Regularization loss weight (default: 0.1)")
    parser.add_argument("--ce-weight", type=float, default=0.5, help="Cross-entropy loss weight (default: 0.5)")
    parser.add_argument("--lr-decay-factor", type=float, default=0.8, help="Layer-wise LR decay factor (default: 0.8)")
    parser.add_argument("--warmup-steps", type=int, default=100, help="LR warmup steps (default: 100)")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers (default: 4)")

    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        grad_accum_steps=args.grad_accum_steps,
        temperature=args.temperature,
        reg_lambda=args.reg_lambda,
        ce_weight=args.ce_weight,
        lr_decay_factor=args.lr_decay_factor,
        warmup_steps=args.warmup_steps,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()

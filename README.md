# Plant Disease SigLIP2 Fine-tuning

A fine-tuning implementation using Google's SigLIP2 vision encoder for plant disease classification. This project uses supervised contrastive learning combined with cross-entropy and regularization losses to adapt SigLIP2 for accurate plant disease identification while maintaining generalization capabilities.

## Overview

This project fine-tunes SigLIP2 (`google/siglip2-base-patch16-224`) to classify plant diseases from images. The training pipeline uses a combined loss function:
- **Supervised Contrastive Loss (SupCon)**: Learns discriminative embeddings by pulling same-class samples together
- **Cross-Entropy Loss**: Auxiliary classification head for class boundary learning
- **Regularization Loss**: MSE between fine-tuned and frozen embeddings to preserve pretrained representations

**Pre-trained Model Available**: A fine-tuned SigLIP2 model (768-dimensional embeddings) is available on HuggingFace: [hiimivantang/plant-disease-clip-768dim](https://huggingface.co/hiimivantang/plant-disease-clip-768dim) (SigLIP2 base)

## Architecture

| Property | Value |
|---|---|
| Base model | `google/siglip2-base-patch16-224` |
| Architecture | Vision Transformer (ViT) |
| Layers | 12 transformer encoder layers |
| Parameters | ~86M |
| Patch size | 16x16 |
| Input resolution | 224x224 |
| Embedding dimension | 768 |
| Pretraining loss | Sigmoid loss (SigLIP) |

## Features

- Supervised contrastive learning with SigLIP2 vision encoder
- Combined SupCon + cross-entropy + regularization loss
- Layer-wise learning rate decay across 12 transformer layers
- Mixed precision training (CUDA) with gradient accumulation
- Support for multiple plant species and disease types
- Easy dataset expansion with new plant-disease pairs
- Checkpoint saving and best model tracking
- Full CLI argument support for all hyperparameters
- Integration-ready for vector database applications

## Installation

### Prerequisites

- Python 3.11+
- CUDA-compatible GPU (recommended), Apple Silicon MPS, or CPU
- Conda

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd plant-disease-clip
```

2. Create and activate a conda environment:
```bash
conda create -n siglip2 python=3.11 -y
conda activate siglip2
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Verify the installation:
```bash
# Verify SigLIP2 model loads
python -c "from transformers import AutoModel, AutoProcessor; print(AutoModel.from_pretrained('google/siglip2-base-patch16-224'))"

# Verify torch and device availability
python -c "import torch; print(f'torch {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'MPS: {torch.backends.mps.is_available() if hasattr(torch.backends, \"mps\") else False}')"
```

## Using Pre-trained Model

A fine-tuned SigLIP2 model is available on HuggingFace and ready to use without training:

**Model**: [hiimivantang/plant-disease-clip-768dim](https://huggingface.co/hiimivantang/plant-disease-clip-768dim) (SigLIP2 base)

### Quick Start with Pre-trained Model

```python
import torch
from transformers import AutoModel, AutoImageProcessor
from PIL import Image

# Load SigLIP2 model and processor
model = AutoModel.from_pretrained("google/siglip2-base-patch16-224")
processor = AutoImageProcessor.from_pretrained("google/siglip2-base-patch16-224")

# Load and process an image
image = Image.open("path/to/plant_image.jpg")
inputs = processor(images=image, return_tensors="pt")

# Generate embeddings
with torch.no_grad():
    outputs = model.vision_model(pixel_values=inputs["pixel_values"])
    image_features = outputs.pooler_output  # 768-dimensional embedding

# image_features is a 768-dimensional embedding ready for similarity search
```

**Model Details:**
- Architecture: SigLIP2 ViT base patch16 (12 layers, ~86M params)
- Embedding dimension: 768
- Fine-tuned on plant disease dataset
- Ready for inference and vector database integration

If you want to fine-tune your own model or modify the training process, continue with the sections below.

## Dataset Structure

The dataset follows a structured format in the `kaggle-data/` directory:

```
kaggle-data/
├── train/
│   ├── PlantName___DiseaseName/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── PlantName___healthy/
│   │   └── ...
│   └── ...
├── valid/
│   └── (same structure as train/)
└── test/
    └── (same structure as train/)
```

### Naming Convention

Each subdirectory must follow this exact pattern:
- Format: `PlantName___DiseaseName`
- Use **three underscores** (`___`) as separator
- For healthy plants: `PlantName___healthy`
- Examples:
  - `Apple___Apple_scab`
  - `Tomato___Early_blight`
  - `Corn_(maize)___Common_rust_`
  - `Grape___healthy`

## Adding New Plant-Disease Pairs

To expand the dataset with new plant-disease combinations:

### Step 1: Prepare Your Images

Collect images for the new plant-disease pair. Recommended:
- Minimum 50-100 images per class for training
- 10-20 images for validation
- 10-20 images for testing
- Images should be clear and focused on disease symptoms
- Supported formats: JPG, JPEG, PNG

### Step 2: Create Directory Structure

1. Navigate to the appropriate directory:
```bash
cd kaggle-data/train
```

2. Create a new directory following the naming convention:
```bash
mkdir "PlantName___DiseaseName"
# Example:
mkdir "Tomato___Late_blight"
```

3. Repeat for validation and test sets:
```bash
cd ../valid
mkdir "Tomato___Late_blight"

cd ../test
mkdir "Tomato___Late_blight"
```

### Step 3: Add Images

Copy your images into the newly created directories:
```bash
# Copy training images
cp /path/to/your/images/*.jpg kaggle-data/train/Tomato___Late_blight/

# Copy validation images
cp /path/to/your/validation/images/*.jpg kaggle-data/valid/Tomato___Late_blight/

# Copy test images
cp /path/to/your/test/images/*.jpg kaggle-data/test/Tomato___Late_blight/
```

### Step 4: Verify Structure

Check that your directory structure is correct:
```bash
# Should list your new directory
ls kaggle-data/train/ | grep "Tomato___Late_blight"

# Verify images are present
ls kaggle-data/train/Tomato___Late_blight/ | wc -l
```

### Step 5: Update and Train

The training script automatically detects all subdirectories, so no code changes are needed. Simply run the training process (see below).

### Important Notes

- **Directory naming**: The three underscores (`___`) separator is critical
- **Image quality**: Higher quality images lead to better model performance
- **Class balance**: Try to maintain similar numbers of images across classes
- **Data splits**: Maintain roughly 70-20-10 split (train-valid-test)

## Starting Fine-tuning

### Quick Start

Run training with default settings:
```bash
bash run_training.sh
```

### CLI Arguments

All hyperparameters are configurable via command-line arguments:

```bash
python finetune/train_siglip2.py \
  --epochs 10 \
  --batch-size 32 \
  --lr 5e-5 \
  --data-dir kaggle-data \
  --output-dir checkpoints \
  --grad-accum-steps 8 \
  --temperature 0.07 \
  --reg-lambda 0.1 \
  --ce-weight 0.5 \
  --lr-decay-factor 0.8 \
  --warmup-steps 100 \
  --num-workers 4
```

| Argument | Default | Description |
|---|---|---|
| `--epochs` | 10 | Number of training epochs |
| `--batch-size` | 32 | Batch size per step |
| `--lr` | 5e-5 | Base learning rate |
| `--data-dir` | kaggle-data | Root data directory |
| `--output-dir` | checkpoints | Checkpoint output directory |
| `--grad-accum-steps` | 8 | Gradient accumulation steps |
| `--temperature` | 0.07 | SupCon loss temperature |
| `--reg-lambda` | 0.1 | Regularization loss weight |
| `--ce-weight` | 0.5 | Cross-entropy loss weight |
| `--lr-decay-factor` | 0.8 | Layer-wise LR decay factor |
| `--warmup-steps` | 100 | LR warmup steps |
| `--num-workers` | 4 | DataLoader workers (auto-set to 0 for MPS) |

You can also pass arguments through `run_training.sh`:
```bash
bash run_training.sh --epochs 5 --batch-size 16
```

### Training Output

During training, you'll see:
- Full configuration printed at startup
- Loss metrics per epoch (train_loss, val_loss, learning_rate, epoch_time)
- Progress bars for training and validation
- Checkpoint saving notifications

Checkpoints are saved to `checkpoints/`:
- `siglip2_plant_best.pt` - Best model based on validation loss
- `siglip2_plant_final.pt` - Final model after all epochs

## Project Structure

```
plant-disease-clip/
├── kaggle-data/           # Training dataset
│   ├── train/            # Training images
│   ├── valid/            # Validation images
│   └── test/             # Test images
├── finetune/             # Training scripts
│   └── train_siglip2.py  # SigLIP2 fine-tuning script
├── checkpoints/          # Saved model checkpoints (created during training)
├── run_training.sh       # Main training launcher script
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Using the Trained Model

After training, you can use the model for:

1. **Inference**: Load the checkpoint and classify new plant images
2. **Embedding extraction**: Generate embeddings for vector database applications
3. **Transfer learning**: Use as a base model for related tasks

Example loading a checkpoint:
```python
import torch
from transformers import AutoModel

# Load SigLIP2 vision encoder
model = AutoModel.from_pretrained("google/siglip2-base-patch16-224")
vision_encoder = model.vision_model

# Load fine-tuned weights
checkpoint = torch.load("checkpoints/siglip2_plant_best.pt")
vision_encoder.load_state_dict(checkpoint["vision_encoder_state_dict"])
vision_encoder.eval()

# Use for inference or embedding extraction
```

## Troubleshooting

### Data Not Found Error
```
Training data not found at kaggle-data/train
```
**Solution**: Ensure the `kaggle-data/train` and `kaggle-data/valid` directories exist and contain subdirectories with images.

### Out of Memory
**Solution**: Reduce batch size via `--batch-size` or reduce gradient accumulation steps via `--grad-accum-steps`.

### MPS Device Issues
**Solution**: The training script auto-sets `num_workers=0` and disables mixed precision on MPS. If you still have issues, try running on CPU with `PYTORCH_ENABLE_MPS_FALLBACK=1`.

### Conda Environment Issues
**Solution**: Edit `run_training.sh` to match your conda installation path and environment name.

## Contributing

To contribute:
1. Fork the repository
2. Create a feature branch
3. Add your plant-disease pairs or improvements
4. Submit a pull request

## License

[Add your license information here]

## Acknowledgments

- Google SigLIP2 model
- HuggingFace Transformers library
- Plant disease dataset contributors
- Kaggle plant disease datasets


## References

- [SigLIP2: Multilingual Vision-Language Encoders](https://arxiv.org/abs/2502.14786)
- [SigLIP: Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343)
- [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362)

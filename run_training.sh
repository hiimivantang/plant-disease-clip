#!/bin/bash

# Script to run SigLIP2 fine-tuning for plant disease classification
# Usage: bash run_training.sh [--epochs 10] [--batch-size 32] [--lr 5e-5] [...]

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  SigLIP2 Fine-tuning for Plant Diseases${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Activate conda environment
echo -e "${GREEN}✓${NC} Activating siglip2 environment..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate siglip2

# Check if data exists
if [ ! -d "kaggle-data/train" ]; then
    echo -e "${YELLOW}⚠${NC}  Training data not found at kaggle-data/train"
    exit 1
fi

if [ ! -d "kaggle-data/valid" ]; then
    echo -e "${YELLOW}⚠${NC}  Validation data not found at kaggle-data/valid"
    exit 1
fi

echo -e "${GREEN}✓${NC} Found training data"
echo -e "${GREEN}✓${NC} Found validation data"
echo ""

echo -e "${YELLOW}Starting training in 3 seconds...${NC}"
echo -e "${YELLOW}Press Ctrl+C to cancel${NC}"
sleep 3

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Training Started!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# Run SigLIP2 training, passing through all CLI arguments
python finetune/train_siglip2.py "$@"

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Training Complete!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo -e "${BLUE}Checkpoints saved to:${NC} checkpoints/"
echo -e "${BLUE}Best model:${NC} checkpoints/siglip2_plant_best.pt"
echo ""

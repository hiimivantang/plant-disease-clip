"""Sanity-check that the published HF model actually carries the fine-tuned
vision weights (and is not just stock OpenAI CLIP).

Run this FIRST, before promoting the model. If the fine-tuned model's embeddings
are (near) identical to base CLIP, the open_clip -> HF conversion did not carry
your trained weights over and everything downstream is built on sand.

Usage:
    python deploy/verify_finetuned.py \
        --finetuned hiimivantang/plant-disease-clip-768dim \
        --base openai/clip-vit-large-patch14 \
        --image kaggle-data/test/AppleScab3.JPG
"""

import argparse

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def embed(model_id: str, image: Image.Image) -> torch.Tensor:
    model = CLIPModel.from_pretrained(model_id).eval()
    processor = CLIPProcessor.from_pretrained(model_id)
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        feats = model.get_image_features(**inputs)
    return torch.nn.functional.normalize(feats, p=2, dim=-1).squeeze(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--finetuned", default="hiimivantang/plant-disease-clip-768dim")
    ap.add_argument("--base", default="openai/clip-vit-large-patch14")
    ap.add_argument("--image", default="kaggle-data/test/AppleScab3.JPG")
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    ft = embed(args.finetuned, img)
    base = embed(args.base, img)

    print(f"embedding dim (fine-tuned): {ft.shape[0]}")
    cos = torch.dot(ft, base).item()
    print(f"cosine(fine-tuned, base) for {args.image}: {cos:.4f}")

    if cos > 0.999:
        print("\n[FAIL] Fine-tuned == base. The published weights are NOT fine-tuned.")
        print("       Re-check the open_clip -> HF conversion before releasing.")
    elif cos > 0.95:
        print("\n[WARN] Very high similarity to base — fine-tuning barely moved weights.")
        print("       Confirm this is expected for your 'generalized' (conservative) run.")
    else:
        print("\n[OK] Fine-tuned embeddings differ meaningfully from base CLIP.")


if __name__ == "__main__":
    main()

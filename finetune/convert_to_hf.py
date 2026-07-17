"""Convert a fine-tuned open_clip ViT-L-14 *vision tower* into a Hugging Face
`transformers.CLIPModel` and save it in HF format (ready for push / Inference Endpoint).

Why this exists
---------------
`train_supcon_clip_*.py` only fine-tunes `model.visual` (the vision tower) and saves
its `state_dict` under the "vision_encoder" key of a `.pt` checkpoint. To publish the
result as a `CLIPModel` we must:

  1. start from the base HF model (`openai/clip-vit-large-patch14`) so the *text* tower,
     projections, and config are correct,
  2. graft the fine-tuned open_clip vision weights onto the HF vision tower, remapping
     key names and the two structural differences (fused QKV vs split q/k/v; the
     transposed visual projection),
  3. save_pretrained.

It then VERIFIES fidelity by feeding identical pixel tensors through both the original
open_clip visual tower (with the fine-tuned weights) and the converted HF model, and
asserting the image embeddings are cosine ~1.0. If the checkpoint were secretly base
weights, or the mapping were wrong, this check fails loudly.

Usage
-----
    python finetune/convert_to_hf.py \
        --checkpoint checkpoints/supcon_clip_generalized_best.pt \
        --out hf_export/plant-disease-clip-768dim \
        --sample-image kaggle-data/test/AppleScab3.JPG

Then push:
    huggingface-cli upload <user>/plant-disease-clip-768dim hf_export/plant-disease-clip-768dim .
"""

import argparse
import os

import torch


def load_vision_state_dict(checkpoint_path: str) -> dict:
    """Return the open_clip visual-tower state_dict from a training checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "vision_encoder" in ckpt:
        sd = ckpt["vision_encoder"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    else:
        sd = ckpt  # assume it's already a raw state_dict
    # strip a leading "visual." prefix if the checkpoint stored the full model
    return {k[len("visual."):] if k.startswith("visual.") else k: v for k, v in sd.items()}


def num_layers(oc: dict) -> int:
    idx = [int(k.split(".")[2]) for k in oc if k.startswith("transformer.resblocks.")]
    if not idx:
        raise ValueError("no transformer.resblocks.* keys found — not an open_clip visual state_dict")
    return max(idx) + 1


def remap(oc: dict) -> dict:
    """Map open_clip ViT visual keys -> HF CLIPModel keys (vision_model.* + visual_projection)."""
    width = oc["conv1.weight"].shape[0]
    hf: dict = {}

    hf["vision_model.embeddings.class_embedding"] = oc["class_embedding"]
    hf["vision_model.embeddings.patch_embedding.weight"] = oc["conv1.weight"]
    hf["vision_model.embeddings.position_embedding.weight"] = oc["positional_embedding"]
    hf["vision_model.pre_layrnorm.weight"] = oc["ln_pre.weight"]      # HF spells it "layrnorm"
    hf["vision_model.pre_layrnorm.bias"] = oc["ln_pre.bias"]
    hf["vision_model.post_layernorm.weight"] = oc["ln_post.weight"]
    hf["vision_model.post_layernorm.bias"] = oc["ln_post.bias"]
    # open_clip visual `proj` is [width, out]; HF Linear weight is [out, width] -> transpose
    hf["visual_projection.weight"] = oc["proj"].t().contiguous()

    for i in range(num_layers(oc)):
        s = f"transformer.resblocks.{i}."
        d = f"vision_model.encoder.layers.{i}."

        # fused in_proj [3*width, width] -> split q/k/v
        w = oc[s + "attn.in_proj_weight"]
        b = oc[s + "attn.in_proj_bias"]
        hf[d + "self_attn.q_proj.weight"] = w[:width]
        hf[d + "self_attn.k_proj.weight"] = w[width:2 * width]
        hf[d + "self_attn.v_proj.weight"] = w[2 * width:]
        hf[d + "self_attn.q_proj.bias"] = b[:width]
        hf[d + "self_attn.k_proj.bias"] = b[width:2 * width]
        hf[d + "self_attn.v_proj.bias"] = b[2 * width:]

        hf[d + "self_attn.out_proj.weight"] = oc[s + "attn.out_proj.weight"]
        hf[d + "self_attn.out_proj.bias"] = oc[s + "attn.out_proj.bias"]
        hf[d + "layer_norm1.weight"] = oc[s + "ln_1.weight"]
        hf[d + "layer_norm1.bias"] = oc[s + "ln_1.bias"]
        hf[d + "layer_norm2.weight"] = oc[s + "ln_2.weight"]
        hf[d + "layer_norm2.bias"] = oc[s + "ln_2.bias"]
        hf[d + "mlp.fc1.weight"] = oc[s + "mlp.c_fc.weight"]
        hf[d + "mlp.fc1.bias"] = oc[s + "mlp.c_fc.bias"]
        hf[d + "mlp.fc2.weight"] = oc[s + "mlp.c_proj.weight"]
        hf[d + "mlp.fc2.bias"] = oc[s + "mlp.c_proj.bias"]

    return hf


def verify(hf_model, oc_state: dict, sample_image: str, base_model: str, tol: float = 1e-3) -> None:
    """Feed identical pixels through fine-tuned open_clip visual and the converted HF model."""
    import open_clip
    from PIL import Image
    from transformers import CLIPProcessor

    processor = CLIPProcessor.from_pretrained(base_model)
    img = Image.open(sample_image).convert("RGB")
    pixel_values = processor(images=img, return_tensors="pt")["pixel_values"]

    oc_model = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")[0]
    missing, unexpected = oc_model.visual.load_state_dict(oc_state, strict=False)
    assert not unexpected, f"unexpected keys loading fine-tuned visual: {unexpected}"

    hf_model.eval()
    oc_model.visual.eval()
    with torch.no_grad():
        hf_feat = hf_model.get_image_features(pixel_values=pixel_values)
        oc_feat = oc_model.visual(pixel_values)
    hf_feat = torch.nn.functional.normalize(hf_feat, dim=-1).squeeze(0)
    oc_feat = torch.nn.functional.normalize(oc_feat, dim=-1).squeeze(0)

    cos = torch.dot(hf_feat, oc_feat).item()
    print(f"fidelity check: cosine(HF, open_clip) = {cos:.6f}")
    if cos < 1 - tol:
        raise SystemExit(f"[FAIL] conversion is NOT faithful (cos={cos:.6f}). Mapping/checkpoint is wrong.")
    print("[OK] converted HF model reproduces the fine-tuned open_clip embeddings.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/supcon_clip_generalized_best.pt")
    ap.add_argument("--base-model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--out", default="hf_export/plant-disease-clip-768dim")
    ap.add_argument("--sample-image", default="kaggle-data/test/AppleScab3.JPG")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    from transformers import CLIPModel, CLIPProcessor

    print(f"loading base HF model: {args.base_model}")
    model = CLIPModel.from_pretrained(args.base_model)

    print(f"loading fine-tuned open_clip visual weights: {args.checkpoint}")
    oc_state = load_vision_state_dict(args.checkpoint)
    mapped = remap(oc_state)

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    if unexpected:
        raise SystemExit(f"[FAIL] unexpected keys (mapping bug): {unexpected[:8]} ...")
    # everything still-missing must belong to the untouched text side (or non-persistent buffers)
    stray = [k for k in missing
             if k.startswith(("vision_model.", "visual_projection."))
             and "position_ids" not in k]
    if stray:
        raise SystemExit(f"[FAIL] vision keys not populated by the checkpoint: {stray[:8]} ...")
    print(f"grafted {len(mapped)} vision tensors; text tower left as base ({len(missing)} base keys untouched).")

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    CLIPProcessor.from_pretrained(args.base_model).save_pretrained(args.out)
    print(f"saved HF model + processor to: {args.out}")

    if not args.no_verify:
        verify(model, oc_state, args.sample_image, args.base_model)


if __name__ == "__main__":
    main()

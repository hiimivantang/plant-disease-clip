"""Hugging Face Inference Endpoint handler for plant-disease-clip.

Returns L2-normalized 768-dim image embeddings suitable for cosine-similarity
search (e.g. Milvus / Zilliz with the IP metric). Accepts base64-encoded images.

Deploy: place this file (as `handler.py`) plus `requirements.txt` at the root of
the model repo, then create an Inference Endpoint with "Custom" task on CPU.

Request format (JSON):
    {"inputs": "<base64 image>"}                 # single image
    {"inputs": ["<base64>", "<base64>", ...]}    # batch
    {"inputs": {"image": "<base64>"}}            # also accepted

Response:
    {"embeddings": [[...768 floats...], ...], "dim": 768, "normalized": true}
"""

import base64
import binascii
import io
from typing import Any, Dict, List

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class EndpointHandler:
    def __init__(self, path: str = ""):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(path).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(path)

    @staticmethod
    def _decode(item: Any) -> Image.Image:
        if isinstance(item, Image.Image):
            return item.convert("RGB")
        if isinstance(item, (bytes, bytearray)):
            raw = bytes(item)
        elif isinstance(item, str):
            # tolerate data-URI prefixes: "data:image/jpeg;base64,...."
            if item.startswith("data:") and "," in item:
                item = item.split(",", 1)[1]
            try:
                raw = base64.b64decode(item, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("input string is not valid base64") from exc
        else:
            raise ValueError(f"unsupported image item type: {type(item)}")
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def _extract_images(self, data: Dict[str, Any]) -> List[Any]:
        payload = data.get("inputs", data)
        if isinstance(payload, dict):
            payload = payload.get("image", payload.get("images"))
        if payload is None:
            raise ValueError("no image found under 'inputs'")
        return payload if isinstance(payload, list) else [payload]

    @torch.no_grad()
    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        images = [self._decode(x) for x in self._extract_images(data)]
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        feats = self.model.get_image_features(**inputs)
        feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
        vectors = feats.cpu().tolist()
        return {"embeddings": vectors, "dim": len(vectors[0]), "normalized": True}

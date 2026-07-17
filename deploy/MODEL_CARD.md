---
license: mit
library_name: transformers
pipeline_tag: feature-extraction
tags:
  - clip
  - vision
  - image-embeddings
  - plant-disease
  - agriculture
base_model: openai/clip-vit-large-patch14
---

# plant-disease-clip-768dim

A CLIP `ViT-L-14` vision encoder fine-tuned with supervised contrastive learning
for **plant-disease image embeddings**. Produces **768-dimensional** vectors intended
for similarity search and retrieval (e.g. Milvus / Zilliz Cloud).

- **Base model:** `openai/clip-vit-large-patch14`
- **Fine-tuned:** vision tower only (text tower is stock OpenAI CLIP)
- **Embedding dim:** 768
- **Recommended metric:** cosine / inner product on **L2-normalized** vectors
- **Training data:** 38-class PlantVillage-style plant-disease dataset

## Usage (transformers)

```python
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("hiimivantang/plant-disease-clip-768dim").eval()
processor = CLIPProcessor.from_pretrained("hiimivantang/plant-disease-clip-768dim")

image = Image.open("leaf.jpg").convert("RGB")
inputs = processor(images=image, return_tensors="pt")
with torch.no_grad():
    emb = model.get_image_features(**inputs)
emb = torch.nn.functional.normalize(emb, p=2, dim=-1)  # 768-d, unit length
```

## Inference Endpoint

This repo ships a custom `handler.py` that accepts base64 images and returns
L2-normalized embeddings. Deploy as a **Custom** task on CPU. Request:

```json
{"inputs": "<base64-encoded-image>"}
```

Response:

```json
{"embeddings": [[...768 floats...]], "dim": 768, "normalized": true}
```

## Limitations

- Fine-tuned on 38 crop/disease classes; the "generalized" checkpoint trades
  in-distribution accuracy for better behavior on unseen species, but coverage
  outside common crops is not guaranteed.
- Embeddings are for retrieval/similarity, not calibrated classification scores.

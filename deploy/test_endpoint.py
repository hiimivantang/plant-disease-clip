"""Call a deployed Inference Endpoint (or test handler.py locally) with an image.

Remote:
    python deploy/test_endpoint.py \
        --url https://<your-endpoint>.endpoints.huggingface.cloud \
        --token hf_xxx \
        --image kaggle-data/test/AppleScab3.JPG

Local (imports handler.py directly, no server needed — needs the model files locally):
    python deploy/test_endpoint.py --local --model-path hiimivantang/plant-disease-clip-768dim \
        --image kaggle-data/test/AppleScab3.JPG
"""

import argparse
import base64


def encode(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="kaggle-data/test/AppleScab3.JPG")
    ap.add_argument("--url")
    ap.add_argument("--token")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--model-path", default="hiimivantang/plant-disease-clip-768dim")
    args = ap.parse_args()

    b64 = encode(args.image)

    if args.local:
        from handler import EndpointHandler  # noqa: run from deploy/ dir

        handler = EndpointHandler(args.model_path)
        out = handler({"inputs": b64})
    else:
        import requests

        assert args.url and args.token, "--url and --token required for remote calls"
        resp = requests.post(
            args.url,
            headers={"Authorization": f"Bearer {args.token}", "Content-Type": "application/json"},
            json={"inputs": b64},
            timeout=60,
        )
        resp.raise_for_status()
        out = resp.json()

    dim = out.get("dim") or len(out["embeddings"][0])
    print(f"returned {len(out['embeddings'])} embedding(s), dim={dim}, "
          f"normalized={out.get('normalized')}")
    print("first 8 values:", out["embeddings"][0][:8])


if __name__ == "__main__":
    main()

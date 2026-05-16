"""
Generate the end-to-end parity fixture for the Swift port.

Runs the official BiRefNet PyTorch pipeline on a fixed image and packs the
preprocessed input tensor + final outputs into one `.safetensors` file. The
Swift `ParityFixtureTests` reads this fixture, runs the Swift pipeline on
the same input, and compares element-wise.

Usage (from a venv with torch / transformers / safetensors / pillow):

    python Scripts/generate_parity_fixture.py \
        --image weights/test.jpg \
        --out Tests/Fixtures

Outputs:
    Tests/Fixtures/birefnet_infer.safetensors  (input + outputs)
    Tests/Fixtures/birefnet_infer.json         (metadata)
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation
from safetensors.torch import save_file


def replace_infinities(t: torch.Tensor) -> torch.Tensor:
    """safetensors round-trips NaN cleanly but not ±inf — substitute NaN."""
    return torch.where(torch.isfinite(t), t, torch.full_like(t, float("nan")))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, help="Path to input image (any size).")
    p.add_argument("--out", required=True, help="Output directory.")
    p.add_argument("--model-id", default="ZhengPeng7/BiRefNet")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--dtype", default="float32",
                   help="Torch model dtype (float16/float32). The Swift port "
                        "runs fp16 by default, but we record an fp32 reference "
                        "so the test can assert against the model's own "
                        "numerical noise floor, not fp16 noise.")
    args = p.parse_args()

    torch_dtype = {"float16": torch.float16, "float32": torch.float32}[args.dtype]

    print(f"loading {args.model_id} (dtype={args.dtype}) …")
    model = AutoModelForImageSegmentation.from_pretrained(
        args.model_id, trust_remote_code=True
    ).to(torch_dtype).eval()

    pil = Image.open(args.image).convert("RGB")
    source_w, source_h = pil.size
    print(f"source image: {source_w}x{source_h}")

    tfm = transforms.Compose([
        transforms.Resize((args.size, args.size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    x = tfm(pil).unsqueeze(0).to(torch_dtype)  # (1, 3, H, W) NCHW
    print(f"input tensor: tuple{tuple(x.shape)} dtype={x.dtype}")

    with torch.no_grad():
        out = model(x)
        logits = out[-1] if isinstance(out, (list, tuple)) else out
        mask = torch.sigmoid(logits).float()  # (1, 1, H, W)

    print(f"mask (model res): {tuple(mask.shape)}  "
          f"min={mask.min().item():.4f} max={mask.max().item():.4f} mean={mask.mean().item():.4f}")

    # Resize to source resolution (mirrors what the Swift pipeline does).
    mask_source = torch.nn.functional.interpolate(
        mask, size=(source_h, source_w), mode="bilinear", align_corners=True
    )
    print(f"mask (source res): {tuple(mask_source.shape)}")

    # Convert to NHWC float32 for storage (matches Swift layout).
    def to_nhwc(t: torch.Tensor) -> torch.Tensor:
        # (N, C, H, W) -> (N, H, W, C)
        return t.permute(0, 2, 3, 1).contiguous().float()

    input_nhwc = to_nhwc(x)         # (1, H, W, 3) — the *normalised* tensor
    mask_nhwc = to_nhwc(mask)       # (1, H, W, 1)
    mask_source_nhwc = to_nhwc(mask_source)  # (1, sH, sW, 1)

    fixture = {
        "input": replace_infinities(input_nhwc),
        "output.mask": replace_infinities(mask_nhwc),
        "output.mask_source": replace_infinities(mask_source_nhwc),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / "birefnet_infer.safetensors"
    save_file(fixture, st_path)
    print(f"wrote {st_path}")

    meta = {
        "model_id": args.model_id,
        "image_path": os.fspath(Path(args.image).resolve()),
        "source_height": source_h,
        "source_width": source_w,
        "model_size": args.size,
        "torch_dtype": args.dtype,
        "norm_mean": [0.485, 0.456, 0.406],
        "norm_std": [0.229, 0.224, 0.225],
        "input_layout": "NHWC, float32, ImageNet-normalised",
        "output_keys": ["output.mask", "output.mask_source"],
    }
    json_path = out_dir / "birefnet_infer.json"
    json_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()

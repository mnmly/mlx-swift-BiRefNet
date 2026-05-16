"""Benchmark official PyTorch BiRefNet inference for comparison against the
mlx-swift port. Mirrors `Tools/birefnet-bench/BiRefNetBench.swift`:

- same model resolution (1024 by default)
- same ImageNet normalisation
- same matched-dtype reporting (`--dtype float16` is the default; pass
  `--dtype float32` to match the Swift bench's `--dtype float32`)
- reports `inference-only` (preloaded tensor) or `--include-load`
  (load image + preprocess + upload on every iteration).
"""
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation


def synchronize(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def make_transform(size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def load_image_tensor(path: str, tfm, device: str, dtype) -> torch.Tensor:
    pil = Image.open(path).convert("RGB")
    return tfm(pil).unsqueeze(0).to(device=device, dtype=dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Torch BiRefNet inference.")
    parser.add_argument("--model", default="ZhengPeng7/BiRefNet")
    parser.add_argument("--input", required=True)
    parser.add_argument("--device", default="mps", choices=["mps", "cuda", "cpu"])
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--include-load", action="store_true",
                        help="Include image load + preprocess + upload in measured time.")
    args = parser.parse_args()

    image_path = str(Path(args.input).expanduser())
    torch_dtype = {"float16": torch.float16, "float32": torch.float32}[args.dtype]

    load_start = time.perf_counter()
    model = AutoModelForImageSegmentation.from_pretrained(
        args.model, trust_remote_code=True
    ).to(device=args.device, dtype=torch_dtype).eval()
    load_s = time.perf_counter() - load_start

    tfm = make_transform(args.size)
    preloaded = load_image_tensor(image_path, tfm, args.device, torch_dtype)

    @torch.inference_mode()
    def run_once_infer_only() -> None:
        out = model(preloaded)
        logits = out[-1] if isinstance(out, (list, tuple)) else out
        mask = torch.sigmoid(logits)
        _ = mask.shape  # touch
        synchronize(args.device)

    @torch.inference_mode()
    def run_once_with_load() -> None:
        x = load_image_tensor(image_path, tfm, args.device, torch_dtype)
        out = model(x)
        logits = out[-1] if isinstance(out, (list, tuple)) else out
        mask = torch.sigmoid(logits)
        _ = mask.shape
        synchronize(args.device)

    run_once = run_once_with_load if args.include_load else run_once_infer_only

    for _ in range(max(0, args.warmup)):
        run_once()

    times: list[float] = []
    for _ in range(max(1, args.iterations)):
        synchronize(args.device)
        start = time.perf_counter()
        run_once()
        times.append(time.perf_counter() - start)

    pil = Image.open(image_path).convert("RGB")
    source_w, source_h = pil.size

    print("backend=torch")
    print(f"model={args.model}")
    print(f"device={args.device}")
    print(f"input={image_path}")
    print(f"source_size={source_w}x{source_h}")
    print(f"model_size={args.size}")
    print(f"dtype={args.dtype}")
    print(f"include_load={args.include_load}")
    print(f"load_s={load_s:.6f}")
    print(f"warmup={args.warmup}")
    print(f"iterations={len(times)}")
    print(f"mean_s={statistics.fmean(times):.6f}")
    print(f"median_s={statistics.median(times):.6f}")
    print(f"min_s={min(times):.6f}")
    print(f"max_s={max(times):.6f}")


if __name__ == "__main__":
    main()

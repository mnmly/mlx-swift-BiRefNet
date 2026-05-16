"""
Run the official BiRefNet PyTorch inference on a single image and dump:
- the raw sigmoid mask as a flat float32 numpy file (`<out>.npy`), 1024x1024
- the resized-back grayscale PNG (`<out>.png`)

Usage:
    python python_infer.py <image_path> <out_basename>
"""
import sys
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation


def main(image_path: str, out_basename: str) -> None:
    print(f"loading model ...")
    model = AutoModelForImageSegmentation.from_pretrained(
        "ZhengPeng7/BiRefNet", trust_remote_code=True
    )
    model = model.to(torch.float32).eval()

    SIZE = (1024, 1024)
    tfm = transforms.Compose([
        transforms.Resize(SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    img_pil = Image.open(image_path).convert("RGB")
    orig_w, orig_h = img_pil.size
    print(f"image: {orig_w}x{orig_h}")

    x = tfm(img_pil).unsqueeze(0)
    print(f"input tensor: {tuple(x.shape)}")

    with torch.no_grad():
        out = model(x)
        # eval-mode returns scaled_preds directly (a list); last element is the
        # final prediction at input resolution.
        if isinstance(out, (list, tuple)):
            logits = out[-1]
        else:
            logits = out
        mask = torch.sigmoid(logits).float()   # (1, 1, 1024, 1024)

    print(f"sigmoid mask: {tuple(mask.shape)}")

    # Save raw 1024x1024 mask (BEFORE resize-back) so we can compare against
    # the equivalent Swift output at the same resolution.
    raw = mask[0, 0].cpu().numpy().astype(np.float32)
    np.save(f"{out_basename}.npy", raw)
    print(f"wrote {out_basename}.npy  shape={raw.shape} dtype={raw.dtype}")
    print(f"  min={raw.min():.4f}  max={raw.max():.4f}  mean={raw.mean():.4f}")

    # Resize-back to original resolution + write a viewable PNG.
    mask_resized = torch.nn.functional.interpolate(
        mask, size=(orig_h, orig_w), mode="bilinear", align_corners=True
    )[0, 0].cpu().numpy()
    png = (np.clip(mask_resized, 0, 1) * 255.0).astype(np.uint8)
    Image.fromarray(png, mode="L").save(f"{out_basename}.png")
    print(f"wrote {out_basename}.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

# mlx-swift-BiRefNet

[BiRefNet](https://github.com/ZhengPeng7/BiRefNet) ported to Apple Silicon
via MLX-Swift. The canonical Swin-Large + ASPP-Deformable variant; loads the
official `ZhengPeng7/BiRefNet` HuggingFace checkpoint.

## Status

- Swin-v1 backbone (T/S/B/L) — ported, shape-tested.
- BiRefNet decoder with `mul_scl_ipt='cat'`, `cxt_num=3`, `dec_ipt_split`,
  `gdt_convs` sigmoid attention — ported, shape-tested.
- ASPP-Deformable with a custom **Metal kernel for DCNv2** (modulated
  deformable conv) — implemented, identity-case parity vs `Conv2d`
  verified.
- Weight converter (PyTorch `.safetensors` → MLX `.safetensors`) — implemented.
- High-level `BiRefNet.segment(image:)` pipeline — implemented.
- End-to-end inference against the official `ZhengPeng7/BiRefNet`
  checkpoint — **working**. All 687 converted tensors load with
  `verify: [.noUnusedKeys]` passing.
- **Numerical parity vs the official PyTorch reference**: on a 1024×1024
  image, mean per-pixel abs diff = **0.005**, IoU at threshold 0.5 = **0.9905**
  (≈99.4% pixel agreement). The remaining drift comes mostly from
  CoreGraphics vs PIL bilinear resampling in the preprocessor (outside the
  model itself).

## Benchmarks

Single 1024×1024 forward pass on Apple Silicon (`m-series`, MLX 0.31.3):

| Precision | Cold (1st run, includes Metal JIT) | Warm |
|-----------|-----------------------------------:|-----:|
| FP32      | 1.08 s                             | ~0.9 s |
| FP16      | 0.96 s                             | ~0.9 s |

(Numbers from the CLI: input image preprocess → 1024×1024 model forward →
sigmoid → bilinear resize to original resolution → grayscale PNG encode.)

## Usage

### 1. Convert the checkpoint

The Swift converter accepts a `.safetensors` file with PyTorch layout. If you
have HF's `pytorch_model.bin` (pickle), convert it first with:

```bash
python3 - <<'PY'
import torch, safetensors.torch as st
sd = torch.load("pytorch_model.bin", map_location="cpu", weights_only=True)
# Some BiRefNet checkpoints prefix every key with "model." or "module." — strip.
sd = {k[len(p):] if k.startswith(p) else k for k, _ in sd.items() for p in ["model.", "module."]}
sd = {k: v.contiguous() for k, v in sd.items()}
st.save_file(sd, "model.safetensors")
PY
```

Then run the Swift converter (transposes Conv2d → NHWC, drops the
`relative_position_index` buffers, remaps `conv_out1.0.*` → `conv_out1.*`):

```bash
swift run birefnet-convert model.safetensors birefnet-mlx.safetensors
```

### 2. Run inference

```bash
swift run birefnet-cli input.jpg mask.png --weights birefnet-mlx.safetensors --size 1024
```

For lower memory (and ~2× speedup on Apple Silicon), use float16:

```bash
swift run birefnet-cli input.jpg mask.png --weights birefnet-mlx.safetensors --fp16
```

### 3. Library usage

```swift
import MLXBiRefNet
import CoreGraphics

let model = BiRefNet()
try model.loadWeights(url: URL(fileURLWithPath: "birefnet-mlx.safetensors"))

let cg = loadCGImage(url: URL(fileURLWithPath: "input.jpg"))!
let mask = try model.segment(cg)
try saveCGImage(mask, url: URL(fileURLWithPath: "mask.png"))
```

## Architecture

```
Image (B,H,W,3)
        │
        ▼
    Swin-v1 (called twice for mul_scl_ipt='cat': full-res + half-res, then concat)
    └── 4 stages → x1, x2, x3, x4
        │
        ▼
    Decoder
    ├── x4 += cxt (context skip: upsampled x1/x2/x3 concatenated along C)
    ├── squeeze_module: BasicDecBlk(x4 + cxt sum → x4_C)
    ├── stage4: ipt_blk5(image) cat → decoder_block4 → gdt_attn4
    ├── stage3: lateral_block4(x3) + upsample(p4) → ipt_blk4 cat → decoder_block3 → gdt_attn3
    ├── stage2: lateral_block3(x2) + upsample(p3) → ipt_blk3 cat → decoder_block2 → gdt_attn2
    ├── stage1: lateral_block2(x1) + upsample(p2) → ipt_blk2 cat → decoder_block1
    └── upsample to (H,W) → ipt_blk1 cat → conv_out1 (1×1 → 1ch logits)
        │
        ▼
    sigmoid → resize to original → grayscale mask
```

Every `BasicDecBlk` has a built-in `ASPPDeformable` attention with 1 + 3
deformable parallel branches at kernel sizes `[1, 3, 7]`, plus a global
average pool branch.

## Custom Metal kernel: DCNv2

The decoder relies on modulated deformable convolution (DCNv2), which has no
native MLX op. This package ships a `MLXFast.metalKernel` implementation:

```
Sources/MLXBiRefNet/Modules/DCNv2Kernel.swift
```

It runs one Metal thread per output element, computing a bilinear-interpolated
sample at the deformed kernel position for each `(b, h, w, c_out)` and
weighting it by `2 · sigmoid(modulator_conv(x))`. The identity case
(`offset=0, mask=1`) is unit-tested against plain `Conv2d` to within 1e-4.

## Layout & key gotchas

- All tensors are **NHWC** in MLX (PyTorch ships NCHW). Conv2d weights
  transpose `(out, in, kH, kW) → (out, kH, kW, in)` at conversion time.
- Swin's `relative_position_index` buffers are deterministic from the window
  size; the Swift module recomputes them locally and the converter drops them.
- `decoder.conv_out1` is `nn.Sequential(Conv2d)` in PyTorch (one extra
  `.0.` nesting level); the converter strips it.

## Tests

```bash
xcodebuild -scheme mlx-swift-BiRefNet-Package -destination 'platform=macOS' test
```

Currently covered:
- DCNv2 kernel parity vs `Conv2d` (identity case).
- DCNv2 kernel sensitivity to offset (non-zero offset must change the output).
- Swin-T shape contract on a 224×224 input.
- End-to-end BiRefNet forward shape contract.
- Weight loading with `verify: [.noUnusedKeys]` on the official checkpoint
  (auto-skipped if `weights/birefnet-mlx.safetensors` is absent).
- Distributional parity: the mask on the bundled test image must be sharply
  bimodal (≥10% confident foreground, ≥10% confident background, ≤30%
  mid-band). Locks in qualitative correctness against the official weights.
- **Numerical parity vs Python**: element-wise comparison of the Swift
  1024×1024 sigmoid mask against the PyTorch reference (`parity/python-out.npy`)
  with thresholds `meanAbsDiff < 1e-2` and `IoU(thr=0.5) > 0.98`.
  Regenerate the reference with `parity/python_infer.py`.

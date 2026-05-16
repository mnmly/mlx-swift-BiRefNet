# BiRefNet Swift / MLX Port — Plan

## Goal

Port the canonical BiRefNet model (Swin-Large backbone, `dec_att='ASPPDeformable'`)
from PyTorch to MLX-Swift, end-to-end. Load the official
`ZhengPeng7/BiRefNet` checkpoint and produce a foreground/saliency mask for an
input image.

## Acceptance Criteria

- `xcodebuild -scheme MLXBiRefNet -destination 'platform=macOS' build` succeeds.
- A Swift converter rewrites the official `.pth` (or `pytorch_model.bin`) into a
  `model.safetensors` whose keys match the Swift module tree.
- `BiRefNet.load(modelDirectory:)` loads all weights with
  `verify: [.noUnusedKeys]` passing.
- End-to-end parity test: for a fixed RGB image at 1024×1024, mean per-pixel
  absolute mask difference vs. the Python reference is **≤ 1e-2** (float16) or
  **≤ 1e-4** (float32).
- `BiRefNet.segment(image:)` high-level API returns a `CGImage` mask the same
  resolution as the input.
- README.md with usage, conversion, and benchmark numbers.

## Scope (Inference Path Only)

Excluded from this port:

- Training loop, losses, augmentation, dataset code.
- `auxiliary_classification` head (only used in training).
- `ms_supervision` intermediate outputs `m4/m3/m2` (training-only).
- `out_ref` GT/pred branches (training-only); but **`gdt_convs_*` +
  `gdt_attn_*` ARE on the inference path** because the sigmoid attention
  multiplies into `p4/p3/p2`.
- VGG/ResNet/PVTv2/DinoV3 backbones — Swin-L only.
- Non-`ASPPDeformable` decoder attention variants (`''`, `'ASPP'`).

## Config Snapshot (frozen for this port)

```
bb                  = swin_v1_l
mul_scl_ipt         = 'cat'
cxt_num             = 3
squeeze_block       = 'BasicDecBlk_x1'
dec_blk             = 'BasicDecBlk'
lat_blk             = 'BasicLatBlk'
dec_att             = 'ASPPDeformable'
dec_ipt             = True
dec_ipt_split       = True
ms_supervision     = True  (only the inference-time path)
out_ref             = True  (only gdt_convs / gdt_attn at inference)
batch_size          = 8   (=> BatchNorm2d enabled in checkpoint)
size                = 1024 × 1024
lateral_channels    = [1536, 768, 384, 192]  → doubled to [3072,1536,768,384] by mul_scl_ipt='cat'
```

## Package Layout

```
mlx-swift-BiRefNet/
├── Package.swift
├── Sources/
│   ├── MLXBiRefNet/
│   │   ├── BiRefNetConfig.swift
│   │   ├── Swin/
│   │   │   ├── SwinTransformer.swift         # full encoder
│   │   │   ├── WindowAttention.swift
│   │   │   ├── SwinBlock.swift
│   │   │   ├── PatchEmbed.swift
│   │   │   └── PatchMerging.swift
│   │   ├── Modules/
│   │   │   ├── BasicLatBlk.swift
│   │   │   ├── BasicDecBlk.swift
│   │   │   ├── SimpleConvs.swift             # ipt_blk{1..5}
│   │   │   ├── ASPPDeformable.swift
│   │   │   ├── DeformableConv2d.swift        # uses MLXFast.metalKernel
│   │   │   └── DCNv2Kernel.swift             # raw metal kernel source
│   │   ├── Decoder.swift
│   │   ├── BiRefNet.swift
│   │   ├── Pipeline.swift                    # high-level segment(image:) API
│   │   ├── WeightLoading.swift
│   │   └── Utilities.swift                   # bilinearResize, image2patches, etc.
│   ├── Convert/
│   │   └── Convert.swift                     # .pth → model.safetensors
│   └── BiRefNetCLI/
│       └── main.swift                        # convenience CLI: segment <input> <output>
└── Tests/MLXBiRefNetTests/
    └── ParityTests.swift
```

## Hardest Parts (Notes to Self)

### 1. DCNv2 (Modulated Deformable Conv) Metal Kernel

The decoder uses three deformable conv branches inside `ASPPDeformable`. PyTorch
calls `torchvision.ops.deform_conv2d(input, offset, weight, bias, padding,
mask=modulator, stride)`. Need to implement the forward pass as a single
MLXFast.metalKernel. Shape contract (NHWC for MLX):

- `input`:  [B, H, W, Cin]
- `offset`: [B, H, W, 2 * kH * kW]   from a regular Conv2d
- `mask`:   [B, H, W,     kH * kW]   from a regular Conv2d, then 2 * sigmoid(.)
- `weight`: [Cout, kH, kW, Cin]      (MLX Conv2d weight layout)
- `bias`:   [Cout]
- output:   [B, H, W, Cout]

For each output pixel `(b, y, x, c_out)`:

```
acc = bias[c_out]
for ky in 0..<kH:
  for kx in 0..<kW:
    g = ky * kW + kx                       # group index for offset/mask
    dy = offset[b, y, x, 2*g + 0]
    dx = offset[b, y, x, 2*g + 1]
    m  = mask  [b, y, x, g]
    # sample location in input space (before padding):
    p_y = y + ky - pad + dy
    p_x = x + kx - pad + dx
    # bilinear sample on input[b, :, :, c_in]
    for c_in in 0..<Cin:
       v = bilinear_sample(input[b, ..., c_in], p_y, p_x, zero_pad)
       acc += weight[c_out, ky, kx, c_in] * v * m
out[b, y, x, c_out] = acc
```

Implement as Metal kernel. Initial version: one thread per
`(b, y, x, c_out)` — outer parallelism. Optimization passes later.

### 2. Swin Window Attention with Padding to Window Multiple

At inference, input is 1024×1024 → after stride-4 patch embed: 256×256, window
size = 12 → 256/12 = 21 remainder 4. Need to pad to 264×264 inside each block,
attend, crop back. This is exactly what the Python does (`F.pad` then
`window_partition` then crop). Faithful port required.

### 3. mul_scl_ipt='cat' — Backbone Called Twice

`forward_enc` runs the backbone on `x` and on `F.interpolate(x, H//2, W//2)`.
Concatenates per-level along channel dim after resizing the half-res output up.
Doubles channel counts everywhere downstream.

### 4. Image Patches Injection (`dec_ipt_split`)

```python
ipt_blk_in_channels = [2**i * 3 for i in (10, 8, 6, 4, 0)]  # [3072, 768, 192, 48, 3]
```

At stage k, the input image is tiled into 2^k × 2^k patches and stacked along
channel dim before going through `SimpleConvs`. Tile counts are inferred from
`patch_ref.shape` vs `image.shape` — i.e., the ratio of the current decoder
feature's H to the image H gives the grid size.

## Step-by-Step Execution

1. Scaffold Package.swift, BiRefNetConfig, empty module shells. Confirm build.
2. Port Swin encoder. Verify with shape test: input 1×3×1024×1024
   → outputs [(1,192,256,256), (1,384,128,128), (1,768,64,64), (1,1536,32,32)]
   (will be NHWC in Swift: [(1,256,256,192), ...]).
3. Convert Swin-L pretrained piece of the checkpoint, load, run; compare
   feature sum/mean vs Python at one shape.
4. Port BasicLatBlk, BasicDecBlk (no DCN yet — stub `dec_att` as identity), SimpleConvs.
5. Port Decoder.forward end-to-end (still no DCN). Build full BiRefNet with
   ASPP→identity stub. Run with random init at small res, just shape check.
6. Implement DCNv2 kernel. Unit test against a known case (zero offset + mask=1
   should match Conv2d).
7. Implement ASPPDeformable using DCNv2.
8. Convert full BiRefNet checkpoint, load everything, run, compare end-to-end
   mask vs Python on the same image.
9. Build Pipeline.swift (image → resize → normalize → forward → resize back →
   CGImage mask).
10. Benchmark; write README.

## Working Notes

- MLX Conv2d weight layout: `(out, kH, kW, in)`. PyTorch is `(out, in, kH, kW)`.
  Transpose at conversion time: `(0, 2, 3, 1)`.
- BatchNorm weights map directly; key names: `weight`, `bias`, `running_mean`,
  `running_var`. MLX has `BatchNorm`.
- `nn.Identity` in PyTorch → no weight. When the checkpoint was trained with
  batch_size > 1, BN is *real* and there are 4 buffers per BN layer.
- All decoder `nn.Conv2d` are NCHW in PyTorch — convert to NHWC at load time.
- Top-level model key on HF is just the bare state_dict (`PyTorchModelHubMixin`)
  so weight keys begin at `bb.`, `decoder.`, `squeeze_module.`, etc.

## Lessons (will append as we hit them)

(empty for now)

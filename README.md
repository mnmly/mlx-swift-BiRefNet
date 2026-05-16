# mlx-swift-BiRefNet

[BiRefNet](https://github.com/ZhengPeng7/BiRefNet) ported to Apple Silicon
via MLX-Swift. The canonical Swin-Large + ASPP-Deformable variant; loads
the official `ZhengPeng7/BiRefNet` HuggingFace checkpoint.

## Status

| | |
|---|---|
| Correctness | ✅ IoU 0.9905 vs official PyTorch on a 1024×1024 fixture |
| Public weights | ✅ `ZhengPeng7/BiRefNet` loads with zero unused keys |
| Performance (fp32) | ✅ **0.92× of Torch/MPS** (Swift faster, both inference-only and end-to-end) |
| Performance (fp16) | ⚠️ 1.56-1.60× slower than Torch/MPS — see [`PERF_NOTES.md`](PERF_NOTES.md) |
| Cold model load | ✅ **27-45× faster** than Torch (~30 ms vs ~1 s) |

## Usage

The package's public entry point is `BiRefNetPipeline`. It mirrors the
`MoGePipeline` / `DepthAnything3Pipeline` shape used elsewhere in this
suite of MLX-Swift ports.

```swift
import MLXBiRefNet
import CoreGraphics

// One-call factory: weights path → BiRefNetPipeline.
let pipeline = try MLXBiRefNet.fromPretrained(
    "/path/to/birefnet-mlx.safetensors",
    dtype: .float16   // .float32 for matching the Python reference exactly
)

// CGImage in → BiRefNetPrediction out.
let cg = loadCGImage(url: URL(fileURLWithPath: "input.jpg"))!
let prediction = pipeline(cg)

// Typed accessors:
let modelResMask  = prediction.mask           // (1, 1024, 1024, 1) — sigmoid mask at model resolution
let sourceResMask = prediction.maskAtSource   // (1, sourceH, sourceW, 1) — resampled back to input resolution
let cgMask = try prediction.maskCGImage()     // 8-bit grayscale CGImage

try saveCGImage(cgMask, url: URL(fileURLWithPath: "mask.png"))
```

For tight loops (video frames, batched inference), reach for
`pipeline.preprocess(image)` and `pipeline.predict(tensor)` directly to
amortise tensor decoding.

### CLI (lower-level)

```bash
# Convert PyTorch safetensors → MLX safetensors (transpose Conv2d to NHWC,
# drop deterministic buffers).
swift run birefnet-convert model.safetensors birefnet-mlx.safetensors

# Run inference on a single image.
.xcdd/Build/Products/Release/birefnet-cli \
    input.jpg mask.png \
    --weights birefnet-mlx.safetensors \
    --size 1024 --fp16
```

If you only have the HF `pytorch_model.bin` (pickle), convert it to
safetensors with the snippet in the *Weight conversion* section below.

### Bare model (lower-level still)

```swift
let model = BiRefNet()
try model.loadWeights(url: weightsURL, dtype: .float16, strict: true)
let logits = model(nhwcInputTensor)     // (1, H, W, 1)
let mask = sigmoid(logits)
```

## Benchmarks

Hardware: Apple Silicon `m-series`, macOS 14+, MLX 0.31.3. Measured with
`Benchmarks/torch_birefnet_bench.py` and `Tools/birefnet-bench/`, both
mirroring the same protocol (2 warmup + 10 measured iterations, matched
dtype). See [`Benchmarks/README.md`](Benchmarks/README.md) for reproduction.

| Mode | dtype | Backend | mean_s | median_s | min_s | max_s | Ratio (Swift / Torch) |
|---|---|---|---:|---:|---:|---:|---:|
| inference-only | fp16 | Torch (MPS) | 0.163 | 0.163 | 0.163 | 0.163 | — |
| inference-only | fp16 | mlx-swift   | **0.261** | 0.261 | 0.260 | 0.263 | 1.60× slower |
| inference-only | fp32 | Torch (MPS) | 0.327 | 0.327 | 0.327 | 0.327 | — |
| inference-only | fp32 | mlx-swift   | **0.302** | 0.302 | 0.301 | 0.302 | **0.92× (faster)** |
| end-to-end     | fp16 | Torch (MPS) | 0.178 | 0.178 | 0.176 | 0.181 | — |
| end-to-end     | fp16 | mlx-swift   | **0.277** | 0.277 | 0.275 | 0.279 | 1.56× slower |
| end-to-end     | fp32 | Torch (MPS) | 0.341 | 0.340 | 0.338 | 0.345 | — |
| end-to-end     | fp32 | mlx-swift   | **0.318** | 0.317 | 0.316 | 0.327 | **0.93× (faster)** |
| cold model load | fp16 | Torch (MPS) | 0.961 | — | — | — | — |
| cold model load | fp16 | mlx-swift  | 0.036 | — | — | — | **27× faster** |
| cold model load | fp32 | Torch (MPS) | 1.211 | — | — | — | — |
| cold model load | fp32 | mlx-swift  | 0.027 | — | — | — | **45× faster** |

**Takeaway**: at fp32, mlx-swift beats Torch/MPS on both inference-only
and end-to-end. At fp16, mlx-swift is ~1.6× slower — the remaining gap
is Apple's tile-core (`simdgroup_matrix`) fp16 matmul throughput, which
MLX's general matmul accesses but our custom DCN kernel doesn't.

Stage breakdown (mlx-swift, fp16): encoder is 0.115 s (44%), decoder is
0.140 s (54%). The decoder bottleneck (custom DCNv2 kernel) was rewritten
as `bilinear-gather + MPSGraph fp16 matmul`, which dropped the decoder
share from 0.647 s → 0.140 s (**4.6× faster**); dual-stream encoder
shaved another ~7 ms. See [`PERF_NOTES.md`](PERF_NOTES.md) for the
optimisation history including one failed fused-kernel experiment.

## Numerical parity

The end-to-end parity test (`Tests/MLXBiRefNetTests/ParityFixtureTests.swift`)
runs the pipeline on the same input tensor PyTorch consumed and compares
element-wise against the fixture in `Tests/Fixtures/`. Tolerances:

| Output | meanAbs tol | maxAbs tol | measured |
|---|---:|---:|---|
| `output.mask` (model res, 1024×1024) | 8e-3 | 1.0 | meanAbs=0.00505, maxAbs=0.964 |
| `output.mask_source` (source res, 1598×1600) | 8e-3 | 1.0 | meanAbs=0.00503, maxAbs=0.943 |

The drift floor (~5e-3 meanAbs) is the *model's* numerical noise; even
with bit-identical input the Swift port can't match Torch exactly because
the DCNv2 Metal kernel and `Upsample.linear` are implemented differently
than `torchvision.ops.deform_conv2d` / `F.interpolate`. Both are
*correct*, neither is bit-identical. At the user-visible level the mask
agreement is **IoU 0.9905 at threshold 0.5** (99.43% pixel agreement on
the bundled cat image).

## Architecture

```
Image (B, H, W, 3) NHWC
        │
        ▼
    Swin-v1-L (called twice for mul_scl_ipt='cat': full-res + half-res, concat)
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
    └── upsample to (H, W) → ipt_blk1 cat → conv_out1 (1×1 → 1ch logits)
        │
        ▼
    sigmoid → resize to source → grayscale mask
```

Every `BasicDecBlk` carries an `ASPPDeformable` attention with 1 + 3
deformable parallel branches at kernel sizes `[1, 3, 7]`, plus a global
average pool branch.

## Custom Metal kernel: DCNv2

The decoder relies on modulated deformable convolution (DCNv2), which has
no native MLX op. This package ships a `MLXFast.metalKernel` implementation
at `Sources/MLXBiRefNet/Modules/DCNv2Kernel.swift`. It runs one Metal thread
per output element, computing a bilinear-interpolated sample at the
deformed kernel position for each `(b, h, w, c_out)` and weighting it by
`2 · sigmoid(modulator_conv(x))`. The identity case
(`offset=0, mask=1`) is unit-tested against plain `Conv2d` to within 1e-4.

The kernel is correct but not fast — see PERF_NOTES.md.

## Weight conversion

The Swift converter (`birefnet-convert`) accepts a `.safetensors` file with
PyTorch layout. The official `ZhengPeng7/BiRefNet` repo ships
`model.safetensors` directly (fp16, 444 MB), so no PyTorch is needed.

```bash
# Download (or huggingface-cli download ZhengPeng7/BiRefNet model.safetensors)
curl -L -o weights/birefnet-pt.safetensors \
    https://huggingface.co/ZhengPeng7/BiRefNet/resolve/main/model.safetensors

# Convert: NHWC transpose for Conv2d weights, drop 67 buffer keys
# (43 BN num_batches_tracked + 24 deterministic relative_position_index).
.xcdd/Build/Products/Release/birefnet-convert \
    weights/birefnet-pt.safetensors \
    weights/birefnet-mlx.safetensors
```

If your checkpoint is a `pytorch_model.bin` (pickle), convert to safetensors
first:

```bash
python3 - <<'PY'
import torch, safetensors.torch as st
sd = torch.load("pytorch_model.bin", map_location="cpu", weights_only=True)
for p in ["model.", "module."]:
    sd = {(k[len(p):] if k.startswith(p) else k): v for k, v in sd.items()}
sd = {k: v.contiguous() for k, v in sd.items()}
st.save_file(sd, "model.safetensors")
PY
```

## Tests

```bash
# Pipeline shape + DCN unit tests (no env vars needed).
xcodebuild -scheme mlx-swift-BiRefNet-Package -destination 'platform=macOS' test

# Real-weights + parity tests (env vars must be prefixed `TEST_RUNNER_`
# so xcodebuild forwards them to the test runner).
TEST_RUNNER_BIREFNET_WEIGHTS=$PWD/weights/birefnet-mlx.safetensors \
TEST_RUNNER_BIREFNET_FIXTURE_DIR=$PWD/Tests/Fixtures \
TEST_RUNNER_BIREFNET_TEST_IMAGE=$PWD/weights/test.jpg \
    xcodebuild -scheme mlx-swift-BiRefNet-Package \
        -destination 'platform=macOS' -derivedDataPath .xcdd test
```

Test inventory (9 tests):

- `DCNv2Tests` — kernel parity vs `Conv2d` in the identity case
  (`offset=0, mask=1` ⇒ standard Conv2d); kernel sensitivity to non-zero
  offset.
- `MLXBiRefNetTests` — Swin-T shape contract on 224×224 input; full
  BiRefNet forward shape contract; config arithmetic.
- `WeightLoadingTests` — `verify: [.noUnusedKeys]` on the converted
  checkpoint; distributional sanity on a real image (>10% confident
  foreground, >10% confident background, <30% mid-band).
- `ParityFixtureTests` — element-wise comparison vs the PyTorch reference
  in `Tests/Fixtures/birefnet_infer.safetensors`, with `(maxAbs, meanAbs)`
  tolerances justified in test comments.

## Repo layout

```
Sources/
├── MLXBiRefNet/           # the library
│   ├── BiRefNetConfig.swift
│   ├── BiRefNet.swift           # top-level Module (bare model)
│   ├── Pipeline.swift           # BiRefNetPipeline + Prediction + MLXBiRefNet enum
│   ├── Decoder.swift
│   ├── Utilities.swift
│   ├── WeightLoading.swift
│   ├── Swin/                    # encoder (PatchEmbed, BasicLayer, …)
│   └── Modules/                 # decoder blocks + DCNv2 Metal kernel
├── Convert/                # birefnet-convert CLI
└── BiRefNetCLI/            # birefnet-cli (segment image → PNG mask)

Tools/birefnet-bench/        # birefnet-bench (Swift bench)
Benchmarks/                  # Python bench + Benchmarks/README.md
Scripts/                     # generate_parity_fixture.py (Torch → safetensors fixture)
Tests/                       # XCTest sources + Tests/Fixtures/
```

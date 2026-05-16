# ``MLXBiRefNet``

[BiRefNet](https://github.com/ZhengPeng7/BiRefNet) — bilateral reference
foreground segmentation — ported to Apple Silicon via
[MLX-Swift](https://github.com/ml-explore/mlx-swift). Loads the official
`ZhengPeng7/BiRefNet` HuggingFace checkpoints and produces a
foreground/saliency mask for an input image.

## Overview

The recommended entry point is ``BiRefNetPipeline``. It wraps a
``BiRefNet`` model, holds the inference precision and resolution, and
exposes the public preprocessing / inference / `callAsFunction` surface
that mirrors the `MoGePipeline`-style API used elsewhere in this suite
of MLX-Swift ports.

```swift
import CoreGraphics
import MLXBiRefNet

// One-call factory: weights path → BiRefNetPipeline.
let pipeline = try MLXBiRefNet.fromPretrained(
    "/path/to/birefnet-mlx.safetensors",
    dtype: .float16
)

// CGImage in → BiRefNetPrediction out.
let image = loadCGImage(url: URL(fileURLWithPath: "input.jpg"))!
let prediction = pipeline(image)

// Typed accessors:
let modelResMask = prediction.mask           // (1, H, W, 1) at model resolution
let sourceResMask = prediction.maskAtSource  // (1, sourceH, sourceW, 1)
let cgMask = try prediction.maskCGImage()    // 8-bit grayscale CGImage

try saveCGImage(cgMask, url: URL(fileURLWithPath: "mask.png"))
```

For tight loops (video, batched inference), reach for
``BiRefNetPipeline/preprocess(_:)`` and ``BiRefNetPipeline/predict(_:)``
directly to amortise tensor decoding.

### Architecture

```text
Image (B, H, W, 3) NHWC
        │
        ▼
    Swin-v1-L (called twice for mul_scl_ipt='cat': full-res + half-res, concat)
    └── 4 stages → x1, x2, x3, x4
        │
        ▼
    Decoder (BiRefNetDecoder)
    ├── x4 += cxt (upsampled x1/x2/x3 concatenated along C)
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

Every ``BasicDecBlk`` carries an ``ASPPDeformable`` attention with 1 + 3
deformable parallel branches at kernel sizes `[1, 3, 7]` plus a global
average pool branch. The deformable conv (DCNv2) is implemented as a
custom Metal kernel via ``deformConv2dForward(input:offset:mask:weight:kernelSize:padding:)``.

### Weight conversion

Official BiRefNet checkpoints ship as PyTorch-layout `.safetensors`.
Convert once with ``BiRefNetWeights/convert(inputURL:outputURL:dtype:verbose:progress:)``
or the bundled `birefnet-convert` CLI — Conv2d weights transpose from
`(out, in, kH, kW)` to `(out, kH, kW, in)`, two deterministic /
PyTorch-only buffer keys are dropped, and a single decoder key is
remapped to match the bare-`Conv2d` Swift port.

## Topics

### Loading a model

- ``MLXBiRefNet``
- ``BiRefNetPipeline/fromPretrained(_:dtype:config:)``
- ``BiRefNetPipeline/fromPretrained(url:dtype:config:)``
- ``BiRefNet/loadWeights(url:dtype:strict:)``

### Running inference

- ``BiRefNetPipeline``
- ``BiRefNetPipeline/preprocess(_:)``
- ``BiRefNetPipeline/predict(_:)``
- ``BiRefNetPipeline/callAsFunction(_:)``
- ``BiRefNetPrediction``
- ``BiRefNetPrediction/mask``
- ``BiRefNetPrediction/maskAtSource``
- ``BiRefNetPrediction/maskCGImage()``

### Preprocessing & I/O

- ``ImageNorm``
- ``ImageNorm/imageNet``
- ``loadCGImage(url:)``
- ``saveCGImage(_:url:)``
- ``BiRefNetPipelineError``

### Configuration

- ``BiRefNetConfig``
- ``BiRefNetConfig/Backbone``
- ``BiRefNetConfig/MultiScaleInput``
- ``BiRefNetConfig/DecoderAttention``
- ``BiRefNetConfig/swinLargeDefault``
- ``BiRefNetConfig/lateralChannels``
- ``BiRefNetConfig/contextChannels``
- ``SwinSpec``

### Converting checkpoints

- ``BiRefNetWeights``
- ``BiRefNetWeights/convert(inputURL:outputURL:dtype:verbose:progress:)``
- ``BiRefNetWeights/ConversionStats``

### Lower-level model surface

- ``BiRefNet``
- ``BiRefNet/callAsFunction(_:)``
- ``BiRefNetDecoder``
- ``SwinTransformer``

### Building blocks

- ``BasicDecBlk``
- ``BasicLatBlk``
- ``SimpleConvs``
- ``ASPPDeformable``
- ``ASPPModuleDeformable``
- ``DeformableConv2d``
- ``IdentityAtt``

### Custom Metal kernels

- ``deformConv2dForward(input:offset:mask:weight:kernelSize:padding:)``

### Utilities

- ``bilinearResize(_:_:_:)``
- ``image2patches(_:gridH:gridW:)``
- ``runSequential(_:on:)``

<!--
Group naming follows the swift-docc-spm convention: each ## Topics
group is named after a *user task* ("Loading a model", "Running
inference", "Converting checkpoints"), not after a code subsystem.

Symbol links use signature-sensitive double backticks. The two
`fromPretrained` overloads are disambiguated by their *first* parameter
labels, which DocC encodes in the link suffix.
-->

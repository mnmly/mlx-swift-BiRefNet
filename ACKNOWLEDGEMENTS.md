# Acknowledgements

This project is a Swift / MLX port. The hard architectural work was done
upstream; this repo translates it to Apple Silicon's tooling and adds a
SwiftUI demo on top. Credit to:

## Upstream models

### BiRefNet — [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet)

The original Python implementation, training recipe, and every public
checkpoint listed in `Examples/BiRefNetApp/BiRefNetApp/ModelCatalog.swift`.
Most files under `Sources/MLXBiRefNet/` are 1:1 ports of files under the
upstream's `models/` tree (modulo Python → Swift conventions, NCHW →
NHWC, and a custom Metal kernel for the modulated deformable conv).

- License: MIT
- Citation: Peng Zheng et al., *"Bilateral Reference for High-Resolution
  Dichotomous Image Segmentation"*, CAAI AIR (2024).

### Swin Transformer — [microsoft/Swin-Transformer](https://github.com/microsoft/Swin-Transformer)

The Swin-v1 backbone in `Sources/MLXBiRefNet/Swin/` is a port of
BiRefNet's `models/backbones/swin_v1.py`, which is itself derived from
Microsoft's reference implementation. Window attention, the cyclic
shift mask, the relative position bias table — all upstream.

- License: MIT
- Citation: Ze Liu et al., *"Swin Transformer: Hierarchical Vision
  Transformer using Shifted Windows"*, ICCV 2021.

### DCNv2 / Modulated Deformable Convolution

The deformable convolution math used inside `ASPPDeformable` is from
the DCNv2 paper. Our reference for the bilinear-gather / mask
multiplication / weight matmul decomposition is
`torchvision.ops.deform_conv2d`, which the upstream BiRefNet calls
directly.

- Citation: Xizhou Zhu et al., *"Deformable ConvNets v2: More
  Deformable, Better Results"*, CVPR 2019.

## Runtime

### MLX & MLX-Swift — [ml-explore/mlx](https://github.com/ml-explore/mlx), [ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift)

The MLX framework + its Swift bindings are the runtime everything in
`Sources/MLXBiRefNet/` is built on: lazy graph execution, Metal kernel
JIT compilation (`MLXFast.metalKernel`), MPSGraph-backed matmul, the
`Module` / `@ModuleInfo` parameter tree, and safetensors I/O.

- License: MIT (both)
- By Apple.

### swift-argument-parser — [apple/swift-argument-parser](https://github.com/apple/swift-argument-parser)

Powers the `birefnet-convert` / `birefnet-cli` / `birefnet-bench` CLIs.

- License: Apache-2.0
- By Apple.

### swift-docc-plugin — [swiftlang/swift-docc-plugin](https://github.com/swiftlang/swift-docc-plugin)

Generates the static documentation site under `docs/`.

- License: Apache-2.0
- By the Swift project.

## Datasets & checkpoints (not bundled)

This repository contains **no model weights or images**. The demo app
downloads the official `ZhengPeng7/BiRefNet*` checkpoints from
HuggingFace at runtime; all 16 variants live under
[ZhengPeng7's HuggingFace collection](https://huggingface.co/collections/ZhengPeng7/birefnet).
Checkpoint licenses are inherited from the upstream BiRefNet release
(MIT). The sample image used in tests / benchmarks
(`weights/test.jpg`) is `Cat03.jpg` from Wikimedia Commons (public
domain).

## Reporting attribution issues

If something here is missing credit, mis-credited, or relicensed
upstream and we haven't caught up, please open an issue and we'll
update this file.

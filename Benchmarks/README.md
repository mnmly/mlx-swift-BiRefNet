# Benchmarks — BiRefNet

Two benchmarks sharing the same protocol:

- `Benchmarks/torch_birefnet_bench.py` — official PyTorch BiRefNet on
  Apple Silicon's MPS backend.
- `Tools/birefnet-bench/BiRefNetBench.swift` — the mlx-swift port through the
  high-level `BiRefNetPipeline` API.

Both report `inference-only` (preloaded NHWC/NCHW tensor) and
`end-to-end` (`--include-load`, which reloads the image and re-runs the
preprocessor on every iteration), plus `load_s` (cold model load),
`warmup`, `iterations`, and `mean_s / median_s / min_s / max_s` over the
measured runs.

## Reproduction

### Python (Torch / MPS)

```bash
# in a venv with torch / transformers / pillow installed
python Benchmarks/torch_birefnet_bench.py \
    --input weights/test.jpg \
    --device mps \
    --dtype float16 \
    --warmup 2 --iterations 10

# end-to-end (reloads image + reruns preprocess every iteration)
python Benchmarks/torch_birefnet_bench.py \
    --input weights/test.jpg --device mps --dtype float16 \
    --include-load --warmup 2 --iterations 10
```

### Swift (mlx-swift)

Build via `xcodebuild` so the binary has access to mlx-swift's bundled
Metal library:

```bash
xcodebuild -scheme birefnet-bench -destination 'platform=macOS' \
    -derivedDataPath .xcdd -configuration Release build

.xcdd/Build/Products/Release/birefnet-bench \
    --weights weights/birefnet-mlx.safetensors \
    --input weights/test.jpg \
    --dtype float16 \
    --warmup 2 --iterations 10

# end-to-end
.xcdd/Build/Products/Release/birefnet-bench \
    --weights weights/birefnet-mlx.safetensors \
    --input weights/test.jpg \
    --dtype float16 \
    --include-load --warmup 2 --iterations 10
```

## Protocol notes

- **Matched dtype on both sides.** Reporting fp16 Swift against fp32 Torch
  would flatter Swift. Always pass `--dtype` on both invocations.
- **Same image, same resolution, same iteration count.** The defaults are
  identical: 1024×1024 model resolution, 2 warmup + 10 measured iterations.
- **Synchronisation.** Python explicitly calls `torch.mps.synchronize()`
  inside `run_once` and immediately before starting the timer. Swift calls
  `MLX.eval(...)` on the outputs inside `run_once` so the lazy graph
  materialises before the timer stops.
- **`load_s` is cold model load**, including weight file parse + module
  param dictionary unflatten. Measured once, not part of `mean_s`.

## Performance gate

The `port-mlx-to-swift` skill's release gate: Swift total inference must be
within `1.2×` of Torch at matched dtype, with no single stage `>1.5×`
slower. If the gate fails, a `PERF_NOTES.md` at the repo root names the
slow stage and the hypothesis.

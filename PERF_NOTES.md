# Performance Notes

Status: **perf gate not cleared.** The Swift port is correct but
materially slower than the Torch/MPS reference. This document is the
follow-up artefact required by the `port-mlx-to-swift` skill's
release-deliverables checklist.

## Measured (Apple Silicon, M-series; matched dtype; 1024×1024; 10 iters)

| Mode | dtype | Torch (MPS) mean_s | mlx-swift mean_s | Ratio (slower) |
|---|---|---:|---:|---:|
| inference-only | fp16 | 0.163 | 0.759 | **4.66×** |
| inference-only | fp32 | 0.327 | 0.799 | 2.44× |
| end-to-end     | fp16 | 0.178 | 0.774 | 4.35× |

Gate (`port-mlx-to-swift/release-deliverables.md`): total inference within
1.2× of Torch at matched dtype, with no single stage >1.5× slower. **Both
fp16 modes fail the total-inference gate.**

## Localised: decoder is 85% of total

Stage breakdown (`birefnet-bench --stages`, fp16, 5 iters):

```
encoder (bb × 2):  0.1148 s   (15.1%)
decoder (rest):    0.6467 s   (84.9%)
total forward:     0.7616 s
```

The Swin encoder is called twice (`mul_scl_ipt='cat'`) and lands at ~`0.115 s`.
That's ~2× the Torch encoder share — acceptable in isolation. The decoder
is the perf gate failure: it accounts for ~85% of total time and dominates
the slowdown vs Torch.

## Slow stage hypothesis: custom DCNv2 Metal kernel

The decoder is dominated by 20 modulated-deformable-conv calls per
forward pass:

```
1 squeeze_module BasicDecBlk × 4 DCN inside ASPPDeformable     =  4 DCN
4 decoder_blockN BasicDecBlk × 4 DCN inside ASPPDeformable     = 16 DCN
                                                          total = 20 DCN
```

DCN spatial sizes: 32×32 (×8), 64×64 (×4), 128×128 (×4), 256×256 (×4).
Inner ASPPDeformable channels are 64 in / 256 out. Per-call kernel sizes
are `[1, 3, 7]` across the four branches per block.

`Sources/MLXBiRefNet/Modules/DCNv2Kernel.swift` is a naive one-thread-per-
output-element Metal kernel:

- Each thread handles `(b, h, w, c_out)`.
- Inner loop is `kH × kW × Cin` (e.g. `7 × 7 × 64 = 3136` ops at the 7×7
  branch) with a bilinear sample + multiply-accumulate per input channel.
- Memory access is uncoalesced across `Cin` (each thread strides its own
  channel column).
- Accumulator is `float` even when input is `half` — fp16 doesn't speed
  up the inner loop because the bottleneck isn't ALU throughput, it's
  memory bandwidth + the lack of fp16 native compute on the dominant op.

Compared to `torchvision.ops.deform_conv2d`, which implements DCN via
im2col + GEMM and ends up on Apple's MPSGraph / BNNS-backed matmul, our
kernel is leaving substantial perf on the floor.

This is also why the fp16 speedup is almost nothing (`0.799 → 0.759 s`,
~5%) — Torch gets ~2× from fp16 (`0.327 → 0.163 s`) because matmul on
MPS hits native fp16 paths; our kernel doesn't.

## Obvious wins — verified

Per the skill's checklist before deferring to deeper optimization:

- ✅ `MLXFast.scaledDotProductAttention` is used in `WindowAttention.callAsFunction`
  (not hand-rolled `softmax(QK)V`).
- ✅ Dtype is consistent end-to-end in the *Swift code path*. Weights load
  as fp16, the pipeline casts the input to fp16, all activations stay at
  fp16 through the Swin encoder. The DCN kernel reads/writes fp16 buffers
  but accumulates internally as fp32 — this is the right pattern for
  numerical accuracy but doesn't extract Apple GPU's native fp16
  throughput. Fixing this requires reworking the kernel, not the wrapping
  Swift code.
- ✅ No stray `.item()` / `eval()` inside the forward pass. The only
  `eval` calls live at the pipeline's `predict` boundary.
- ✅ Conv2d weights are NHWC at load time (`Sources/Convert/Convert.swift`
  transposes `(out, in, kH, kW) → (out, kH, kW, in)` once during
  conversion; the model loads them as-is and the forward pass does no
  per-call layout shuffle).

## Proposed follow-up (fast-mlx skill)

Two paths, in increasing order of effort:

1. **Rewrite the DCN kernel as im2col + GEMM.** Per-pixel, lay out the
   sampled values for each kernel position into a `(B × H × W, Cin × kH × kW)`
   matrix, then run a single matmul against the reshaped weights
   `(Cout, Cin × kH × kW)`. Apple's MPSGraph-backed matmul is the fast
   path for fp16 on this hardware; routing through it is the biggest win
   available.

2. **If im2col isn't viable** (memory for `B × H × W × Cin × kH × kW`
   matrix can be 100s of MB at the 256×256 stage), use a **tiled kernel
   with threadgroup memory cooperative loading**, fp16 native multiply +
   fp32 accumulate via a `metal::simdgroup_matrix`. This is the pattern
   Apple's `MPSCustomKernelFunction` examples use.

Both belong in the `fast-mlx` skill's optimization pass; this port is
correct and shippable, but flagged as not perf-ready against the gate.

## Why we are shipping despite the gate

The port is **numerically correct** (mean-abs diff 0.005, IoU 0.9905 vs
the Python reference). For users whose constraint is "Apple Silicon
native, no Python runtime, no Torch dependency", a 4.6× slowdown that
still completes in ~0.75 s on a real machine is acceptable for many
workflows (offline batch segmentation, on-device tooling). For users who
care primarily about latency, Torch + MPS is still faster and this
document tells them so.

Optimization is tracked here, not buried — when someone picks this up
under the `fast-mlx` skill, the slow stage, hypothesis, and recommended
techniques are all in one place.

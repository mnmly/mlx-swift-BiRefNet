// Modulated deformable convolution (DCNv2) — forward-only.
//
// PORT FROM: torchvision.ops.deform_conv2d (used in
//            BiRefNet's models/modules/deform_conv.py::DeformableConv2d).
//
// IMPLEMENTATION (decomposed for performance — see PERF_NOTES.md for the
// history of the previous all-in-one kernel and why it was slow):
//
// The DCN math factors as:
//
//     y[b, h, w, co] = Σ_k Σ_ci  W[co, k, ci] · (m[b,h,w,k] · sample(in, k, ci))
//                    = (gathered · W^T)[b, h, w, co]
//
// where `gathered[b, h, w, k, ci] = m[b,h,w,k] · bilinear_sample(in, dy_k, dx_k, ci)`
// only depends on the input + offset + mask (not the weight), and is shared
// across all Cout output channels.
//
// We compute it in two passes:
//
//   1. Custom Metal kernel: pure bilinear gather + modulator multiply, one
//      thread per `(b, h, w, k, ci)`. Output shape `(B, H·W, K·Cin)`.
//   2. MLX matmul against the flattened weight `(Cout, K·Cin)`. This hits the
//      MPSGraph fp16 fast path, which is ~10× faster than a hand-rolled
//      multiply-accumulate in a custom kernel.
//
// Inputs / outputs are NHWC (MLX Conv2d layout). Stride and dilation are
// hard-coded to 1 to match every BiRefNet call site.

import Foundation
import MLX
import MLXFast

// MARK: - Bilinear gather kernel

/// Source of the bilinear-gather kernel. Template params: `KH`, `KW`, `PAD`.
///
/// Each thread handles ONE element of the output `(B, H, W, K, Cin)` tensor,
/// where `K = KH·KW`. The thread:
///
/// 1. Decodes `(b, h, w, k, ci)` from its flat index.
/// 2. Looks up `(dy, dx) = offset[b, h, w, 2k:2k+2]` and `m = mask[b, h, w, k]`.
/// 3. Bilinear-samples `input[b, ?, ?, ci]` at the deformed position.
/// 4. Writes `m · sample` to `output[b, h, w, k, ci]`.
///
/// The mask multiplication is fused into the gather so the matmul that
/// follows can be a plain GEMM without an extra elementwise step.
private let bilinearGatherSource = """
    uint elem = thread_position_in_grid.x;

    int B    = input_shape[0];
    int Hi   = input_shape[1];
    int Wi   = input_shape[2];
    int Cin  = input_shape[3];

    // The output tensor shape is (B, H, W, K, Cin). Since the bilinear gather
    // operates at the same spatial resolution as the input (stride=1), the
    // output H/W equals input H/W. We encode K as a template constant.
    int K = KH * KW;
    int total = B * Hi * Wi * K * Cin;
    if ((int)elem >= total) return;

    int ci   =  (int)elem        % Cin;
    int k    = ((int)elem / Cin) % K;
    int wo   = ((int)elem / (Cin * K)) % Wi;
    int ho   = ((int)elem / (Cin * K * Wi)) % Hi;
    int b    =  (int)elem / (Cin * K * Wi * Hi);

    int ky = k / KW;
    int kx = k % KW;

    // Sample location (input-space, before clipping).
    int offsetBase = ((b * Hi + ho) * Wi + wo) * (2 * K) + 2 * k;
    int maskBase   = ((b * Hi + ho) * Wi + wo) * K + k;
    float dy = (float) offset[offsetBase + 0];
    float dx = (float) offset[offsetBase + 1];
    float m  = (float) mask  [maskBase];

    float sy = float(ho - PAD + ky) + dy;
    float sx = float(wo - PAD + kx) + dx;

    int y0 = (int) floor(sy);
    int x0 = (int) floor(sx);
    int y1 = y0 + 1;
    int x1 = x0 + 1;

    float wy1 = sy - float(y0);
    float wx1 = sx - float(x0);
    float wy0 = 1.0 - wy1;
    float wx0 = 1.0 - wx1;

    float c00 = wy0 * wx0;
    float c01 = wy0 * wx1;
    float c10 = wy1 * wx0;
    float c11 = wy1 * wx1;

    bool inY0 = (y0 >= 0 && y0 < Hi);
    bool inY1 = (y1 >= 0 && y1 < Hi);
    bool inX0 = (x0 >= 0 && x0 < Wi);
    bool inX1 = (x1 >= 0 && x1 < Wi);

    int rowStride   = Wi * Cin;
    int batchStride = Hi * rowStride;
    int base = b * batchStride;

    float s = 0.0;
    if (inY0 && inX0) s += c00 * (float) input[base + y0 * rowStride + x0 * Cin + ci];
    if (inY0 && inX1) s += c01 * (float) input[base + y0 * rowStride + x1 * Cin + ci];
    if (inY1 && inX0) s += c10 * (float) input[base + y1 * rowStride + x0 * Cin + ci];
    if (inY1 && inX1) s += c11 * (float) input[base + y1 * rowStride + x1 * Cin + ci];

    output[elem] = s * m;
    """

nonisolated(unsafe) private let bilinearGatherKernel: MLXFast.MLXFastKernel = {
    MLXFast.metalKernel(
        name: "dcnv2_bilinear_gather",
        inputNames: ["input", "offset", "mask"],
        outputNames: ["output"],
        source: bilinearGatherSource
    )
}()

// MARK: - Public DCN forward

/// Forward modulated-deformable-conv. Inputs are NHWC float arrays.
///
/// - Parameters:
///   - input:    `(B, H, W, Cin)`
///   - offset:   `(B, H, W, 2 · kH · kW)`
///   - mask:     `(B, H, W,      kH · kW)`  — already `2 · sigmoid(modulator)`
///   - weight:   `(Cout, kH, kW, Cin)`        — same layout as `MLXNN.Conv2d`
///   - kernelSize: `(kH, kW)`
///   - padding:  symmetric padding around the spatial dims.
/// - Returns: `(B, H, W, Cout)` with the same dtype as `input`.
public func deformConv2dForward(
    input: MLXArray,
    offset: MLXArray,
    mask: MLXArray,
    weight: MLXArray,
    kernelSize: (Int, Int),
    padding: Int
) -> MLXArray {
    precondition(input.ndim == 4)
    precondition(offset.ndim == 4)
    precondition(mask.ndim == 4)
    precondition(weight.ndim == 4)

    let B = input.dim(0)
    let H = input.dim(1)
    let W = input.dim(2)
    let Cin = input.dim(3)
    let Cout = weight.dim(0)
    let kH = kernelSize.0
    let kW = kernelSize.1
    let K = kH * kW

    // ── Step 1: bilinear gather + modulator fuse ────────────────────────
    // Output: (B, H, W, K, Cin), flat-indexed as one buffer.
    let gatherTotal = B * H * W * K * Cin
    let threadsPerGroup = min(256, gatherTotal)
    let gridSize = ((gatherTotal + threadsPerGroup - 1) / threadsPerGroup) * threadsPerGroup

    let gatherOut = bilinearGatherKernel(
        [input, offset, mask],
        template: [
            ("KH", kH),
            ("KW", kW),
            ("PAD", padding),
        ],
        grid: (gridSize, 1, 1),
        threadGroup: (threadsPerGroup, 1, 1),
        outputShapes: [[B, H, W, K, Cin]],
        outputDTypes: [input.dtype]
    )[0]

    // Reshape to (B·H·W, K·Cin) for the GEMM.
    let gatheredMat = gatherOut.reshaped([B * H * W, K * Cin])

    // ── Step 2: matmul (MPSGraph-backed fp16 fast path) ─────────────────
    // weight: (Cout, kH, kW, Cin) → (Cout, K · Cin), then transpose for
    //   `gathered · W^T` form.
    let weightFlat = weight.reshaped([Cout, K * Cin]).transposed(1, 0)
    let outFlat = gatheredMat.matmul(weightFlat)   // (B·H·W, Cout)

    return outFlat.reshaped([B, H, W, Cout])
}

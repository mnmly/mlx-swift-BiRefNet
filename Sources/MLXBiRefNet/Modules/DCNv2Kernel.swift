// Modulated deformable convolution (DCNv2) — forward-only Metal kernel.
//
// PORT FROM: torchvision.ops.deform_conv2d (used in
//            BiRefNet's models/modules/deform_conv.py::DeformableConv2d).
//
// Inputs are NHWC (MLX Conv2d layout). All tensors are float32 (cast at load
// time by the weight converter). Stride and dilation are hard-coded to 1 to
// match every BiRefNet call site.
//
// One thread per output element `(b, h, w, c_out)`:
//
//     acc = 0
//     top_y = h - PAD
//     top_x = w - PAD
//     for ky, kx in kernel:
//         dy = offset[b, h, w, 2*(ky*KW+kx) + 0]
//         dx = offset[b, h, w, 2*(ky*KW+kx) + 1]
//         m  = mask  [b, h, w,    ky*KW+kx]      // already 2 * sigmoid(modulator_conv)
//         (sy, sx) = (top_y + ky + dy, top_x + kx + dx)
//         for ci in 0..<Cin:
//             v = bilinear_sample(input[b], sy, sx, ci)
//             acc += weight[c_out, ky, kx, ci] * v * m
//     output[b, h, w, c_out] = acc

import Foundation
import MLX
import MLXFast

/// Source of the forward-only DCNv2 kernel. Template params: `KH`, `KW`, `PAD`.
private let dcnv2ForwardSource = """
    uint elem = thread_position_in_grid.x;

    int B    = input_shape[0];
    int H    = input_shape[1];
    int W    = input_shape[2];
    int Cin  = input_shape[3];
    int Cout = weight_shape[0];

    int total = B * H * W * Cout;
    if ((int)elem >= total) return;

    int co =  (int)elem        % Cout;
    int wo = ((int)elem / Cout) % W;
    int ho = ((int)elem / (Cout * W)) % H;
    int b  =  (int)elem / (Cout * W * H);

    int top_y = ho - PAD;
    int top_x = wo - PAD;

    int offsetPxStride = 2 * KH * KW;
    int maskPxStride   =     KH * KW;
    int offsetBase = ((b * H + ho) * W + wo) * offsetPxStride;
    int maskBase   = ((b * H + ho) * W + wo) * maskPxStride;

    float acc = 0.0;

    for (int ky = 0; ky < KH; ++ky) {
        for (int kx = 0; kx < KW; ++kx) {
            int kidx = ky * KW + kx;
            float dy = (float) offset[offsetBase + 2 * kidx + 0];
            float dx = (float) offset[offsetBase + 2 * kidx + 1];
            float m  = (float) mask  [maskBase   +     kidx    ];

            float sy = float(top_y + ky) + dy;
            float sx = float(top_x + kx) + dx;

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

            bool inY0 = (y0 >= 0 && y0 < H);
            bool inY1 = (y1 >= 0 && y1 < H);
            bool inX0 = (x0 >= 0 && x0 < W);
            bool inX1 = (x1 >= 0 && x1 < W);

            int rowStride = W * Cin;
            int batchStride = H * rowStride;
            int row00 = b * batchStride + y0 * rowStride + x0 * Cin;
            int row01 = b * batchStride + y0 * rowStride + x1 * Cin;
            int row10 = b * batchStride + y1 * rowStride + x0 * Cin;
            int row11 = b * batchStride + y1 * rowStride + x1 * Cin;

            int wBase = ((co * KH + ky) * KW + kx) * Cin;

            float local_acc = 0.0;
            for (int ci = 0; ci < Cin; ++ci) {
                float s = 0.0;
                if (inY0 && inX0) s += c00 * (float) input[row00 + ci];
                if (inY0 && inX1) s += c01 * (float) input[row01 + ci];
                if (inY1 && inX0) s += c10 * (float) input[row10 + ci];
                if (inY1 && inX1) s += c11 * (float) input[row11 + ci];
                local_acc += s * (float) weight[wBase + ci];
            }
            acc += local_acc * m;
        }
    }

    output[elem] = acc;
    """

/// Compiled kernel reference (lazily). MLXFast handles caching of the
/// per-template-arg specialisations internally.
nonisolated(unsafe) private let dcnv2ForwardKernel: MLXFast.MLXFastKernel = {
    MLXFast.metalKernel(
        name: "dcnv2_forward",
        inputNames: ["input", "offset", "mask", "weight"],
        outputNames: ["output"],
        source: dcnv2ForwardSource
    )
}()

/// Forward modulated-deformable-conv. Inputs are NHWC float arrays.
///
/// - Parameters:
///   - input:    `(B, H, W, Cin)`
///   - offset:   `(B, H, W, 2 * kH * kW)`
///   - mask:     `(B, H, W,     kH * kW)`  — already `2 * sigmoid(modulator)`
///   - weight:   `(Cout, kH, kW, Cin)`
///   - kernelSize: `(kH, kW)`
///   - padding:  symmetric padding applied around the spatial dims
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
    let Cout = weight.dim(0)
    let total = B * H * W * Cout

    // Cap thread group at 256, the typical max for compute kernels.
    let threadsPerGroup = min(256, total)
    let gridSize = ((total + threadsPerGroup - 1) / threadsPerGroup) * threadsPerGroup

    let outs = dcnv2ForwardKernel(
        [input, offset, mask, weight],
        template: [
            ("KH", kernelSize.0),
            ("KW", kernelSize.1),
            ("PAD", padding),
        ],
        grid: (gridSize, 1, 1),
        threadGroup: (threadsPerGroup, 1, 1),
        outputShapes: [[B, H, W, Cout]],
        outputDTypes: [input.dtype]
    )
    return outs[0]
}

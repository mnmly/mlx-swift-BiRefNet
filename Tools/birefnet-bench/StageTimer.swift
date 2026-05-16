// Stage timer: runs one inference but with explicit eval()/wallclock around
// the encoder vs decoder, plus a counter of how many times the DCN kernel
// fires. Used to localise the perf gate failure.
//
// Invoked via `birefnet-bench --stages` (off by default to keep the regular
// bench output clean).

import CoreGraphics
import Foundation
import MLX
import MLXBiRefNet

enum StageTimer {
    static func run(pipeline: BiRefNetPipeline, image: CGImage, iters: Int) {
        let input = pipeline.preprocess(image)
        eval(input)

        // Warmup.
        _ = pipeline.predict(input)
        eval([])

        var encoderTimes: [Double] = []
        var decoderTimes: [Double] = []
        var totalTimes: [Double] = []

        // We can't directly intercept "encoder vs decoder" without surgery on
        // BiRefNet, so we approximate: forwardEnc + squeeze isn't directly
        // exposed. As a proxy, do two timed runs: full forward (model(x))
        // vs encoder-only (which we approximate by running bb(x) directly).

        let model = pipeline.model
        for _ in 0..<iters {
            // 1) Encoder only — backbone called twice (mul_scl_ipt='cat')
            //    plus context concatenation. Approximated by running bb(x)
            //    + bb(half-res) which is the dominant work in forwardEnc.
            let s1 = CFAbsoluteTimeGetCurrent()
            let full = model.bb(input)
            let halfInput = bilinearResize(input, input.dim(1) / 2, input.dim(2) / 2)
            let half = model.bb(halfInput)
            eval(full + half)
            let t1 = CFAbsoluteTimeGetCurrent() - s1
            encoderTimes.append(t1)

            // 2) Full forward.
            let s2 = CFAbsoluteTimeGetCurrent()
            let out = model(input)
            eval(out)
            let t2 = CFAbsoluteTimeGetCurrent() - s2
            totalTimes.append(t2)

            // 3) Decoder = total − encoder (rough).
            decoderTimes.append(t2 - t1)
        }

        func stats(_ xs: [Double]) -> String {
            let mean = xs.reduce(0, +) / Double(xs.count)
            let sorted = xs.sorted()
            let med = sorted[sorted.count / 2]
            return String(format: "mean=%.4f  median=%.4f  min=%.4f  max=%.4f",
                          mean, med, sorted.first ?? 0, sorted.last ?? 0)
        }
        print("--- stage timings (\(iters) iters, fp\(pipeline.dtype == .float16 ? "16" : "32")) ---")
        print("encoder (bb×2):    \(stats(encoderTimes))")
        print("decoder (rest):    \(stats(decoderTimes))")
        print("total forward:     \(stats(totalTimes))")

        // Micro-benches at the dominant DCN shape to figure out where the
        // decoder fp16 speedup is being lost.
        microBenchDCNShape(dtype: pipeline.dtype, iters: iters)
    }

    /// One bilinear-gather + matmul + Conv2d-equivalent at the
    /// `decoder_block1` shape (the worst case: H=W=256, Cin=64, K·Cin=3136,
    /// Cout=256). Lets us decompose whether the fp16-without-speedup is
    /// matmul, conv, or BN.
    static func microBenchDCNShape(dtype: DType, iters: Int) {
        let H = 256, W = 256, Cin = 64, Cout = 256
        let K = 49

        let gathered = MLXArray.zeros([1, H, W, K * Cin], dtype: dtype)
        let weight = MLXArray.zeros([K * Cin, Cout], dtype: dtype)
        let convX = MLXArray.zeros([1, H, W, Cin], dtype: dtype)
        let convW = MLXArray.zeros([Cout, 3, 3, Cin], dtype: dtype)

        // Warmup
        for _ in 0..<2 {
            let m = gathered.matmul(weight)
            eval(m)
        }
        for _ in 0..<2 {
            let c = conv2d(convX, convW, padding: 1)
            eval(c)
        }

        var matmulTimes: [Double] = []
        for _ in 0..<iters {
            let s = CFAbsoluteTimeGetCurrent()
            let m = gathered.matmul(weight)
            eval(m)
            matmulTimes.append(CFAbsoluteTimeGetCurrent() - s)
        }

        var conv3x3Times: [Double] = []
        for _ in 0..<iters {
            let s = CFAbsoluteTimeGetCurrent()
            let c = conv2d(convX, convW, padding: 1)
            eval(c)
            conv3x3Times.append(CFAbsoluteTimeGetCurrent() - s)
        }

        func mean(_ xs: [Double]) -> Double { xs.reduce(0, +) / Double(xs.count) }
        let mm = mean(matmulTimes) * 1000
        let cc = mean(conv3x3Times) * 1000
        let dstr = (dtype == .float16) ? "fp16" : "fp32"
        print("--- micro-bench at decoder_block1 shape, \(dstr) ---")
        print("matmul (65536,3136) × (3136,256):  mean=\(String(format: "%.2f", mm)) ms")
        print("conv2d 3x3 (1,256,256,64→256):     mean=\(String(format: "%.2f", cc)) ms")
    }
}

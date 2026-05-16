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
    }
}

// Benchmark mlx-swift BiRefNet inference. Mirrors the protocol in
// `Benchmarks/torch_birefnet_bench.py` so the two reports line up
// 1:1 for a side-by-side comparison.

import ArgumentParser
import CoreGraphics
import Foundation
import MLX
import MLXBiRefNet

@main
struct BiRefNetBench: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "birefnet-bench",
        abstract: "Benchmark mlx-swift BiRefNet inference."
    )

    @Option(name: .long, help: "Path to converted model.safetensors.")
    var weights: String

    @Option(name: .long, help: "Input image path.")
    var input: String

    @Option(name: .long, help: "Weight + activation dtype: float16 or float32.")
    var dtype: String = "float16"

    @Option(name: .long, help: "Inference resolution (square).")
    var size: Int = 1024

    @Option(name: .long, help: "Warmup iterations.")
    var warmup: Int = 2

    @Option(name: .long, help: "Measured iterations.")
    var iterations: Int = 10

    @Flag(name: .long, help: "Include image load + preprocess in measured time.")
    var includeLoad: Bool = false

    @Flag(name: .long, help: "Print per-stage timing breakdown (encoder vs decoder).")
    var stages: Bool = false

    func run() throws {
        let targetDtype: DType = (dtype == "float32") ? .float32 : .float16

        // ── Model load ───────────────────────────────────────────────────
        let loadStart = CFAbsoluteTimeGetCurrent()
        let pipeline = try BiRefNetPipeline.fromPretrained(weights, dtype: targetDtype)
        let loadSeconds = CFAbsoluteTimeGetCurrent() - loadStart

        // ── Preload image (used for inference-only) ──────────────────────
        let imageURL = URL(fileURLWithPath: input)
        guard let preloadedCG = loadCGImage(url: imageURL) else {
            throw ValidationError("Could not load image at \(input)")
        }
        let sourceW = preloadedCG.width
        let sourceH = preloadedCG.height
        let preloadedInput = pipeline.preprocess(preloadedCG)
        eval(preloadedInput)

        // ── run_once closures ────────────────────────────────────────────
        let runOnceInferOnly: () -> Void = {
            let outs = pipeline.predict(preloadedInput)
            eval(Array(outs.values))
        }
        let runOnceWithLoad: () -> Void = {
            guard let cg = loadCGImage(url: imageURL) else { fatalError("load") }
            let input = pipeline.preprocess(cg)
            let outs = pipeline.predict(input)
            eval(Array(outs.values))
        }
        let runOnce = includeLoad ? runOnceWithLoad : runOnceInferOnly

        // ── Warmup ───────────────────────────────────────────────────────
        for _ in 0..<max(0, warmup) {
            runOnce()
        }

        // ── Measure ──────────────────────────────────────────────────────
        var times: [Double] = []
        for _ in 0..<max(1, iterations) {
            let start = CFAbsoluteTimeGetCurrent()
            runOnce()
            times.append(CFAbsoluteTimeGetCurrent() - start)
        }

        // ── Stats ────────────────────────────────────────────────────────
        let mean = times.reduce(0, +) / Double(times.count)
        let sorted = times.sorted()
        let median = sorted[sorted.count / 2]
        let minT = sorted.first ?? 0
        let maxT = sorted.last  ?? 0

        print("backend=mlx-swift")
        print("model=ZhengPeng7/BiRefNet")
        print("dtype=\(dtype)")
        print("input=\(input)")
        print("source_size=\(sourceW)x\(sourceH)")
        print("model_size=\(size)")
        print("include_load=\(includeLoad)")
        print(String(format: "load_s=%.6f", loadSeconds))
        print("warmup=\(warmup)")
        print("iterations=\(times.count)")
        print(String(format: "mean_s=%.6f", mean))
        print(String(format: "median_s=%.6f", median))
        print(String(format: "min_s=%.6f", minT))
        print(String(format: "max_s=%.6f", maxT))

        if stages {
            StageTimer.run(pipeline: pipeline, image: preloadedCG, iters: max(3, iterations))
        }
    }
}

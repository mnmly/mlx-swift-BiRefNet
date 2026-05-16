import Foundation
import ArgumentParser
import MLX
import MLXBiRefNet

struct BiRefNetCLI: ParsableCommand {

    static let configuration = CommandConfiguration(
        commandName: "birefnet-cli",
        abstract: "Run BiRefNet inference on an image and write a mask PNG."
    )

    @Argument(help: "Path to the input image (PNG/JPEG).")
    var input: String

    @Argument(help: "Path to write the output mask (PNG).")
    var output: String

    @Option(name: .long, help: "Path to the converted model.safetensors.")
    var weights: String

    @Option(name: .long, help: "Inference resolution (e.g. 1024 or 2048).")
    var size: Int = 1024

    @Flag(name: .long, help: "Use float16 weights for less memory.")
    var fp16: Bool = false

    @Option(name: .long, help: "If set, also dump the raw model-size mask as a flat float32 binary at this path (size*size floats).")
    var dumpRaw: String?

    func run() throws {
        let url = URL(fileURLWithPath: input)
        guard let image = loadCGImage(url: url) else {
            print("error: failed to load \(input)")
            throw ExitCode.failure
        }

        let model = BiRefNet()
        let dtype: DType = fp16 ? .float16 : .float32
        try model.loadWeights(url: URL(fileURLWithPath: weights), dtype: dtype)
        FileHandle.standardError.write("Loaded weights.\n".data(using: .utf8)!)

        let t0 = Date()
        // We replicate the forward path manually here so we can also dump
        // the raw 1024×1024 sigmoid mask for parity testing against Python.
        let inputArray = try BiRefNet.preprocess(
            image: image, targetW: size, targetH: size, norm: .imageNet)
        var logits = model(inputArray)
        logits = sigmoid(logits)
        eval(logits)
        let elapsed = Date().timeIntervalSince(t0)
        FileHandle.standardError.write(
            "Inference: \(String(format: "%.2f", elapsed))s\n".data(using: .utf8)!)

        if let dumpRaw {
            // (1, size, size, 1) → flat [Float] in row-major order.
            let flat: [Float] = logits.asArray(Float.self)
            try flat.withUnsafeBufferPointer { buf in
                let data = Data(buffer: buf)
                try data.write(to: URL(fileURLWithPath: dumpRaw))
            }
            FileHandle.standardError.write(
                "Dumped raw \(size)x\(size) mask to \(dumpRaw) (\(flat.count) floats)\n"
                    .data(using: .utf8)!)
        }

        let resized = bilinearResize(logits, image.height, image.width)
        eval(resized)
        let mask = try BiRefNet.renderGrayscale(mask: resized)
        try saveCGImage(mask, url: URL(fileURLWithPath: output))
        FileHandle.standardError.write("Wrote \(output)\n".data(using: .utf8)!)
    }
}

BiRefNetCLI.main()

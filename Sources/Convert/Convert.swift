import Foundation
import ArgumentParser
import MLX

/// Converts an official BiRefNet PyTorch safetensors checkpoint into a
/// key-remapped, NHWC-transposed `model.safetensors` consumable by the Swift
/// `BiRefNet` module tree.
///
/// **Input requirement**: a `.safetensors` file. If you only have a
/// `pytorch_model.bin` (pickle), convert it first with this Python one-liner:
///
/// ```bash
/// python3 - <<'PY'
/// import torch, safetensors.torch as st
/// sd = torch.load("pytorch_model.bin", map_location="cpu", weights_only=True)
/// # Some BiRefNet checkpoints prefix every key with "model." or "module." —
/// # strip those before saving:
/// sd = {k.replace("model.", "", 1) if k.startswith("model.") else k: v for k, v in sd.items()}
/// sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}
/// st.save_file(sd, "model.safetensors")
/// PY
/// ```
///
/// Then run:
///
/// ```
/// birefnet-convert model.safetensors birefnet-mlx.safetensors
/// ```
@main
struct ConvertCommand: ParsableCommand {

    static let configuration = CommandConfiguration(
        commandName: "birefnet-convert",
        abstract: "Convert official BiRefNet PyTorch weights to MLX-Swift safetensors."
    )

    @Argument(help: "Path to the input PyTorch safetensors checkpoint.")
    var input: String

    @Argument(help: "Path to write the converted MLX safetensors.")
    var output: String

    @Option(name: .long, help: "Target dtype for the converted weights (float32 or float16).")
    var dtype: String = "float32"

    @Flag(help: "Print every key being processed.")
    var verbose: Bool = false

    mutating func run() throws {
        // The converter is pure file I/O + reshape + cast. Pin to CPU so it
        // can run from a plain `swift build` binary that has no access to
        // mlx-swift's bundled Metal library.
        Device.setDefault(device: .cpu)

        let inURL = URL(fileURLWithPath: input)
        let outURL = URL(fileURLWithPath: output)

        let targetDType: DType
        switch dtype.lowercased() {
        case "float32", "fp32", "f32": targetDType = .float32
        case "float16", "fp16", "f16": targetDType = .float16
        case "bfloat16", "bf16": targetDType = .bfloat16
        default: throw ValidationError("unknown dtype: \(dtype)")
        }

        FileHandle.standardError.write("Loading \(input) …\n".data(using: .utf8)!)
        let raw = try MLX.loadArrays(url: inURL)
        FileHandle.standardError.write("Loaded \(raw.count) tensors.\n".data(using: .utf8)!)

        var converted: [String: MLXArray] = [:]
        converted.reserveCapacity(raw.count)
        var dropped = 0

        for (origKey, tensor) in raw {
            // Strip optional checkpoint prefixes used by HF wrappers.
            var key = origKey
            for prefix in ["model.", "module."] {
                if key.hasPrefix(prefix) { key.removeFirst(prefix.count) }
            }

            // Drop deterministic / PyTorch-only buffers.
            // - `relative_position_index`: recomputed locally from window size.
            // - `num_batches_tracked`: PyTorch BN bookkeeping; MLX `BatchNorm`
            //   doesn't carry it.
            if key.hasSuffix(".relative_position_index")
                || key.hasSuffix(".num_batches_tracked")
            {
                dropped += 1
                if verbose { print("DROP   \(origKey)") }
                continue
            }

            // Decoder.conv_out1 is `nn.Sequential(nn.Conv2d(...))` in Python ⇒
            // keys are `decoder.conv_out1.0.weight` / `.0.bias`. Our Swift port
            // uses a bare `Conv2d` ⇒ remap `.0.` → `.`.
            key = remapConvOut1(key)

            // Conv2d weights live in 4-D tensors. PyTorch stores them as
            // (out, in, kH, kW); MLX wants (out, kH, kW, in). Transpose.
            // BatchNorm `running_var`/`running_mean` and LayerNorm weights are
            // 1-D; window-attention `relative_position_bias_table` is 2-D —
            // none of those touch this branch.
            var value = tensor
            if value.ndim == 4 {
                value = value.transposed(0, 2, 3, 1)
            }

            // Dtype cast (deferred; MLX is lazy).
            if value.dtype != targetDType {
                value = value.asType(targetDType)
            }

            if verbose { print("KEEP   \(origKey)  →  \(key)  shape=\(value.shape)") }
            converted[key] = value
        }

        // Materialise (so safetensors gets concrete data).
        eval(Array(converted.values))

        FileHandle.standardError.write(
            "Writing \(converted.count) tensors (dropped \(dropped)) to \(output) …\n"
                .data(using: .utf8)!
        )
        try MLX.save(arrays: converted, url: outURL)
        FileHandle.standardError.write("Done.\n".data(using: .utf8)!)
    }

    /// `decoder.conv_out1.0.weight` → `decoder.conv_out1.weight`.
    private func remapConvOut1(_ key: String) -> String {
        guard key.contains("conv_out1.0.") else { return key }
        return key.replacingOccurrences(of: "conv_out1.0.", with: "conv_out1.")
    }
}

import XCTest
import CoreGraphics
import ImageIO
import MLX
@testable import MLXBiRefNet

// These tests are env-var-driven (matches ParityFixtureTests). Set
//   BIREFNET_WEIGHTS=/abs/path/to/birefnet-mlx.safetensors
// (prefix with TEST_RUNNER_ when launching via xcodebuild test).

final class WeightLoadingTests: XCTestCase {

    /// Exercises real-weight loading. Skipped automatically if `BIREFNET_WEIGHTS`
    /// (or `TEST_RUNNER_BIREFNET_WEIGHTS` under `xcodebuild test`) isn't set.
    func testLoadConvertedWeights() throws {
        guard let weightsPath = ProcessInfo.processInfo.environment["BIREFNET_WEIGHTS"] else {
            throw XCTSkip("Set BIREFNET_WEIGHTS to enable.")
        }
        let weightsURL = URL(fileURLWithPath: weightsPath)
        let model = BiRefNet()
        try model.loadWeights(url: weightsURL, dtype: .float32, strict: true)
    }

    /// Real end-to-end forward pass against the official checkpoint. We don't
    /// have a pixel-exact Python reference next to us, so we lock in a
    /// distributional invariant: a working BiRefNet on the bundled cat image
    /// produces a sharply bimodal mask — the vast majority of pixels are
    /// either confidently foreground or confidently background, with very few
    /// in the mid-band. A broken port collapses this property.
    func testEndToEndDistributionalParity() throws {
        guard
            let weightsPath = ProcessInfo.processInfo.environment["BIREFNET_WEIGHTS"],
            let imagePath = ProcessInfo.processInfo.environment["BIREFNET_TEST_IMAGE"]
        else {
            throw XCTSkip("Set BIREFNET_WEIGHTS + BIREFNET_TEST_IMAGE to enable.")
        }
        let weightsURL = URL(fileURLWithPath: weightsPath)
        let imageURL = URL(fileURLWithPath: imagePath)

        // Build via the public pipeline API — same path users hit.
        let pipeline = try BiRefNetPipeline.fromPretrained(weightsURL.path, dtype: .float16)
        guard let img = loadCGImage(url: imageURL) else {
            return XCTFail("loadCGImage failed for \(imagePath)")
        }
        let prediction = pipeline(img)
        let mask = try prediction.maskCGImage()

        // Pull bytes out of the CGImage so we can do statistics on it.
        let W = mask.width
        let H = mask.height
        let cs = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(
            data: nil, width: W, height: H,
            bitsPerComponent: 8, bytesPerRow: W,
            space: cs, bitmapInfo: CGImageAlphaInfo.none.rawValue)
        else { return XCTFail("CGContext alloc failed") }
        ctx.draw(mask, in: CGRect(x: 0, y: 0, width: W, height: H))
        guard let data = ctx.data?.assumingMemoryBound(to: UInt8.self) else {
            return XCTFail("ctx.data missing")
        }
        var fg = 0
        var bg = 0
        let total = W * H
        for i in 0..<total {
            let v = data[i]
            if v > 200 { fg += 1 }
            else if v < 50 { bg += 1 }
        }
        let fgFrac = Double(fg) / Double(total)
        let bgFrac = Double(bg) / Double(total)
        let midFrac = 1.0 - fgFrac - bgFrac

        // The cat occupies a sizeable portion of the frame; we expect at
        // least 10% confident foreground and at least 10% confident background.
        // A broken port (e.g., all-zeros or noisy mid-band) would fail one of
        // these.
        XCTAssertGreaterThan(fgFrac, 0.10,
            "fg fraction too low: \(fgFrac) — model likely producing flat output")
        XCTAssertGreaterThan(bgFrac, 0.10,
            "bg fraction too low: \(bgFrac) — model likely producing flat output")
        XCTAssertLessThan(midFrac, 0.30,
            "mid-band too large: \(midFrac) — mask is fuzzy, possible numerical drift")
    }

}

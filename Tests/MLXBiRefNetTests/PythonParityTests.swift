import XCTest
import MLX
@testable import MLXBiRefNet

/// Numerical parity vs the official PyTorch BiRefNet, on a fixed test image.
///
/// To regenerate the Python reference:
///
/// ```
/// source /tmp/birefnet-parity/bin/activate
/// python parity/python_infer.py weights/test.jpg parity/python-out
/// ```
///
/// This dumps `parity/python-out.npy` (1024×1024 float32 sigmoid mask). The
/// test below runs the Swift port on the same input, slices the same
/// 1024×1024 sigmoid mask out of the forward pass, and asserts:
/// - mean abs diff ≤ 1e-2
/// - foreground IoU at threshold 0.5 ≥ 0.98
///
/// The remaining ~0.5% mean drift comes from PIL vs CoreGraphics bilinear
/// resampling, which is *outside* the model and would only be eliminated by
/// porting Pillow's resampler bit-exact (see `MLXDINOv3/ImageProcessor.swift`).
final class PythonParityTests: XCTestCase {

    func testMaskMatchesPythonReference() throws {
        let weightsURL = WeightLoadingTests.weightsURL()
        let imageURL = WeightLoadingTests.repoRoot().appendingPathComponent("weights/test.jpg")
        let pyMaskURL = WeightLoadingTests.repoRoot().appendingPathComponent("parity/python-out.npy")

        for u in [weightsURL, imageURL, pyMaskURL] {
            guard FileManager.default.fileExists(atPath: u.path) else {
                throw XCTSkip("Missing parity fixture: \(u.path)")
            }
        }

        let model = BiRefNet()
        try model.loadWeights(url: weightsURL, dtype: .float32, strict: true)

        guard let cg = loadCGImage(url: imageURL) else {
            return XCTFail("loadCGImage failed")
        }
        let input = try BiRefNet.preprocess(
            image: cg, targetW: 1024, targetH: 1024, norm: .imageNet)
        var logits = model(input)
        logits = sigmoid(logits)
        eval(logits)
        let swiftFlat: [Float] = logits.asArray(Float.self)
        XCTAssertEqual(swiftFlat.count, 1024 * 1024)

        // Load the Python .npy. Minimal parser — just enough to handle the
        // file we shipped (float32, 1024×1024, C-order, version 1.0 or 2.0).
        let pyFlat = try Self.loadNpyFloat32(url: pyMaskURL)
        XCTAssertEqual(pyFlat.count, swiftFlat.count)

        // Compare.
        var sumAbs: Double = 0
        var inter5: Int = 0
        var union5: Int = 0
        for i in 0..<pyFlat.count {
            let d = pyFlat[i] - swiftFlat[i]
            sumAbs += Double(abs(d))
            let pFg = pyFlat[i] > 0.5
            let sFg = swiftFlat[i] > 0.5
            if pFg && sFg { inter5 += 1 }
            if pFg || sFg { union5 += 1 }
        }
        let meanAbs = sumAbs / Double(pyFlat.count)
        let iou = Double(inter5) / Double(max(1, union5))

        print("Python-vs-Swift mean abs diff: \(meanAbs)  IoU@0.5: \(iou)")
        XCTAssertLessThan(meanAbs, 1e-2)
        XCTAssertGreaterThan(iou, 0.98)
    }

    /// Bare-minimum `.npy` v1.0/2.0 reader for a 2-D float32 array.
    private static func loadNpyFloat32(url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        guard data.count > 10 else { throw NSError(domain: "npy", code: 1) }
        // Magic: \x93 N U M P Y, then version (2 bytes), then header length.
        guard data[0] == 0x93 else { throw NSError(domain: "npy", code: 2) }
        let major = data[6]
        let headerLen: Int
        let headerStart: Int
        if major == 1 {
            headerLen = Int(data[8]) | (Int(data[9]) << 8)
            headerStart = 10
        } else if major == 2 {
            headerLen = Int(data[8]) | (Int(data[9]) << 8)
                | (Int(data[10]) << 16) | (Int(data[11]) << 24)
            headerStart = 12
        } else {
            throw NSError(domain: "npy", code: 3, userInfo: [NSLocalizedDescriptionKey: "unsupported npy version \(major)"])
        }
        let header = String(data: data.subdata(in: headerStart..<(headerStart + headerLen)),
                            encoding: .ascii) ?? ""
        guard header.contains("<f4") || header.contains("'|f4'") || header.contains("float32") else {
            throw NSError(domain: "npy", code: 4,
                          userInfo: [NSLocalizedDescriptionKey: "expected float32, header: \(header)"])
        }
        let payloadStart = headerStart + headerLen
        let payload = data.subdata(in: payloadStart..<data.count)
        let count = payload.count / 4
        var out = [Float](repeating: 0, count: count)
        out.withUnsafeMutableBytes { dst in
            payload.copyBytes(to: dst)
        }
        return out
    }
}

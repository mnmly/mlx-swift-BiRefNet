import XCTest
import MLX
@testable import MLXBiRefNet

final class MLXBiRefNetTests: XCTestCase {

    /// Small-resolution shape check on the Swin-T config so the test stays
    /// cheap. 224x224 input at patchSize=4, window=7 → stages produce
    /// (56,56), (28,28), (14,14), (7,7).
    func testSwinTinyShapes() {
        let swin = SwinTransformer(.swinV1T)
        let x = MLXArray.zeros([1, 224, 224, 3], dtype: .float32)
        let outs = swin(x)
        eval(outs)
        XCTAssertEqual(outs.count, 4)
        XCTAssertEqual(outs[0].shape, [1, 56, 56, 96])
        XCTAssertEqual(outs[1].shape, [1, 28, 28, 192])
        XCTAssertEqual(outs[2].shape, [1, 14, 14, 384])
        XCTAssertEqual(outs[3].shape, [1, 7, 7, 768])
    }

    /// End-to-end forward at a small resolution using the Swin-T spec, which
    /// keeps the test fast (~hundreds of MB). We override the backbone via a
    /// shrunk config so the decoder shapes stay valid (multiples of 32 for the
    /// deepest level + multiples of windowSize=7 implicitly handled by padding).
    func testBiRefNetForwardShape() {
        var cfg = BiRefNetConfig.swinLargeDefault
        cfg.backbone = .swinV1T
        // dec_ipt_split requires H,W to be divisible by 2^4 (deepest stage tile).
        // 224 = 7 * 32 ⇒ 32-aligned. Good.
        let model = BiRefNet(config: cfg)
        let x = MLXArray.zeros([1, 224, 224, 3], dtype: .float32)
        let out = model(x)
        eval(out)
        XCTAssertEqual(out.shape, [1, 224, 224, 1])
    }

    func testConfigDefaults() {
        let cfg = BiRefNetConfig.swinLargeDefault
        XCTAssertEqual(cfg.backbone, .swinV1L)
        XCTAssertEqual(cfg.multiScaleInput, .cat)
        XCTAssertEqual(cfg.cxtNum, 3)
        XCTAssertEqual(cfg.lateralChannelsRaw, [1536, 768, 384, 192])
        // mul_scl_ipt='cat' doubles the channel widths
        XCTAssertEqual(cfg.lateralChannels, [3072, 1536, 768, 384])
        // cxt = lateral[1:][::-1][-3:] -> reversed [1536, 768, 384] -> [384, 768, 1536]
        XCTAssertEqual(cfg.contextChannels, [384, 768, 1536])
    }

    func testSwinSpec() {
        let s = SwinSpec.forBackbone(.swinV1L)
        XCTAssertEqual(s.embedDim, 192)
        XCTAssertEqual(s.depths, [2, 2, 18, 2])
        XCTAssertEqual(s.numHeads, [6, 12, 24, 48])
        XCTAssertEqual(s.windowSize, 12)
    }
}

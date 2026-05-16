import Foundation
import CoreGraphics
import ImageIO
import MLX

#if canImport(UIKit)
    import UIKit
    public typealias PlatformImage = UIImage
#elseif canImport(AppKit)
    import AppKit
    public typealias PlatformImage = NSImage
#endif

/// ImageNet normalization used by every BiRefNet training recipe.
public struct ImageNorm: Sendable {
    public let mean: (Float, Float, Float)
    public let std: (Float, Float, Float)
    public static let imageNet = ImageNorm(mean: (0.485, 0.456, 0.406),
                                            std:  (0.229, 0.224, 0.225))
}

public enum BiRefNetPipelineError: Error {
    case invalidImage
    case maskRenderFailed
}

extension BiRefNet {

    /// Run end-to-end segmentation on a `CGImage`.
    ///
    /// - Parameters:
    ///   - image: input image (any size).
    ///   - inputSize: model input resolution (width, height). Defaults to
    ///                `(1024, 1024)`, matching the released checkpoint.
    /// - Returns: a grayscale `CGImage` mask the same size as the input image,
    ///            with foreground = white (255) and background = black (0).
    public func segment(
        _ image: CGImage,
        inputSize: (width: Int, height: Int) = (1024, 1024),
        norm: ImageNorm = .imageNet
    ) throws -> CGImage {
        let inputArray = try Self.preprocess(
            image: image, targetW: inputSize.width, targetH: inputSize.height, norm: norm)

        var logits = self(inputArray)        // (1, H, W, 1)
        logits = sigmoid(logits)             // probabilities [0,1]
        // Resize back to the original image resolution.
        let mask = bilinearResize(logits, image.height, image.width)
        eval(mask)

        return try Self.renderGrayscale(mask: mask)
    }

    /// `image` → NHWC float MLXArray normalised by ImageNet stats.
    public static func preprocess(
        image: CGImage, targetW: Int, targetH: Int, norm: ImageNorm
    ) throws -> MLXArray {
        guard let pixels = resizeToRGBPixels(image: image, width: targetW, height: targetH) else {
            throw BiRefNetPipelineError.invalidImage
        }

        let count = targetW * targetH * 3
        var floats = [Float](repeating: 0, count: count)
        let m = (norm.mean.0, norm.mean.1, norm.mean.2)
        let s = (norm.std.0,  norm.std.1,  norm.std.2)
        let invS = (1.0 / s.0, 1.0 / s.1, 1.0 / s.2)
        let inv255: Float = 1.0 / 255.0

        for i in 0..<(targetW * targetH) {
            let r = Float(pixels[i * 3 + 0]) * inv255
            let g = Float(pixels[i * 3 + 1]) * inv255
            let b = Float(pixels[i * 3 + 2]) * inv255
            floats[i * 3 + 0] = (r - m.0) * invS.0
            floats[i * 3 + 1] = (g - m.1) * invS.1
            floats[i * 3 + 2] = (b - m.2) * invS.2
        }

        return MLXArray(floats, [1, targetH, targetW, 3])
    }

    /// (B=1, H, W, 1) float in [0,1] → grayscale CGImage.
    public static func renderGrayscale(mask: MLXArray) throws -> CGImage {
        precondition(mask.ndim == 4 && mask.dim(0) == 1 && mask.dim(3) == 1)
        let H = mask.dim(1)
        let W = mask.dim(2)
        let floats: [Float] = mask.asArray(Float.self)
        var bytes = [UInt8](repeating: 0, count: W * H)
        for i in 0..<(W * H) {
            let v = floats[i]
            let clamped = v < 0 ? 0 : (v > 1 ? 1 : v)
            bytes[i] = UInt8(clamped * 255.0)
        }
        let cs = CGColorSpaceCreateDeviceGray()
        let bitmapInfo: UInt32 = CGImageAlphaInfo.none.rawValue
        guard let provider = CGDataProvider(data: Data(bytes) as CFData),
              let img = CGImage(
                width: W, height: H,
                bitsPerComponent: 8, bitsPerPixel: 8,
                bytesPerRow: W, space: cs,
                bitmapInfo: CGBitmapInfo(rawValue: bitmapInfo),
                provider: provider, decode: nil, shouldInterpolate: false,
                intent: .defaultIntent)
        else {
            throw BiRefNetPipelineError.maskRenderFailed
        }
        return img
    }

    /// Resize CGImage to the requested `(width, height)` and extract a flat
    /// row-major RGB byte buffer (3 channels, no alpha). Uses CoreGraphics
    /// bilinear (`.high` quality) — close enough to PIL bilinear for natural
    /// images; if you need bit-exact PIL parity, drop in the PIL resampler
    /// from `MLXDINOv3/ImageProcessor.swift`.
    static func resizeToRGBPixels(image: CGImage, width: Int, height: Int) -> [UInt8]? {
        let cs = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue
            | CGImageAlphaInfo.premultipliedLast.rawValue
        guard let ctx = CGContext(
            data: nil, width: width, height: height,
            bitsPerComponent: 8, bytesPerRow: width * 4,
            space: cs, bitmapInfo: bitmapInfo)
        else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        guard let data = ctx.data?.assumingMemoryBound(to: UInt8.self) else { return nil }
        var out = [UInt8](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            out[i * 3 + 0] = data[i * 4 + 0]
            out[i * 3 + 1] = data[i * 4 + 1]
            out[i * 3 + 2] = data[i * 4 + 2]
        }
        return out
    }
}

/// Helpers for loading and saving CGImages without dragging in the full
/// platform image type. Use `loadCGImage(url:)` in CLIs and tests.
public func loadCGImage(url: URL) -> CGImage? {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil)
    else { return nil }
    return img
}

public func saveCGImage(_ image: CGImage, url: URL) throws {
    let type: CFString
    switch url.pathExtension.lowercased() {
    case "png": type = "public.png" as CFString
    case "jpg", "jpeg": type = "public.jpeg" as CFString
    default: type = "public.png" as CFString
    }
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, type, 1, nil) else {
        throw BiRefNetPipelineError.maskRenderFailed
    }
    CGImageDestinationAddImage(dest, image, nil)
    CGImageDestinationFinalize(dest)
}

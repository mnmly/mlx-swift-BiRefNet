//
//  PipelineRunner.swift
//  BiRefNetApp
//
//  Observable state + inference glue. Holds the user's variant / dtype /
//  size / image selections, the loaded BiRefNetPipeline (cached when the
//  variant + dtype hasn't changed), download/convert progress, and the
//  rendered cutout image for the UI.

import Combine
import CoreGraphics
import Foundation
import MLX
import MLXBiRefNet
import SwiftUI

@MainActor
final class PipelineRunner: ObservableObject {

    // MARK: - User-facing state

    @Published var variant: BiRefNetVariant = .default {
        didSet {
            if variant != oldValue {
                inputSize = variant.defaultSize.width
                invalidatePipeline()
            }
        }
    }
    @Published var dtype: DType = .float16 {
        didSet { if dtype != oldValue { invalidatePipeline() } }
    }
    @Published var inputSize: Int = BiRefNetVariant.default.defaultSize.width
    @Published var imageURL: URL?
    /// Eagerly-loaded image bytes. The picker grabs these while it still
    /// holds the security-scoped URL; we decode from memory at inference
    /// time so file-backed CGImages never lazy-load after the scope is gone.
    @Published var pickedImageData: Data?

    // MARK: - Output state

    @Published var originalImage: CGImage?
    @Published var cutoutImage: CGImage?
    @Published var inferenceSeconds: Double?

    // MARK: - Progress state

    @Published var status: String = "Pick a model and an image, then hit Run."
    @Published var progress: Double = 0
    @Published var isRunning: Bool = false

    // MARK: - Private cache

    private var pipeline: BiRefNetPipeline?
    private var loadedVariant: BiRefNetVariant?
    private var loadedDtype: DType?

    private func invalidatePipeline() {
        pipeline = nil
        loadedVariant = nil
        loadedDtype = nil
    }

    // MARK: - Run

    /// Full pipeline: ensure weights → load pipeline → preprocess → infer →
    /// render cutout. Updates `@Published` state along the way.
    func run() async {
        guard !isRunning else { return }
        guard let data = pickedImageData else {
            status = "Select an image first."
            return
        }
        isRunning = true
        defer { isRunning = false }

        do {
            let weightsURL = try await ensureWeights()
            let pipeline = try await loadPipeline(weightsURL: weightsURL)
            try await runInference(pipeline: pipeline, imageData: data)

            status = String(format: "Done in %.2f s.", inferenceSeconds ?? 0)
            progress = 0
        } catch {
            status = "Error: \(error.localizedDescription)"
            progress = 0
        }
    }

    private func ensureWeights() async throws -> URL {
        status = "Resolving weights for \(variant.displayName)…"
        progress = 0
        return try await WeightCache.shared.ensureConverted(
            variant,
            dtype: dtype,
            downloadProgress: { [weak self] frac in
                self?.status = "Downloading \(self?.variant.displayName ?? "")…"
                self?.progress = frac * 0.7
            },
            convertProgress: { [weak self] frac in
                self?.status = "Converting weights…"
                self?.progress = 0.7 + frac * 0.25
            }
        )
    }

    private func loadPipeline(weightsURL: URL) async throws -> BiRefNetPipeline {
        if let pipeline, loadedVariant == variant, loadedDtype == dtype {
            return pipeline
        }
        status = "Loading model…"
        progress = 0.95

        let variantCopy = variant
        let dtypeCopy = dtype
        let sizeCopy = inputSize
        let weightsPath = weightsURL.path
        let pipeline = try await Task.detached(priority: .userInitiated) {
            try BiRefNetPipeline.fromPretrained(
                weightsPath,
                dtype: dtypeCopy,
                config: {
                    var c = variantCopy.config
                    c.inputSize = (sizeCopy, sizeCopy)
                    return c
                }()
            )
        }.value

        self.pipeline = pipeline
        self.loadedVariant = variant
        self.loadedDtype = dtype
        return pipeline
    }

    private func runInference(pipeline: BiRefNetPipeline, imageData: Data) async throws {
        status = "Running inference…"
        progress = 0.98

        // Decode from in-memory Data so the resulting CGImage owns its pixels
        // and never lazy-reads the original file (which the OS may have
        // already revoked our security-scoped access to).
        guard let src = CGImageSourceCreateWithData(imageData as CFData, nil),
              let cgOriginal = CGImageSourceCreateImageAtIndex(
                src, 0,
                [kCGImageSourceShouldCacheImmediately: true] as CFDictionary)
        else {
            throw NSError(domain: "BiRefNetApp", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Failed to decode image."])
        }

        // Show original immediately while we run inference.
        await MainActor.run {
            originalImage = cgOriginal
            cutoutImage = nil
        }

        // Rebuild a fresh pipeline with the user-selected inputSize each
        // call (the cached `pipeline` was created at load time with the
        // catalog default; the user-driven slider lives here).
        let useSize = inputSize
        let cutout = try await Task.detached(priority: .userInitiated) {
            let t0 = Date()
            let pipelineWithSize = BiRefNetPipeline(
                model: pipeline.model,
                dtype: pipeline.dtype,
                inputSize: (useSize, useSize)
            )
            let prediction = pipelineWithSize(cgOriginal)
            let elapsed = Date().timeIntervalSince(t0)
            let cutoutCG = try Self.makeCutout(original: cgOriginal,
                                                prediction: prediction)
            return (cutoutCG, elapsed)
        }.value

        cutoutImage = cutout.0
        inferenceSeconds = cutout.1
    }

    /// Compose the original image with the source-resolution mask as alpha,
    /// returning a pre-multiplied-last RGBA8 `CGImage` with the background
    /// fully transparent.
    nonisolated private static func makeCutout(
        original: CGImage, prediction: BiRefNetPrediction
    ) throws -> CGImage {
        guard let maskArray = prediction.maskAtSource else {
            throw NSError(domain: "BiRefNetApp", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "No mask in prediction."])
        }
        let H = maskArray.dim(1)
        let W = maskArray.dim(2)
        let mask = maskArray.asArray(Float.self)
        precondition(W == original.width && H == original.height)

        // Pull the original RGB bytes (CoreGraphics RGBA8 / sRGB).
        let cs = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue
            | CGImageAlphaInfo.premultipliedLast.rawValue
        guard let ctx = CGContext(
            data: nil, width: W, height: H, bitsPerComponent: 8,
            bytesPerRow: W * 4, space: cs, bitmapInfo: bitmapInfo)
        else {
            throw NSError(domain: "BiRefNetApp", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "CGContext alloc failed."])
        }
        ctx.draw(original, in: CGRect(x: 0, y: 0, width: W, height: H))
        guard let src = ctx.data?.assumingMemoryBound(to: UInt8.self) else {
            throw NSError(domain: "BiRefNetApp", code: 4)
        }

        var out = [UInt8](repeating: 0, count: W * H * 4)
        for i in 0..<(W * H) {
            let aFloat = max(0, min(1, mask[i]))
            let a = UInt8(aFloat * 255)
            let r = src[i * 4 + 0]
            let g = src[i * 4 + 1]
            let b = src[i * 4 + 2]
            // Pre-multiplied alpha (matches premultipliedLast bitmap info).
            out[i * 4 + 0] = UInt8((Float(r) * aFloat).rounded())
            out[i * 4 + 1] = UInt8((Float(g) * aFloat).rounded())
            out[i * 4 + 2] = UInt8((Float(b) * aFloat).rounded())
            out[i * 4 + 3] = a
        }

        guard let provider = CGDataProvider(data: Data(out) as CFData),
              let result = CGImage(
                width: W, height: H,
                bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: W * 4, space: cs,
                bitmapInfo: CGBitmapInfo(rawValue: bitmapInfo),
                provider: provider, decode: nil, shouldInterpolate: false,
                intent: .defaultIntent)
        else {
            throw NSError(domain: "BiRefNetApp", code: 5)
        }
        return result
    }
}

//
//  WeightCache.swift
//  BiRefNetApp
//
//  Local cache for downloaded + converted BiRefNet weights.
//
//  Lives under `~/.cache/huggingface/hub/` (the same root used by Python's
//  `huggingface_hub`) so users who already have BiRefNet checkpoints there
//  don't pay to download them again. Files inside our per-repo folder
//  don't follow HF's full `snapshots/{rev} → blobs/{hash}` symlink layout —
//  we use a flat structure since the demo doesn't need revision tracking.

import Foundation
import MLX
import MLXBiRefNet

public enum WeightCacheError: Error, LocalizedError {
    case httpError(Int)
    case downloadFailed(String)

    public var errorDescription: String? {
        switch self {
        case .httpError(let code): return "HTTP \(code) downloading weights"
        case .downloadFailed(let msg): return "Download failed: \(msg)"
        }
    }
}

public final class WeightCache {

    public static let shared = WeightCache()

    public let hubRoot: URL

    public init() {
        let home = FileManager.default.homeDirectoryForCurrentUser
        self.hubRoot = home
            .appendingPathComponent(".cache", isDirectory: true)
            .appendingPathComponent("huggingface", isDirectory: true)
            .appendingPathComponent("hub", isDirectory: true)
    }

    // MARK: - Paths

    public func variantDirectory(_ variant: BiRefNetVariant) -> URL {
        // HF flattens `org/repo` → `models--{org}--{repo}` for cache keys.
        let slug = "models--" + variant.repoID.replacingOccurrences(of: "/", with: "--")
        return hubRoot.appendingPathComponent(slug, isDirectory: true)
    }

    public func originalSafetensorsURL(_ variant: BiRefNetVariant) -> URL {
        variantDirectory(variant).appendingPathComponent("model.safetensors")
    }

    public func convertedSafetensorsURL(_ variant: BiRefNetVariant, dtype: DType) -> URL {
        let tag: String
        switch dtype {
        case .float16: tag = "fp16"
        case .float32: tag = "fp32"
        case .bfloat16: tag = "bf16"
        default: tag = "f\(String(describing: dtype))"
        }
        return variantDirectory(variant)
            .appendingPathComponent("model-mlx-\(tag).safetensors")
    }

    // MARK: - Operations

    /// Make sure the original PyTorch `model.safetensors` is on disk;
    /// download from HuggingFace if not. Returns the local path.
    public func ensureOriginal(
        _ variant: BiRefNetVariant,
        progress: @MainActor @escaping (Double) -> Void = { _ in }
    ) async throws -> URL {
        let url = originalSafetensorsURL(variant)
        if FileManager.default.fileExists(atPath: url.path) { return url }

        let dir = variantDirectory(variant)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let remote = URL(string:
            "https://huggingface.co/\(variant.repoID)/resolve/main/model.safetensors")!

        try await Self.downloadFile(from: remote, to: url, progress: progress)
        return url
    }

    /// Make sure the MLX-Swift converted `.safetensors` is on disk; convert
    /// from the cached original if not. Returns the local path.
    public func ensureConverted(
        _ variant: BiRefNetVariant,
        dtype: DType,
        downloadProgress: @MainActor @escaping (Double) -> Void = { _ in },
        convertProgress: @MainActor @escaping (Double) -> Void = { _ in }
    ) async throws -> URL {
        let convertedURL = convertedSafetensorsURL(variant, dtype: dtype)
        if FileManager.default.fileExists(atPath: convertedURL.path) {
            return convertedURL
        }

        let originalURL = try await ensureOriginal(variant, progress: downloadProgress)

        // Conversion is CPU-only; runs off the main actor so the UI stays
        // responsive while the 0.2 B-param model reshapes + writes.
        try await Task.detached(priority: .userInitiated) {
            _ = try BiRefNetWeights.convert(
                inputURL: originalURL,
                outputURL: convertedURL,
                dtype: dtype,
                progress: { p in
                    Task { @MainActor in convertProgress(p) }
                }
            )
        }.value

        return convertedURL
    }

    // MARK: - HTTP downloader

    /// Stream a file from `remote` to `local`, reporting fractional progress.
    private static func downloadFile(
        from remote: URL,
        to local: URL,
        progress: @MainActor @escaping (Double) -> Void
    ) async throws {
        let (asyncBytes, response) = try await URLSession.shared.bytes(from: remote)
        guard let http = response as? HTTPURLResponse,
              (200..<300).contains(http.statusCode)
        else {
            throw WeightCacheError.httpError((response as? HTTPURLResponse)?.statusCode ?? -1)
        }
        let total = http.expectedContentLength
        let tmp = local.appendingPathExtension("part")
        FileManager.default.createFile(atPath: tmp.path, contents: nil)
        let handle = try FileHandle(forWritingTo: tmp)
        defer { try? handle.close() }

        var written: Int64 = 0
        var buffer = Data()
        buffer.reserveCapacity(1 << 20)
        var lastReport = Date(timeIntervalSince1970: 0)

        for try await byte in asyncBytes {
            buffer.append(byte)
            if buffer.count >= 1 << 20 {
                try handle.write(contentsOf: buffer)
                written += Int64(buffer.count)
                buffer.removeAll(keepingCapacity: true)
                let now = Date()
                if total > 0 && now.timeIntervalSince(lastReport) > 0.05 {
                    let frac = min(1.0, Double(written) / Double(total))
                    await MainActor.run { progress(frac) }
                    lastReport = now
                }
            }
        }
        if !buffer.isEmpty {
            try handle.write(contentsOf: buffer)
            written += Int64(buffer.count)
        }
        try handle.close()

        // Atomic rename so a half-written file never wins.
        if FileManager.default.fileExists(atPath: local.path) {
            try FileManager.default.removeItem(at: local)
        }
        try FileManager.default.moveItem(at: tmp, to: local)
        await MainActor.run { progress(1.0) }
    }
}

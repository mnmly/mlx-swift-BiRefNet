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
    case missingExpectedFile

    public var errorDescription: String? {
        switch self {
        case .httpError(let code): return "HTTP \(code) downloading weights"
        case .downloadFailed(let msg): return "Download failed: \(msg)"
        case .missingExpectedFile: return "Downloaded file went missing before move"
        }
    }
}

public final class WeightCache {

    public static let shared = WeightCache()

    public let hubRoot: URL

    public init() {
        #if os(macOS)
        let base = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache", isDirectory: true)
        #else
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first!
        #endif
        self.hubRoot = base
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
    ///
    /// Uses `URLSessionDownloadTask` with a delegate. The naive approach of
    /// iterating `URLSession.AsyncBytes` byte-by-byte (`for try await byte
    /// in asyncBytes`) is unusably slow for ≥100 MB files because every
    /// iteration is an async-await context switch — millions of them per
    /// second of wall clock, no real throughput, no bytes written to disk
    /// in any reasonable time.
    private static func downloadFile(
        from remote: URL,
        to local: URL,
        progress: @MainActor @escaping (Double) -> Void
    ) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            let delegate = DownloadDelegate(
                destination: local,
                progress: progress,
                continuation: continuation
            )
            // The delegate is retained by the session; the session is
            // retained by the running download task. We keep no extra
            // reference here.
            let config = URLSessionConfiguration.default
            config.allowsExpensiveNetworkAccess = true
            config.waitsForConnectivity = true
            let session = URLSession(configuration: config,
                                     delegate: delegate,
                                     delegateQueue: nil)
            let request = URLRequest(url: remote)
            session.downloadTask(with: request).resume()
        }
    }
}

// MARK: - URLSession download delegate

private final class DownloadDelegate: NSObject, URLSessionDownloadDelegate {

    let destination: URL
    let progress: @MainActor (Double) -> Void
    private var continuation: CheckedContinuation<Void, Error>?
    private var hasResumed = false

    init(
        destination: URL,
        progress: @MainActor @escaping (Double) -> Void,
        continuation: CheckedContinuation<Void, Error>
    ) {
        self.destination = destination
        self.progress = progress
        self.continuation = continuation
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        guard totalBytesExpectedToWrite > 0 else { return }
        let frac = max(0, min(1, Double(totalBytesWritten) / Double(totalBytesExpectedToWrite)))
        Task { @MainActor in self.progress(frac) }
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        // `location` is a temp file the system will delete once this
        // delegate method returns. Move it to its final home synchronously.
        do {
            if FileManager.default.fileExists(atPath: destination.path) {
                try FileManager.default.removeItem(at: destination)
            }
            try FileManager.default.moveItem(at: location, to: destination)
            Task { @MainActor in self.progress(1.0) }
            resume(throwing: nil)
        } catch {
            resume(throwing: error)
        }
        session.finishTasksAndInvalidate()
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        // Successful downloads also pass through `didCompleteWithError` with
        // error == nil, but we've already resumed in `didFinishDownloadingTo`.
        // If we get an error here (e.g. transport failure, HTTP 4xx/5xx with
        // no body), we need to resume.
        if let error {
            resume(throwing: error)
            session.invalidateAndCancel()
            return
        }
        // Reject non-2xx responses (HF returns 404 / 403 / 5xx as the final
        // status without a body so the download task "succeeds" with an
        // empty file otherwise).
        if let http = task.response as? HTTPURLResponse,
           !(200..<300).contains(http.statusCode) {
            resume(throwing: WeightCacheError.httpError(http.statusCode))
            // Clean up the empty destination file we may have created.
            try? FileManager.default.removeItem(at: destination)
            session.invalidateAndCancel()
        }
    }

    private func resume(throwing error: Error?) {
        guard !hasResumed else { return }
        hasResumed = true
        if let error {
            continuation?.resume(throwing: error)
        } else {
            continuation?.resume(returning: ())
        }
        continuation = nil
    }
}

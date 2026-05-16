//
//  ModelCatalog.swift
//  BiRefNetApp
//
//  Catalog of every publicly released BiRefNet checkpoint on HuggingFace.
//  Full collection: https://huggingface.co/collections/ZhengPeng7/birefnet
//
//  All variants share the same BiRefNet architecture (Swin backbone + ASPP-
//  Deformable decoder). The only structural difference is the backbone:
//  `_lite` uses Swin-T (~28 M params); everything else uses Swin-L
//  (~197 M). Input resolution + use case differ per variant — encoded in
//  `defaultSize` and `note` for the UI.

import Foundation
import MLXBiRefNet

public struct BiRefNetVariant: Identifiable, Hashable, Sendable {
    public var id: String { repoID }
    public let repoID: String
    public let displayName: String
    public let backbone: BiRefNetConfig.Backbone
    public let defaultSize: (width: Int, height: Int)
    public let note: String

    public static func == (lhs: BiRefNetVariant, rhs: BiRefNetVariant) -> Bool {
        lhs.repoID == rhs.repoID
    }
    public func hash(into hasher: inout Hasher) { hasher.combine(repoID) }

    /// Best-guess `BiRefNetConfig` for this variant. `BiRefNet` is
    /// configurable; the repo's defaults map cleanly to the catalog's
    /// backbone + size choices for the standard variants. If a checkpoint
    /// declines to load with `verify: [.noUnusedKeys]`, the pipeline
    /// surfaces the error to the UI rather than silently mis-loading.
    public var config: BiRefNetConfig {
        var cfg = BiRefNetConfig.swinLargeDefault
        cfg.backbone = backbone
        cfg.inputSize = defaultSize
        return cfg
    }
}

public extension BiRefNetVariant {
    /// Every public BiRefNet checkpoint at time of writing. Ordered "what
    /// you probably want first" — flagship general-purpose model up top,
    /// specialty + legacy variants further down.
    static let all: [BiRefNetVariant] = [
        // Flagship general-purpose
        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet",
            displayName: "BiRefNet (DIS5K, general)",
            backbone: .swinV1L,
            defaultSize: (1024, 1024),
            note: "Flagship general-purpose dichotomous segmentation (~0.2 B params)."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet_HR",
            displayName: "BiRefNet_HR (2048)",
            backbone: .swinV1L,
            defaultSize: (2048, 2048),
            note: "High-resolution variant; recommended input is 2048×2048."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet_dynamic",
            displayName: "BiRefNet_dynamic",
            backbone: .swinV1L,
            defaultSize: (1024, 1024),
            note: "Dynamic-resolution variant trained on a range of input sizes."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet_512x512",
            displayName: "BiRefNet (512)",
            backbone: .swinV1L,
            defaultSize: (512, 512),
            note: "Compact 512×512 inference resolution."),

        // Task-specific
        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet-portrait",
            displayName: "BiRefNet-portrait",
            backbone: .swinV1L,
            defaultSize: (1024, 1024),
            note: "Fine-tuned for portrait foreground extraction."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet-matting",
            displayName: "BiRefNet-matting",
            backbone: .swinV1L,
            defaultSize: (1024, 1024),
            note: "Outputs smooth alpha mattes (suitable for background removal)."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet_HR-matting",
            displayName: "BiRefNet_HR-matting (2048)",
            backbone: .swinV1L,
            defaultSize: (2048, 2048),
            note: "High-resolution alpha matting."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet_dynamic-matting",
            displayName: "BiRefNet_dynamic-matting",
            backbone: .swinV1L,
            defaultSize: (1024, 1024),
            note: "Dynamic-resolution matting variant."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet-HRSOD",
            displayName: "BiRefNet-HRSOD",
            backbone: .swinV1L,
            defaultSize: (1024, 1024),
            note: "High-resolution salient object detection."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet-DIS5K",
            displayName: "BiRefNet-DIS5K",
            backbone: .swinV1L,
            defaultSize: (1024, 1024),
            note: "Trained on the DIS5K dichotomous segmentation benchmark."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet-COD",
            displayName: "BiRefNet-COD",
            backbone: .swinV1L,
            defaultSize: (1024, 1024),
            note: "Camouflaged object detection."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet-DIS5K-TR_TEs",
            displayName: "BiRefNet-DIS5K-TR_TEs",
            backbone: .swinV1L,
            defaultSize: (1024, 1024),
            note: "DIS5K variant trained on TR+TEs splits."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet-legacy",
            displayName: "BiRefNet-legacy",
            backbone: .swinV1L,
            defaultSize: (1024, 1024),
            note: "Earlier checkpoint kept for reproducibility."),

        // Lite (Swin-T backbone)
        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet_lite",
            displayName: "BiRefNet_lite (Swin-T)",
            backbone: .swinV1T,
            defaultSize: (1024, 1024),
            note: "Compact Swin-T backbone (~44 M params), faster on-device."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet_lite-2K",
            displayName: "BiRefNet_lite-2K (Swin-T)",
            backbone: .swinV1T,
            defaultSize: (2048, 2048),
            note: "Swin-T lite trained for 2K inputs."),

        BiRefNetVariant(
            repoID: "ZhengPeng7/BiRefNet_lite-matting",
            displayName: "BiRefNet_lite-matting (Swin-T)",
            backbone: .swinV1T,
            defaultSize: (1024, 1024),
            note: "Swin-T lite alpha-matting variant."),
    ]

    static let `default`: BiRefNetVariant = all.first!
}

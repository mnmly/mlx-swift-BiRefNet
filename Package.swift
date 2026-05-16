// swift-tools-version: 5.9
import PackageDescription

let mlxDeps: [Target.Dependency] = [
    .product(name: "MLX", package: "mlx-swift"),
    .product(name: "MLXNN", package: "mlx-swift"),
    .product(name: "MLXFast", package: "mlx-swift"),
    .product(name: "MLXRandom", package: "mlx-swift"),
]

let package = Package(
    name: "mlx-swift-BiRefNet",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(name: "MLXBiRefNet", targets: ["MLXBiRefNet"]),
        .executable(name: "birefnet-convert", targets: ["Convert"]),
        .executable(name: "birefnet-cli", targets: ["BiRefNetCLI"]),
        .executable(name: "birefnet-bench", targets: ["BiRefNetBench"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", from: "0.31.3"),
        .package(url: "https://github.com/apple/swift-argument-parser.git", from: "1.3.0"),
        .package(url: "https://github.com/swiftlang/swift-docc-plugin", from: "1.4.3"),
    ],
    targets: [
        .target(
            name: "MLXBiRefNet",
            dependencies: mlxDeps,
            path: "Sources/MLXBiRefNet"
        ),
        .executableTarget(
            name: "Convert",
            dependencies: mlxDeps + [
                "MLXBiRefNet",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "Sources/Convert"
        ),
        .executableTarget(
            name: "BiRefNetCLI",
            dependencies: [
                "MLXBiRefNet",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "Sources/BiRefNetCLI"
        ),
        .executableTarget(
            name: "BiRefNetBench",
            dependencies: [
                "MLXBiRefNet",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "Tools/birefnet-bench"
        ),
        .testTarget(
            name: "MLXBiRefNetTests",
            dependencies: ["MLXBiRefNet"],
            path: "Tests/MLXBiRefNetTests"
        ),
    ]
)

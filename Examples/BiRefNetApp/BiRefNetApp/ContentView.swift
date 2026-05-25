//
//  ContentView.swift
//  BiRefNetApp
//
//  Main SwiftUI window. Left column: controls (variant dropdown, image
//  picker, dtype, size, Run). Right column: image comparison with a
//  draggable slider revealing the cutout over the original.

import CoreGraphics
import ImageIO
import MLX
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var runner = PipelineRunner()
    @State private var sliderPosition: CGFloat = 0.5
    @State private var showImporter = false

    var body: some View {
        platformSplit
            .fileImporter(
                isPresented: $showImporter,
                allowedContentTypes: [.image, .png, .jpeg, .heic, .tiff, .webP],
                allowsMultipleSelection: false
            ) { result in
                handlePickResult(result)
            }
    }

    @ViewBuilder
    private var platformSplit: some View {
        #if os(macOS)
        HSplitView {
            controls
                .frame(minWidth: 320, idealWidth: 360, maxWidth: 420)
                .padding()
            output
                .frame(minWidth: 480, idealWidth: 720)
                .padding()
        }
        .frame(minWidth: 880, minHeight: 560)
        #else
        // On iPhone/iPad, stack vertically so controls + output both fit the
        // narrow screen. ScrollView wraps the whole thing so the keyboard
        // and tall control stack never clip the output.
        ScrollView {
            VStack(spacing: 12) {
                output
                    .frame(minHeight: 320)
                Divider()
                controls
            }
            .padding()
        }
        #endif
    }

    // MARK: - Controls

    private var controls: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("BiRefNet (MLX-Swift)")
                .font(.title2.bold())
            Text("Pick a model, pick an image, run.")
                .font(.caption)
                .foregroundStyle(.secondary)

            GroupBox("Model") {
                VStack(alignment: .leading, spacing: 8) {
                    Picker("Variant", selection: $runner.variant) {
                        ForEach(BiRefNetVariant.all) { v in
                            Text(v.displayName).tag(v)
                        }
                    }
                    .labelsHidden()
                    Text(runner.variant.note)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Text("Repo: \(runner.variant.repoID)")
                        .font(.system(.caption, design: .monospaced))
                        .foregroundStyle(.tertiary)
                        .textSelection(.enabled)
                }
                .padding(.vertical, 4)
            }

            GroupBox("Inference") {
                VStack(alignment: .leading, spacing: 8) {
                    Picker("Precision", selection: $runner.dtype) {
                        Text("float16").tag(DType.float16)
                        Text("float32").tag(DType.float32)
                    }
                    .pickerStyle(.segmented)

                    HStack(spacing: 8) {
                        Text("Resolution")
                        Spacer()
                        Text("\(runner.inputSize) × \(runner.inputSize)")
                            .monospacedDigit()
                            .frame(minWidth: 100, alignment: .trailing)
                        Stepper(
                            "",
                            value: $runner.inputSize,
                            in: 256...3072,
                            step: 64
                        )
                        .labelsHidden()
                        .fixedSize()
                    }

                    Text("Default for this variant: \(runner.variant.defaultSize.width)")
                        .font(.caption)
                        .foregroundStyle(.tertiary)
                }
                .padding(.vertical, 4)
            }

            GroupBox("Image") {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(runner.imageURL?.lastPathComponent ?? "No image selected")
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .foregroundStyle(runner.imageURL == nil ? .secondary : .primary)
                        Spacer()
                        Button("Choose…") { showImporter = true }
                    }
                }
                .padding(.vertical, 4)
            }

            Button(action: { Task { await runner.run() } }) {
                HStack {
                    if runner.isRunning {
                        ProgressView().controlSize(.small)
                    }
                    Text(runner.isRunning ? "Running…" : "Run")
                        .frame(maxWidth: .infinity)
                }
                .padding(.vertical, 4)
            }
            .keyboardShortcut(.defaultAction)
            .disabled(runner.imageURL == nil || runner.isRunning)
            .buttonStyle(.borderedProminent)

            VStack(alignment: .leading, spacing: 4) {
                Text(runner.status).font(.caption)
                if runner.isRunning {
                    ProgressView(value: runner.progress).progressViewStyle(.linear)
                }
                if let t = runner.inferenceSeconds, !runner.isRunning {
                    Text(String(format: "Last inference: %.2f s", t))
                        .font(.caption)
                        .foregroundStyle(.tertiary)
                }
            }

            Spacer()
        }
    }

    // MARK: - Output

    private var output: some View {
        Group {
            if let original = runner.originalImage,
               let cutout = runner.cutoutImage {
                ComparisonSliderView(
                    original: original,
                    cutout: cutout,
                    position: $sliderPosition
                )
            } else if let original = runner.originalImage {
                Image(decorative: original, scale: 1)
                    .resizable()
                    .scaledToFit()
                    .background(checkerboard)
            } else {
                ContentUnavailableView(
                    "Pick an image",
                    systemImage: "photo.on.rectangle.angled",
                    description: Text("Selected images appear here.")
                )
            }
        }
    }

    private var checkerboard: some View {
        Canvas { context, size in
            let tile: CGFloat = 16
            for y in stride(from: 0, to: size.height, by: tile) {
                for x in stride(from: 0, to: size.width, by: tile) {
                    let dark = Int((x + y) / tile) % 2 == 0
                    context.fill(
                        Path(CGRect(x: x, y: y, width: tile, height: tile)),
                        with: .color(dark ? .gray.opacity(0.18) : .gray.opacity(0.08))
                    )
                }
            }
        }
    }

    // MARK: - File picker

    private func handlePickResult(_ result: Result<[URL], Error>) {
        guard case let .success(urls) = result, let url = urls.first else { return }
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }
        // Read the bytes eagerly while we hold the security scope. CGImage
        // backed by a file URL lazy-loads pixels and will fail later if the
        // scope is gone; decoding from in-memory Data sidesteps that entirely.
        guard let data = try? Data(contentsOf: url) else { return }
        runner.imageURL = url
        runner.pickedImageData = data
        if let src = CGImageSourceCreateWithData(data as CFData, nil),
           let img = CGImageSourceCreateImageAtIndex(src, 0,
                        [kCGImageSourceShouldCacheImmediately: true] as CFDictionary) {
            runner.originalImage = img
            runner.cutoutImage = nil
        }
    }
}

// MARK: - Comparison slider view

/// Before/after slider: shows the original image on the left of the slider
/// and the subject-cutout (over a checkerboard) on the right. Drag the
/// handle to scrub. macOS-specific: the gesture lives on a transparent
/// overlay `Rectangle` at the top of the ZStack so the hit-test doesn't
/// get swallowed by the scaled-to-fit Images underneath.
struct ComparisonSliderView: View {
    let original: CGImage
    let cutout: CGImage
    @Binding var position: CGFloat   // 0…1 across width

    var body: some View {
        GeometryReader { geo in
            let w = max(1, geo.size.width)
            let h = max(1, geo.size.height)
            let sliderX = max(0, min(w, position * w))

            ZStack(alignment: .topLeading) {
                // 1. Checkerboard backdrop (visible wherever the cutout is
                //    transparent or the original is hidden).
                checkerboard
                    .frame(width: w, height: h)

                // 2. ORIGINAL — visible on the LEFT of the slider only.
                Image(decorative: original, scale: 1)
                    .resizable()
                    .scaledToFit()
                    .frame(width: w, height: h)
                    .mask(alignment: .leading) {
                        Rectangle()
                            .frame(width: sliderX, height: h)
                    }

                // 3. CUTOUT — visible on the RIGHT of the slider only. The
                //    cutout has alpha; transparent pixels reveal the
                //    checkerboard underneath so the user sees the actual
                //    background-removal result.
                Image(decorative: cutout, scale: 1)
                    .resizable()
                    .scaledToFit()
                    .frame(width: w, height: h)
                    .mask(alignment: .trailing) {
                        Rectangle()
                            .frame(width: w - sliderX, height: h)
                    }

                // 4. Divider line + drag handle.
                Rectangle()
                    .fill(Color.white)
                    .frame(width: 2, height: h)
                    .position(x: sliderX, y: h / 2)
                    .allowsHitTesting(false)

                Circle()
                    .fill(Color.white)
                    .frame(width: 28, height: 28)
                    .overlay(
                        Circle().stroke(Color.black.opacity(0.3), lineWidth: 1)
                    )
                    .overlay(
                        HStack(spacing: 2) {
                            Image(systemName: "chevron.left")
                            Image(systemName: "chevron.right")
                        }
                        .font(.caption2.bold())
                        .foregroundStyle(.gray)
                    )
                    .position(x: sliderX, y: h / 2)
                    .allowsHitTesting(false)

                // 5. Transparent hit-test overlay carrying the drag gesture.
                //    Lives on top of everything else so the gesture wins
                //    over the Images' default hit testing.
                Rectangle()
                    .fill(Color.clear)
                    .contentShape(Rectangle())
                    .frame(width: w, height: h)
                    .gesture(
                        DragGesture(minimumDistance: 0, coordinateSpace: .local)
                            .onChanged { value in
                                position = max(0, min(1, value.location.x / w))
                            }
                    )
            }
        }
    }

    private var checkerboard: some View {
        Canvas { context, size in
            let tile: CGFloat = 16
            for y in stride(from: 0, to: size.height, by: tile) {
                for x in stride(from: 0, to: size.width, by: tile) {
                    let dark = Int((x + y) / tile) % 2 == 0
                    context.fill(
                        Path(CGRect(x: x, y: y, width: tile, height: tile)),
                        with: .color(dark ? .gray.opacity(0.18) : .gray.opacity(0.08))
                    )
                }
            }
        }
    }
}

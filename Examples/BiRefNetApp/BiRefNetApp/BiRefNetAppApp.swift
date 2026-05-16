//
//  BiRefNetAppApp.swift
//  BiRefNetApp
//
//  SwiftUI entry point for the BiRefNet (MLX-Swift) demo. macOS only — the
//  BiRefNet pipeline ships with MLX's Metal backend; running it on iOS
//  would need an iOS target with PhotosUI integration, which we skip here.

import SwiftUI

@main
struct BiRefNetAppApp: App {
    var body: some Scene {
        WindowGroup("BiRefNet (MLX-Swift)") {
            ContentView()
        }
        .windowResizability(.contentSize)
    }
}

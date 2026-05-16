# BiRefNetApp — SwiftUI demo

Minimal macOS SwiftUI app that exercises the full `MLXBiRefNet` library:

- Picks any of the 16 publicly released `ZhengPeng7/BiRefNet` HuggingFace
  variants from a dropdown.
- Downloads the official `model.safetensors` on first use.
- Converts it inline to NHWC + remapped keys (via the public
  `BiRefNetWeights.convert(...)` API).
- Caches both the original and converted files under
  `~/.cache/huggingface/hub/` so subsequent runs are instant.
- Runs `BiRefNetPipeline` on an image you pick.
- Shows the original vs the subject-cutout in a draggable before/after
  slider.

## One-time setup

The Xcode project ships with App Sandbox enabled. The demo needs
network + arbitrary filesystem access, so wire the bundled
`BiRefNetApp.entitlements` into the build settings:

1. Open `BiRefNetApp.xcodeproj` in Xcode.
2. Select the **BiRefNetApp** target → **Signing & Capabilities**.
3. Either:
    - **Remove the App Sandbox capability** (one click — simplest); or
    - Set **Code Signing Entitlements** to
      `BiRefNetApp/BiRefNetApp.entitlements` (Build Settings tab).

The shipped entitlements file disables sandbox + grants network access;
adjust if you want to keep sandboxing and redirect the cache to the
app's container at `~/Library/Containers/<bundle-id>/Data/.cache/huggingface/`.

## Run

⌘R in Xcode. First-time pick of any variant downloads ~444 MB from
HuggingFace; subsequent picks of the same variant are instant.

## Layout

```
BiRefNetApp/
├── BiRefNetAppApp.swift     # @main App + WindowGroup
├── ContentView.swift        # Left controls / right slider view
├── ModelCatalog.swift       # 16-variant catalog with HF repo IDs
├── PipelineRunner.swift     # @MainActor ObservableObject; download → convert → infer
├── WeightCache.swift        # ~/.cache/huggingface/hub/ + URLSession streaming
└── BiRefNetApp.entitlements # See "One-time setup" above
```

The Xcode project uses synchronized file groups, so files dropped in the
folder are auto-included — no manual `pbxproj` edits needed when you
add or remove sources.

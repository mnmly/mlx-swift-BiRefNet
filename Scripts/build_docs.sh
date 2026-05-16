#!/usr/bin/env bash
# Build a static DocC site for MLXBiRefNet into ./docs (GitHub Pages-ready).
#
# Usage:
#   Scripts/build_docs.sh           # build into ./docs
#   Scripts/build_docs.sh preview   # local preview server (no static export)
#
# Override via env:
#   DOCC_TARGET=MyLib HOSTING_BASE_PATH=MyRepo OUTPUT_DIR=site \
#     Scripts/build_docs.sh
#
# LLM-friendly Markdown export (opt-in):
#   EMIT_MARKDOWN=1 Scripts/build_docs.sh
#       → emits per-symbol .md files under $OUTPUT_DIR/data/.
#
#   EMIT_LLMS_TXT=1 Scripts/build_docs.sh
#       → also concatenates them into $OUTPUT_DIR/llms.txt, an
#         llms.txt-style single-file index agents can grep.
set -euo pipefail

cd "$(dirname "$0")/.."

TARGET="${DOCC_TARGET:-MLXBiRefNet}"
HOSTING_BASE_PATH="${HOSTING_BASE_PATH:-mlx-swift-BiRefNet}"
OUTPUT_DIR="${OUTPUT_DIR:-docs}"

if [[ "${1:-}" == "preview" ]]; then
    exec swift package --disable-sandbox \
        preview-documentation --target "$TARGET"
fi

rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

EXTRA_FLAGS=()
if [[ "${EMIT_MARKDOWN:-0}" == "1" || "${EMIT_LLMS_TXT:-0}" == "1" ]]; then
    EXTRA_FLAGS+=(--enable-experimental-markdown-output)
fi

swift package --allow-writing-to-directory "$OUTPUT_DIR" \
    generate-documentation --target "$TARGET" \
    --disable-indexing \
    --transform-for-static-hosting \
    --hosting-base-path "$HOSTING_BASE_PATH" \
    --output-path "$OUTPUT_DIR" \
    "${EXTRA_FLAGS[@]}"

if [[ "${EMIT_LLMS_TXT:-0}" == "1" ]]; then
    LLMS="$OUTPUT_DIR/llms.txt"
    {
        echo "# $TARGET — DocC export for LLM consumption"
        echo
        echo "Generated $(date -u +%FT%TZ) from swift-docc."
        echo
        find "$OUTPUT_DIR/data" -name '*.md' -type f 2>/dev/null \
            | sort \
            | while IFS= read -r f; do
                rel="${f#$OUTPUT_DIR/}"
                echo
                echo "---"
                echo "## $rel"
                echo
                cat "$f"
            done
    } > "$LLMS"
    echo "Wrote $LLMS ($(wc -l < "$LLMS" | tr -d ' ') lines)."
fi

echo
echo "Docs written to $OUTPUT_DIR/. Open $OUTPUT_DIR/index.html or push to gh-pages."

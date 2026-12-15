#!/bin/bash
set -euo pipefail

# Inspect the actual archives included in each cinterop KLIB.
for target in "$@"; do
    for library in libonnxruntime.a libonnx_kmp.a; do
        archive=("$target"/*/included/"$library")
        [[ $(xcrun lipo -archs "$archive") == arm64 ]] || {
            echo "Expected arm64 only in $archive" >&2
            exit 1
        }
        xcrun otool -l "$archive" | grep -E 'minos 15\.1$' || {
            echo "Expected minimum iOS 15.1 in $archive" >&2
            exit 1
        }
    done
done

#!/bin/bash
set -euo pipefail

archive=$1
sources=$2
output=$3
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Microsoft.ML.OnnxRuntime contains the iOS xcframework as a nested archive.
# Also accept the original onnxruntime-c pod zip via -Ponnx.iosArchivePath.
case "$(shasum -a 256 "$archive" | cut -d' ' -f1)" in
    30df119bd9164eaa187666d93147448fdd4a9a1a3caf83f1505daf7af2d1c5d2)
        unzip -p "$archive" runtimes/ios/native/onnxruntime.xcframework.zip > "$work/runtime.zip"
        archive="$work/runtime.zip"
        ;;
    e6f1670c14406fd9f082bb400ab197a9b0a9646058ca6366e440642e2b54a2ea) ;;
    *) echo "Unexpected ONNX Runtime SHA-256 for $archive" >&2; exit 1 ;;
esac
unzip -q "$archive" 'onnxruntime.xcframework/ios-*/*' -d "$work"

build_slice() {
    local target="$output/$1" sdk=$2 framework="$work/onnxruntime.xcframework/$3" minimum=$4
    mkdir -p "$target"
    xcrun --sdk "$sdk" clang -arch arm64 "$minimum" -O2 -std=c11 -Wall -Wextra -Werror \
        -F "$framework" -c "$sources/onnx_kmp.c" -o "$work/onnx_kmp.o"
    xcrun ar rcs "$target/libonnx_kmp.a" "$work/onnx_kmp.o"
    xcrun lipo "$framework/onnxruntime.framework/onnxruntime" -thin arm64 -output "$target/libonnxruntime.a"
}

build_slice iosArm64 iphoneos ios-arm64 -miphoneos-version-min=15.1
build_slice iosSimulatorArm64 iphonesimulator ios-arm64_x86_64-simulator -mios-simulator-version-min=15.1

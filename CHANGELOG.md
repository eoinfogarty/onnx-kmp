# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-16

### Added
- Initial Kotlin Multiplatform `onnx-kmp` library wrapping Microsoft ONNX Runtime `1.30.0` for Android (`minSdk = 26`), JVM (`17+`), iOS (`iosArm64`, `iosSimulatorArm64`), and Web (`wasmJs`).
- Multi-dtype `OnnxTensor` sealed hierarchy supporting `Float32`, `Int64`, `Int32`, `UInt8`, and `Bool`, alongside `OnnxTensorInfo` and `OnnxElementType` model metadata inspection.
- Compile-time safe `AutoCloseable` session factories: `OnnxSession.fromBytes(...)` in `commonMain`, `OnnxSession.fromPath(...)` on Android/JVM/iOS (`nativeAndJvmMain`), and `OnnxSession.fromUrl(...)` on Web (`wasmJsMain`).
- `OnnxSessionOptions` with `intraOpNumThreads`, `interOpNumThreads`, and `OnnxExecutionProvider` (`CPU` default, or `AUTO` for XNNPACK on Android, CoreML on iOS, and WebGPU on Web with clean CPU/WASM fallback).
- Single unchecked `OnnxException` error type, thread-safe serialized session execution, and dedicated Web Worker runtime (`worker.mjs`).
- Detekt, Dokka Javadoc, Kotlin Binary Compatibility Validator (`apiCheck`), and cross-platform conformance tests across JVM, Android, iOS Simulator, and Chrome.
- Minimal CLI example and Compose Multiplatform MNIST digit playground with staged Maven package verification.

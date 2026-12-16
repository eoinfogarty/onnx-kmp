# onnx-kmp

Run ONNX models from Kotlin Multiplatform with Microsoft ONNX Runtime 1.30.0.
Supports `Float32`, `Int64`, `Int32`, `UInt8`, and `Bool` tensors across Android, Desktop JVM, iOS, and Web (`wasmJs`), plus full element-type metadata inspection.

Add the dependency to `commonMain`.

```kotlin
implementation("io.github.eoinfogarty:onnx-kmp:0.1.0")
```

| Target | Runtime | Session factories | `AUTO` accelerator |
| --- | --- | --- | --- |
| Android API 26+ | `onnxruntime-android` with consumer keep rules | `fromBytes`, `fromPath` | XNNPACK → CPU |
| JVM 17+ (macOS, Linux, Windows) | `onnxruntime` via JNI | `fromBytes`, `fromPath` | CPU |
| iOS 15.1+ (arm64 device & simulator) | Static ONNX Runtime with C bridge | `fromBytes`, `fromPath` | CoreML → CPU |
| Browser (`wasmJs`) | `onnxruntime-web` in a dedicated Web Worker | `fromBytes`, `fromUrl` | WebGPU → WASM |

## [Try the digit playground](https://eoinfogarty.github.io/onnx-kmp/)

Draw a digit or try a sample. The [Compose Multiplatform app](example/composeApp) shows the 28 × 28 input,
the model’s predictions and inference time. Drawings stay on your device.
The [MNIST model and notice](example/composeApp/src/commonMain/composeResources/files) ship only with the example.

For a minimal Kotlin example, run the [CLI](example/cli/src/main/kotlin/ie/redstar/onnx/cli/Main.kt).

```sh
./gradlew :example:cli:run --args="2 3 4"
```

See the [development guide](docs/development.md) to run the playground locally or test a packaged build.

## Usage

```kotlin
import ie.redstar.onnx.OnnxSession
import ie.redstar.onnx.OnnxTensor

suspend fun runInference(modelBytes: ByteArray): OnnxTensor.Float32 {
    return OnnxSession.fromBytes(modelBytes).use { session ->
        val input = OnnxTensor.Float32(
            values = floatArrayOf(2f, 3f, 4f),
            shape = longArrayOf(1L, 3L),
        )
        session.runSingle(input) as OnnxTensor.Float32
    }
}
```

- Reuse an `OnnxSession` for repeated inference and call `close()` (or `.use { }`) when done. Calls to `run` on the same session are serialized.
- Use `OnnxSession.fromPath(path, options)` on Android/JVM/iOS and `OnnxSession.fromUrl(url, options, ortAssetBaseUrl)` on Web.
- For named inputs or a subset of outputs, use `session.run(inputs, outputNames)`.
- A dimension of `-1` in `session.inputs` or `session.outputs` is dynamic. Supply concrete dimensions in each `OnnxTensor`.
- Pass `OnnxSessionOptions(executionProvider = OnnxExecutionProvider.AUTO)` to opt into platform hardware acceleration (falling back to CPU/WASM if unavailable).
- On the web, pass `ortAssetBaseUrl = "assets/ort/"` to `fromUrl` / `fromBytes` if you serve the `onnxruntime-web` `.wasm` assets yourself. The worker uses one thread unless the page is cross-origin isolated and you request more with `intraOpNumThreads`. `interOpNumThreads` applies only on Android, JVM and iOS.

## License & Third-Party Notices

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for third-party notices covering upstream Microsoft ONNX Runtime (`1.30.0`).

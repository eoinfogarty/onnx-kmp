# onnx-kmp

Run ONNX models from Kotlin Multiplatform with Microsoft ONNX Runtime 1.30.0.
Inference accepts and returns dense, row-major `float32` tensors. You can inspect other element types in model metadata.

Add the dependency to `commonMain`.

```kotlin
implementation("io.github.eoinfogarty:onnx-kmp:0.1.0")
```

| Target | Runtime | Model sources |
| --- | --- | --- |
| Android API 26+ | `onnxruntime-android` with consumer keep rules | `Bytes`, `FilePath` |
| JVM 17+ on macOS, Linux and Windows | `onnxruntime` via JNI | `Bytes`, `FilePath` |
| iOS 15.1+ on arm64 devices and simulators | Static ONNX Runtime with a C bridge | `Bytes`, `FilePath` |
| Browser (`wasmJs`) | `onnxruntime-web` in a dedicated Web Worker | `Bytes`, `WebUrl` |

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
import ie.redstar.onnx.FloatTensor
import ie.redstar.onnx.OnnxModelSource
import ie.redstar.onnx.OnnxRuntime

suspend fun runInference(modelBytes: ByteArray): FloatTensor {
    val session = OnnxRuntime.openSession(OnnxModelSource.Bytes(modelBytes))
    try {
        val input = FloatTensor(
            values = floatArrayOf(2f, 3f, 4f),
            shape = longArrayOf(1L, 3L),
        )
        return session.runSingle(input)
    } finally {
        session.close()
    }
}
```

Reuse a session for repeated inference. Calls to `run` and `close` on the same session are serialized.
For named inputs or a subset of outputs, use `session.run(inputs, outputNames)`.
A dimension of `-1` in `session.inputs` or `session.outputs` is dynamic. Supply concrete dimensions in each `FloatTensor`.

On the web, set `OnnxSessionOptions(webOrtAssetBaseUrl = "assets/ort/")` if you serve the runtime assets yourself.
The worker uses one thread unless the page is cross-origin isolated and you request more with `intraOpNumThreads`.
`interOpNumThreads` applies only on Android, JVM and iOS.

## License & Third-Party Notices

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for third-party notices covering upstream Microsoft ONNX Runtime (`1.30.0`).

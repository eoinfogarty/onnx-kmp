# onnx-kmp

Run ONNX models from Kotlin Multiplatform with Microsoft ONNX Runtime 1.30.0.
Supports `Float32`, `Int64`, `Int32`, `UInt8`, and `Bool` tensors across Android, JVM, iOS, and Web (`wasmJs`), with full element-type metadata inspection.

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

## Add it to your app

Add the dependency to `commonMain` in `build.gradle.kts`.

```kotlin
kotlin {
    sourceSets {
        commonMain.dependencies {
            implementation("io.github.eoinfogarty:onnx-kmp:0.1.0")
        }
    }
}
```

In a standalone JVM or Android project, add the same `implementation("io.github.eoinfogarty:onnx-kmp:0.1.0")` line to `dependencies { }`.

| Target | Runtime | Session factories | `AUTO` accelerator |
| --- | --- | --- | --- |
| Android API 26+ | `onnxruntime-android` with consumer keep rules | `fromBytes`, `fromPath` | XNNPACK → CPU |
| JVM 17+ (macOS, Linux, Windows) | `onnxruntime` via JNI | `fromBytes`, `fromPath` | CPU |
| iOS 15.1+ (arm64 device & simulator) | Static ONNX Runtime with C bridge | `fromBytes`, `fromPath` | CoreML → CPU |
| Browser (`wasmJs`) | `onnxruntime-web` in a dedicated Web Worker | `fromBytes`, `fromUrl` | WebGPU → WASM |

## Using the session

- Reuse an `OnnxSession` for repeated inference and call `close()` (or `.use { }`) when done. Calls to `run` on the same session are serialized.
- Use `OnnxSession.fromPath(path, options)` on Android, JVM, and iOS, and `OnnxSession.fromUrl(url, options, ortAssetBaseUrl)` on Web.
- For named inputs or a subset of outputs, use `session.run(inputs, outputNames)`.
- A dimension of `-1` in `session.inputs` or `session.outputs` is dynamic. Supply concrete dimensions in each `OnnxTensor`.
- Pass `OnnxSessionOptions(executionProvider = OnnxExecutionProvider.AUTO)` to opt into platform hardware acceleration (falling back to CPU/WASM if unavailable).
- On Web, pass `ortAssetBaseUrl = "assets/ort/"` to `fromUrl` or `fromBytes` if you serve the `onnxruntime-web` `.wasm` assets yourself. The worker uses one thread unless the page is cross-origin isolated and you request more with `intraOpNumThreads`. `interOpNumThreads` applies only on Android, JVM, and iOS.

## Library development

From a checkout, run the CLI example or JVM tests.

```sh
./gradlew :example:cli:run --args="2 3 4"
./gradlew :onnx-kmp:jvmTest
```

See the [development guide](docs/development.md) for prerequisites, the Playground, platform tests, and releases.

## License

[Apache 2.0](LICENSE) · [Upstream notices](NOTICE).

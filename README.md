# onnx-kmp

Minimal, strictly tensor-only Kotlin Multiplatform wrapper around official Microsoft ONNX Runtime **`1.30.0`** (`ie.redstar.onnx`).

## Coordinates

```kotlin
implementation("io.github.eoinfogarty:onnx-kmp:0.1.0")
```

## Platform Support (ONNX Runtime 1.30.0)

| Target | Backend | Supported `OnnxModelSource` |
| --- | --- | --- |
| **Android** (`minSdk = 26`) | `com.microsoft.onnxruntime:onnxruntime-android:1.30.0` (publishes consumer keep rules) | `Bytes`, `FilePath` |
| **Desktop JVM** (Java 17+) | `com.microsoft.onnxruntime:onnxruntime:1.30.0` (macOS/Linux/Windows JNI) | `Bytes`, `FilePath` |
| **iOS** (`iosArm64`, `iosSimulatorArm64`, iOS 15.1+) | Official `onnxruntime-c` 1.30.0 static xcframework + pure C11 bridge (`libonnx_kmp.a`) | `Bytes`, `FilePath` |
| **Web** (`wasmJs` browser) | `onnxruntime-web@1.30.0` in a dedicated Web Worker with transferable `Float32Array` buffers | `Bytes`, `WebUrl` |

## Usage

```kotlin
import ie.redstar.onnx.FloatTensor
import ie.redstar.onnx.OnnxModelSource
import ie.redstar.onnx.OnnxRuntime
import ie.redstar.onnx.OnnxSessionOptions

suspend fun runInference(modelBytes: ByteArray): FloatTensor {
    val session = OnnxRuntime.openSession(
        source = OnnxModelSource.Bytes(modelBytes),
        options = OnnxSessionOptions(intraOpNumThreads = 1),
    )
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

For multi-input or multi-output models, call `session.run(inputs, outputNames)`. Each `OnnxSession` serializes inference and `close()` internally via a coroutine `Mutex`.

### Browser (`wasmJs`) Notes

- Callers on `wasmJs` run inference inside the library's bundled module Web Worker (`onnx-kmp-onnx-kmp/ie/redstar/onnx/worker.mjs`).
- If your application serves `onnxruntime-web` `.wasm` files from a custom asset directory (for example `assets/ort/`), pass `OnnxSessionOptions(webOrtAssetBaseUrl = "assets/ort/")`.

## Local Verification

```bash
./gradlew :onnx-kmp:detekt :onnx-kmp:jvmTest :onnx-kmp:testAndroidHostTest :onnx-kmp:verifyAndroidPackaging
./gradlew :onnx-kmp:compileKotlinIosArm64 :onnx-kmp:iosSimulatorArm64Test :onnx-kmp:verifyIosPackaging
./gradlew :onnx-kmp:wasmJsBrowserTest :onnx-kmp:verifyWasmPackaging
```

Validate a standalone consumer against a staged local repository:

```bash
./gradlew :onnx-kmp:publishAllPublicationsToSmokeRepoRepository
./gradlew -p example/consumer -Ponnx.smokeRepo="$PWD/build/smoke-maven-repo" \
  :jvmTest :compileAndroidMain :linkReleaseFrameworkIosArm64 :linkDebugFrameworkIosSimulatorArm64 \
  :wasmJsBrowserTest :wasmJsBrowserDistribution
```

## License & Third-Party Notices

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for third-party notices covering upstream Microsoft ONNX Runtime (`1.30.0`).

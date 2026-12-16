# AGENTS.md

`onnx-kmp` is a Kotlin Multiplatform library wrapping Microsoft ONNX Runtime `1.30.0` for Android, JVM, iOS, and Web (`wasmJs`), published under `io.github.eoinfogarty`.

## Layout

- `onnx-kmp/` — Core KMP library (`ie.redstar.onnx`), including the iOS C bridge (`src/nativeInterop/cinterop/onnx_kmp.{h,c,def}`) and Web Worker (`src/wasmJsMain/resources/ie/redstar/onnx/worker.mjs`).
- `scripts/` — Synthetic ONNX test fixture generator (`generate_test_models.py`) and iOS xcframework preparation/verification scripts (`prepare_ios.sh`, `verify_ios.sh`).
- `example/` — Minimal CLI (`example/cli`), Compose Multiplatform MNIST digit playground (`example/composeApp`), Android entry (`example/androidApp`), and Xcode project (`example/iosApp`).

## Validation

- Regenerate synthetic ONNX fixtures: `python3 scripts/generate_test_models.py`
- Run platform tests:
  - JVM: `./gradlew :onnx-kmp:jvmTest :example:composeApp:jvmTest :example:cli:run`
  - Android: `./gradlew :onnx-kmp:testAndroidHostTest :onnx-kmp:verifyAndroidPackaging :example:androidApp:assembleDebug` (and `:onnx-kmp:connectedAndroidDeviceTest` with a connected device/emulator)
  - iOS (macOS): `./gradlew :onnx-kmp:compileKotlinIosArm64 :onnx-kmp:iosSimulatorArm64Test :onnx-kmp:verifyIosPackaging`
  - Web: `./gradlew :onnx-kmp:wasmJsBrowserTest :onnx-kmp:verifyWasmPackaging`
- Quality, docs, and ABI checks: `./gradlew detekt apiCheck :onnx-kmp:dokkaGeneratePublicationHtml`
- Staged package check: `./gradlew :onnx-kmp:publishAllPublicationsToSmokeRepoRepository` followed by `./gradlew -Ponnx.testPublished :example:composeApp:stagePages` (and iOS framework linking on macOS).

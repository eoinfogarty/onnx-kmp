# Developing onnx-kmp

The [CLI](../example/cli) and [playground](../example/composeApp) use the library in your checkout by default.
Run Gradle from the repository root with JDK 21.

## Run the examples

The CLI feeds three numbers through a small linear model. Omit the arguments to use the same sample.

```sh
./gradlew :example:cli:run --args="2 3 4"
# [2.0, 3.0, 4.0] -> [-1.75, 7.5]
```

Open the root project in Android Studio or use the commands below.

| Platform | Run locally |
| --- | --- |
| Desktop | `./gradlew :example:composeApp:run` |
| Browser | `./gradlew :example:composeApp:wasmJsBrowserDevelopmentRun` |
| Android | Run `androidApp` in Android Studio or use `./gradlew :example:androidApp:installDebug` |
| iOS | Open [iosApp.xcodeproj](../example/iosApp/iosApp.xcodeproj) in Xcode |

Android uses SDK 36 for the library and SDK 37.1 for the playground.
The iOS app targets arm64 devices and Apple silicon simulators.

[DigitScreen](../example/composeApp/src/commonMain/kotlin/ie/redstar/onnx/playground/ui/DigitScreen.kt)
opens one session and reuses it as you draw.
[Digits.kt](../example/composeApp/src/commonMain/kotlin/ie/redstar/onnx/playground/Digits.kt)
turns the strokes into a 28 × 28 tensor and converts the ten output scores to percentages.

## Verification

The Android device test needs a connected device or emulator. Browser tests use Chrome.
Building iOS from source requires macOS and Xcode. Gradle fetches Microsoft.ML.OnnxRuntime from NuGet
and [checks its SHA-256](../scripts/prepare_ios.sh) before extracting the iOS framework.
To use a local copy, pass `-Ponnx.iosArchivePath=/path/to/archive` with the pinned NuGet package or original `onnxruntime-c` pod zip.

```bash
./gradlew detekt apiCheck :onnx-kmp:dokkaGeneratePublicationHtml
./gradlew :onnx-kmp:jvmTest :example:composeApp:jvmTest :example:cli:run
./gradlew :example:androidApp:assembleDebug :onnx-kmp:testAndroidHostTest :onnx-kmp:verifyAndroidPackaging
./gradlew :onnx-kmp:connectedAndroidDeviceTest
./gradlew :onnx-kmp:compileKotlinIosArm64 :onnx-kmp:iosSimulatorArm64Test :onnx-kmp:verifyIosPackaging
./gradlew :onnx-kmp:wasmJsBrowserTest :onnx-kmp:verifyWasmPackaging
```

Update the Binary Compatibility Validator baseline after intentional public API changes:

```bash
./gradlew :onnx-kmp:apiDump
```

Test the published artifacts locally against the playground:

```bash
./gradlew :onnx-kmp:publishAllPublicationsToSmokeRepoRepository
./gradlew -Ponnx.testPublished :example:composeApp:stagePages \
  :example:composeApp:linkReleaseFrameworkIosArm64 :example:composeApp:linkDebugFrameworkIosSimulatorArm64
```

## GitHub Pages

[Deploy Playground](../.github/workflows/pages.yml) builds the tagged app against the matching Maven Central
version when a GitHub release is published. A manual run accepts a version such as `0.1.0` without the leading `v`.
The workflow uploads only the browser distribution in `example/composeApp/build/pages`.

To reproduce a release build locally, use a version available on Maven Central.

```sh
./gradlew -Ponnx.publishedVersion=0.1.0 :example:composeApp:stagePages --no-configuration-cache
```

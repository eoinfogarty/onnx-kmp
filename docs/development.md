# Developing onnx-kmp

The [CLI](../example/cli/src/main/kotlin/ie/redstar/onnx/cli/Main.kt) and [Playground](../example/composeApp) use the library from your checkout. You can try changes without publishing anything.

With JDK 21 installed, run the CLI from the project root. Omit the arguments to use the same sample.

```sh
./gradlew :example:cli:run --args="2 3 4"
# [2.0, 3.0, 4.0] -> [-1.75, 7.5]
```

## Run the Playground

Open the root project in Android Studio, sync Gradle, and pick a platform, or run one directly:

| Platform | How to run |
| --- | --- |
| Desktop | `./gradlew :example:composeApp:run` |
| Android | Run `androidApp` in Android Studio or use `./gradlew :example:androidApp:installDebug` |
| iOS | Open [iosApp.xcodeproj](../example/iosApp/iosApp.xcodeproj) in Xcode on a device or Apple silicon simulator |
| Web | `./gradlew :example:composeApp:wasmJsBrowserDevelopmentRun` |

Android uses SDK 36 for the library and SDK 37.1 for the Playground. The iOS app targets arm64 devices and Apple silicon simulators.

[DigitScreen](../example/composeApp/src/commonMain/kotlin/ie/redstar/onnx/playground/ui/DigitScreen.kt) opens one `OnnxSession` and reuses it as you draw, and [Digits.kt](../example/composeApp/src/commonMain/kotlin/ie/redstar/onnx/playground/Digits.kt) turns the strokes into a 28 × 28 tensor and converts the output scores to percentages. The MNIST model and notice ship only under [example/composeApp/src/commonMain/composeResources/files](../example/composeApp/src/commonMain/composeResources/files).

## Follow a call to `run()`

Calls start in [OnnxSession](../onnx-kmp/src/commonMain/kotlin/ie/redstar/onnx/OnnxSession.kt) in `commonMain`, with each platform reaching ONNX Runtime `1.30.0` in its own way:

- **Android & JVM** share [OnnxRuntime.jvmCommon.kt](../onnx-kmp/src/jvmCommonMain/kotlin/ie/redstar/onnx/OnnxRuntime.jvmCommon.kt) (JNI via `ai.onnxruntime`), differing only in [ExecutionProvider.android.kt](../onnx-kmp/src/androidMain/kotlin/ie/redstar/onnx/ExecutionProvider.android.kt) (XNNPACK) and [ExecutionProvider.jvm.kt](../onnx-kmp/src/jvmMain/kotlin/ie/redstar/onnx/ExecutionProvider.jvm.kt) (CPU).
- **iOS** goes from [IosOnnxSession](../onnx-kmp/src/iosMain/kotlin/ie/redstar/onnx/IosOnnxSession.kt) through a thin C11 bridge ([onnx_kmp.h](../onnx-kmp/src/nativeInterop/cinterop/onnx_kmp.h) and [onnx_kmp.c](../onnx-kmp/src/nativeInterop/cinterop/onnx_kmp.c)) linked against the static ONNX Runtime framework and optional CoreML.
- **Web (`wasmJs`)** sends transferable typed arrays from [WasmOnnxSession](../onnx-kmp/src/wasmJsMain/kotlin/ie/redstar/onnx/WasmOnnxSession.kt) to a dedicated [Web Worker](../onnx-kmp/src/wasmJsMain/resources/ie/redstar/onnx/worker.mjs) running `onnxruntime-web/webgpu` with WebGPU → WASM fallback.

## Test your changes

For shared code, start with the JVM tests. All platform suites share the synthetic ONNX test models built in [SyntheticOnnxModels.kt](../onnx-kmp/src/commonTest/kotlin/ie/redstar/onnx/SyntheticOnnxModels.kt).

```sh
./gradlew :onnx-kmp:jvmTest
```

| Test | Command |
| --- | --- |
| Playground | `./gradlew :example:composeApp:jvmTest` |
| Android host (no device needed) | `./gradlew :onnx-kmp:testAndroidHostTest` |
| Android device or emulator | `./gradlew :onnx-kmp:connectedAndroidDeviceTest` |
| iOS device compile + simulator tests | `./gradlew :onnx-kmp:compileKotlinIosArm64 :onnx-kmp:iosSimulatorArm64Test` |
| Web (Chrome) | `./gradlew :onnx-kmp:wasmJsBrowserTest` |

Building iOS from source requires macOS and Xcode. Gradle fetches `Microsoft.ML.OnnxRuntime` from NuGet and checks its SHA-256 in `prepareIosOnnxRuntime` ([onnx-kmp/build.gradle.kts](../onnx-kmp/build.gradle.kts)) before extracting the iOS framework. To use a local copy, pass `-Ponnx.iosArchivePath=/path/to/archive` with the pinned NuGet package or original `onnxruntime-c` pod zip.

## For maintainers

<details>
<summary>Check the public API and packages</summary>

Check Kotlin code style, binary compatibility, and generated Javadoc HTML:

```sh
./gradlew detekt apiCheck :onnx-kmp:dokkaGeneratePublicationHtml
```

Update the Binary Compatibility Validator baseline after intentional public API changes:

```sh
./gradlew :onnx-kmp:apiDump
```

Verify packaging and run the same staged Maven consumer check as [CI](../.github/workflows/ci.yml):

```sh
./gradlew :onnx-kmp:verifyAndroidPackaging :onnx-kmp:verifyIosPackaging :onnx-kmp:verifyWasmPackaging
./gradlew :onnx-kmp:publishAllPublicationsToSmokeRepoRepository
./gradlew -Ponnx.testPublished :example:composeApp:stagePages \
  :example:composeApp:linkReleaseFrameworkIosArm64 \
  :example:composeApp:linkDebugFrameworkIosSimulatorArm64
```

</details>

<details>
<summary>Publish a release</summary>

Before the first release, sign in to the Central Portal with GitHub and check that [`io.github.eoinfogarty` is verified](https://central.sonatype.org/register/namespace/). In GitHub, set **Settings → Pages → Build and deployment → Source** to **GitHub Actions**, and configure these repository secrets for the [release workflow](../.github/workflows/release.yml): `MAVEN_CENTRAL_USERNAME`, `MAVEN_CENTRAL_PASSWORD`, `SIGNING_KEY_ID`, `SIGNING_KEY`, and `SIGNING_KEY_PASSWORD`.

1. Push a tag such as `v0.1.0`. The release workflow runs CI, signs and stages artifacts on Maven Central, and drafts a GitHub release.
2. Release the deployment in the Central Portal and confirm the version is available.
3. Publish the GitHub draft. [Deploy Playground](../.github/workflows/pages.yml) builds the tagged app against that Maven Central version and deploys the [Web Playground](https://eoinfogarty.github.io/onnx-kmp/).

To redeploy manually, run **Deploy Playground** with the version number without the leading `v`. To reproduce a release Pages build locally once the version is live on Maven Central:

```sh
./gradlew -Ponnx.publishedVersion=0.1.0 :example:composeApp:stagePages --no-configuration-cache
```

</details>

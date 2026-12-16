import com.vanniktech.maven.publish.JavadocJar
import com.vanniktech.maven.publish.KotlinMultiplatform
import com.vanniktech.maven.publish.SourcesJar
import org.gradle.api.tasks.PathSensitivity
import org.jetbrains.kotlin.gradle.ExperimentalWasmDsl
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import java.util.zip.ZipFile

plugins {
    alias(libs.plugins.kotlin.multiplatform)
    alias(libs.plugins.android.kotlin.multiplatform.library)
    alias(libs.plugins.detekt)
    alias(libs.plugins.dokka)
    alias(libs.plugins.vanniktech.maven.publish)
}

val ortVersion = libs.versions.onnxRuntime.get()
val isMacOs = System.getProperty("os.name").startsWith("Mac")
val iosRuntime = configurations.create("iosRuntime") {
    isCanBeConsumed = false
    isTransitive = false
}
dependencies {
    val archive = providers.gradleProperty("onnx.iosArchivePath").orNull
    if (archive == null) {
        add(iosRuntime.name, "nuget:microsoft.ml.onnxruntime:$ortVersion@nupkg")
    } else {
        add(iosRuntime.name, files(rootProject.file(archive)))
    }
}

val prepareIosOnnxRuntime = tasks.register("prepareIosOnnxRuntime") {
    group = "onnx"
    description = "Verify ONNX Runtime for iOS and build the C bridge for device and simulator."
    onlyIf { System.getProperty("os.name").startsWith("Mac") }
    val runtimeFiles = iosRuntime.incoming.files
    val sourcesDir = layout.projectDirectory.dir("src/nativeInterop/cinterop")
    val outDir = layout.buildDirectory.dir("native/ios")
    inputs.files(runtimeFiles).withPathSensitivity(PathSensitivity.NAME_ONLY)
    inputs.dir(sourcesDir).withPathSensitivity(PathSensitivity.RELATIVE)
    outputs.dir(outDir)

    doLast {
        fun sha256(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buf = ByteArray(8192)
                while (true) {
                    val read = input.read(buf)
                    if (read <= 0) break
                    digest.update(buf, 0, read)
                }
            }
            return digest.digest().joinToString("") { "%02x".format(it) }
        }

        fun unzipPrefix(archive: File, prefix: String, destDir: File) {
            val destPrefix = destDir.canonicalPath + File.separator
            ZipFile(archive).use { zip ->
                for (entry in zip.entries()) {
                    if (entry.isDirectory || !entry.name.startsWith(prefix)) continue
                    val outFile = destDir.resolve(entry.name)
                    check(outFile.canonicalPath.startsWith(destPrefix)) {
                        "Refusing zip entry outside target directory: ${entry.name}"
                    }
                    outFile.parentFile.mkdirs()
                    zip.getInputStream(entry).use { input -> outFile.outputStream().use(input::copyTo) }
                }
            }
        }

        fun runTool(vararg args: String) {
            val process = ProcessBuilder(*args).redirectErrorStream(true).start()
            val output = process.inputStream.bufferedReader().use { it.readText() }
            val exit = process.waitFor()
            check(exit == 0) { "Command failed ($exit): ${args.joinToString(" ")}\n$output" }
        }

        fun buildSlice(
            outRoot: File,
            workDir: File,
            cSource: File,
            targetName: String,
            sdk: String,
            frameworkDir: File,
            minVersionFlag: String,
        ) {
            val targetDir = outRoot.resolve(targetName).apply { mkdirs() }
            val objFile = workDir.resolve("onnx_kmp_$targetName.o")
            val bridgeLib = targetDir.resolve("libonnx_kmp.a").apply { delete() }
            val ortLib = targetDir.resolve("libonnxruntime.a")

            runTool(
                "xcrun", "--sdk", sdk, "clang", "-arch", "arm64", minVersionFlag,
                "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                "-F", frameworkDir.absolutePath, "-c", cSource.absolutePath, "-o", objFile.absolutePath,
            )
            runTool("xcrun", "ar", "rcs", bridgeLib.absolutePath, objFile.absolutePath)
            runTool(
                "xcrun", "lipo", frameworkDir.resolve("onnxruntime.framework/onnxruntime").absolutePath,
                "-thin", "arm64", "-output", ortLib.absolutePath,
            )
        }

        val nugetSha256 = "30df119bd9164eaa187666d93147448fdd4a9a1a3caf83f1505daf7af2d1c5d2"
        val podZipSha256 = "e6f1670c14406fd9f082bb400ab197a9b0a9646058ca6366e40642e2b54a2ea"
        val archive = runtimeFiles.singleFile
        val workDir = Files.createTempDirectory("onnx-ios-").toFile()
        try {
            val xcframeworkZip = when (val digest = sha256(archive)) {
                nugetSha256 -> workDir.resolve("runtime.zip").also { dest ->
                    ZipFile(archive).use { zip ->
                        val entry = checkNotNull(zip.getEntry("runtimes/ios/native/onnxruntime.xcframework.zip")) {
                            "Missing iOS xcframework inside ${archive.name}"
                        }
                        zip.getInputStream(entry).use { input -> dest.outputStream().use(input::copyTo) }
                    }
                }
                podZipSha256 -> archive
                else -> error("Unexpected ONNX Runtime SHA-256 for ${archive.name}: $digest")
            }

            unzipPrefix(xcframeworkZip, "onnxruntime.xcframework/ios-", workDir)
            val xcframeworkRoot = workDir.resolve("onnxruntime.xcframework")
            val cSource = sourcesDir.asFile.resolve("onnx_kmp.c")
            val outRoot = outDir.get().asFile

            buildSlice(
                outRoot, workDir, cSource, "iosArm64", "iphoneos",
                xcframeworkRoot.resolve("ios-arm64"), "-miphoneos-version-min=15.1",
            )
            buildSlice(
                outRoot, workDir, cSource, "iosSimulatorArm64", "iphonesimulator",
                xcframeworkRoot.resolve("ios-arm64_x86_64-simulator"), "-mios-simulator-version-min=15.1",
            )
        } finally {
            workDir.deleteRecursively()
        }
    }
}

kotlin {
    applyDefaultHierarchyTemplate()

    compilerOptions {
        freeCompilerArgs.add("-Xexpect-actual-classes")
    }

    jvm {
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_17)
        }
    }

    android {
        namespace = "ie.redstar.onnx"
        compileSdk = 36
        minSdk = 26
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_17)
        }
        optimization {
            consumerKeepRules.publish = true
            consumerKeepRules.files.add(file("consumer-rules.pro"))
        }
        withHostTest {}
        withDeviceTestBuilder {
            sourceSetTreeName = "test"
        }.configure {
            instrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        }
    }

    val iosArm64Target = iosArm64()
    val iosSimulatorArm64Target = iosSimulatorArm64()

    @OptIn(ExperimentalWasmDsl::class)
    wasmJs {
        browser()
    }

    sourceSets {
        val nativeAndJvmMain by creating {
            dependsOn(commonMain.get())
        }
        val jvmCommonMain by creating {
            dependsOn(nativeAndJvmMain)
        }
        jvmMain.get().dependsOn(jvmCommonMain)
        androidMain.get().dependsOn(jvmCommonMain)
        iosMain.get().dependsOn(nativeAndJvmMain)

        commonMain.dependencies {
            implementation(libs.kotlinx.coroutines.core)
        }
        jvmMain.dependencies {
            implementation(libs.onnxruntime.jvm)
        }
        androidMain.dependencies {
            implementation(libs.onnxruntime.android)
        }
        wasmJsMain.dependencies {
            implementation(npm("onnxruntime-web", ortVersion))
        }

        commonTest.dependencies {
            implementation(libs.kotlin.test)
            implementation(libs.kotlinx.coroutines.test)
        }
        val jvmCommonTest by creating {
            dependsOn(commonTest.get())
        }
        jvmTest.get().dependsOn(jvmCommonTest)
        getByName("androidHostTest") {
            dependsOn(jvmCommonTest)
        }
        getByName("androidDeviceTest").dependencies {
            implementation(libs.androidx.test.runner)
            implementation(libs.junit)
        }
    }

    listOf(iosArm64Target, iosSimulatorArm64Target).forEach { nativeTarget: KotlinNativeTarget ->
        val capTarget = nativeTarget.name.replaceFirstChar { it.uppercaseChar() }
        nativeTarget.compilations.getByName("main").cinterops.create("onnx_kmp") {
            definitionFile.set(project.file("src/nativeInterop/cinterop/onnx_kmp.def"))
            includeDirs(project.file("src/nativeInterop/cinterop"))
            extraOpts(
                "-libraryPath",
                layout.buildDirectory.dir("native/ios/${nativeTarget.name}").get().asFile.absolutePath,
                "-staticLibrary",
                "libonnx_kmp.a",
                "-staticLibrary",
                "libonnxruntime.a",
            )
        }
        tasks.matching { it.name == "cinteropOnnx_kmp$capTarget" }.configureEach {
            if (isMacOs) {
                dependsOn(prepareIosOnnxRuntime)
                inputs.dir(layout.buildDirectory.dir("native/ios/${nativeTarget.name}"))
            }
        }
    }
}

val prepareTestOrtAssets = tasks.register<Sync>("prepareTestOrtAssets") {
    group = "verification"
    dependsOn(rootProject.tasks.named("kotlinWasmNpmInstall"))
    from(rootProject.layout.buildDirectory.dir("wasm/node_modules/onnxruntime-web/dist")) {
        include(
            "ort-wasm-simd-threaded*.wasm",
            "ort-wasm-simd-threaded*.mjs",
        )
    }
    into(layout.buildDirectory.dir("test-ort-assets/custom-ort"))
}

tasks.matching { it.name == "wasmJsTestProcessResources" }.configureEach {
    dependsOn(prepareTestOrtAssets)
}

kotlin.sourceSets.getByName("wasmJsTest").resources.srcDir(layout.buildDirectory.dir("test-ort-assets"))

detekt {
    toolVersion = libs.versions.detekt.get()
    config.setFrom(files(rootProject.file("gradle/detekt.yml")))
    buildUponDefaultConfig = true
    autoCorrect = false
    source.setFrom(fileTree("src") { include("*/kotlin/**/*.kt") })
}

fun registerArchiveCheck(
    name: String,
    archive: Provider<RegularFile>,
    entry: String,
    expectedText: String? = null,
) = tasks.register(name) {
    group = "verification"
    inputs.file(archive)
    doLast {
        val file = archive.get().asFile
        ZipFile(file).use { zip ->
            check(zip.entries().asSequence().none { it.name.endsWith(".onnx") }) {
                "Test fixture leaked into ${file.name}"
            }
            val required = checkNotNull(zip.getEntry(entry)) { "Missing $entry in ${file.name}" }
            if (expectedText != null) {
                val text = zip.getInputStream(required).bufferedReader().use { it.readText() }
                check(expectedText in text) { "Expected '$expectedText' inside $entry of ${file.name}" }
            }
        }
    }
}

registerArchiveCheck(
    name = "verifyAndroidPackaging",
    archive = layout.buildDirectory.file("outputs/aar/onnx-kmp.aar"),
    entry = "proguard.txt",
    expectedText = "ai.onnxruntime",
).configure {
    dependsOn("bundleAndroidMainAar")
}

registerArchiveCheck(
    name = "verifyWasmPackaging",
    archive = tasks.named<Jar>("wasmJsJar").flatMap { it.archiveFile },
    entry = "ie/redstar/onnx/worker.mjs",
)

tasks.register("verifyIosPackaging") {
    group = "verification"
    onlyIf { System.getProperty("os.name").startsWith("Mac") }
    dependsOn("cinteropOnnx_kmpIosArm64", "cinteropOnnx_kmpIosSimulatorArm64")
    val targetDirs = listOf("iosArm64", "iosSimulatorArm64").map {
        layout.buildDirectory.dir("classes/kotlin/$it/main/cinterop/onnx-kmp-cinterop-onnx_kmp/default/targets")
    }
    inputs.files(targetDirs)

    doLast {
        fun runTool(vararg args: String): String {
            val process = ProcessBuilder(*args).redirectErrorStream(true).start()
            val output = process.inputStream.bufferedReader().use { it.readText() }
            val exit = process.waitFor()
            check(exit == 0) { "Command failed ($exit): ${args.joinToString(" ")}\n$output" }
            return output
        }

        val minOsRegex = Regex("""minos 15\.1$""", RegexOption.MULTILINE)
        for (targetDir in targetDirs.map { it.get().asFile }) {
            for (library in listOf("libonnxruntime.a", "libonnx_kmp.a")) {
                val archive = checkNotNull(
                    targetDir.walkTopDown().singleOrNull {
                        it.isFile && it.name == library && it.parentFile?.name == "included"
                    },
                ) { "Missing $library under ${targetDir.absolutePath}" }
                val archs = runTool("xcrun", "lipo", "-archs", archive.absolutePath).trim()
                check(archs == "arm64") { "Expected arm64 only in ${archive.name}, found '$archs'" }
                val loadCommands = runTool("xcrun", "otool", "-l", archive.absolutePath)
                check(minOsRegex.containsMatchIn(loadCommands)) {
                    "Expected minimum iOS 15.1 in ${archive.name}"
                }
            }
        }
    }
}

mavenPublishing {
    publishToMavenCentral()
    val hasSigningKey = providers.gradleProperty("signingInMemoryKey").isPresent ||
        providers.environmentVariable("ORG_GRADLE_PROJECT_signingInMemoryKey").isPresent ||
        providers.gradleProperty("signing.keyId").isPresent
    if (hasSigningKey) {
        signAllPublications()
    }
    configure(
        KotlinMultiplatform(
            javadocJar = JavadocJar.Dokka("dokkaGeneratePublicationHtml"),
            sourcesJar = SourcesJar.Sources(),
        ),
    )
    pom {
        name.set("onnx-kmp")
        description.set(
            "Kotlin Multiplatform wrapper for official Microsoft ONNX Runtime $ortVersion " +
                "(Android, JVM, iOS, Web/Wasm)",
        )
    }
}

publishing {
    repositories {
        maven {
            name = "smokeRepo"
            url = rootProject.layout.buildDirectory.dir("smoke-maven-repo").get().asFile.toURI()
        }
    }
}

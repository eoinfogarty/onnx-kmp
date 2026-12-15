import com.vanniktech.maven.publish.JavadocJar
import com.vanniktech.maven.publish.KotlinMultiplatform
import com.vanniktech.maven.publish.SourcesJar
import org.gradle.api.DefaultTask
import org.gradle.api.GradleException
import org.gradle.api.file.ConfigurableFileCollection
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.file.RegularFile
import org.gradle.api.provider.Property
import org.gradle.api.provider.Provider
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.InputFiles
import org.gradle.api.tasks.Optional
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import org.gradle.process.ExecOperations
import org.jetbrains.kotlin.gradle.ExperimentalWasmDsl
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget
import org.jetbrains.kotlin.gradle.targets.native.tasks.KotlinNativeSimulatorTest
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.URI
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.zip.ZipFile
import javax.inject.Inject

plugins {
    alias(libs.plugins.kotlin.multiplatform)
    alias(libs.plugins.android.kotlin.multiplatform.library)
    alias(libs.plugins.detekt)
    alias(libs.plugins.vanniktech.maven.publish)
}

abstract class PrepareIosOnnxRuntimeTask @Inject constructor(
    private val execOperations: ExecOperations,
) : DefaultTask() {
    @get:InputFiles
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val cSources: ConfigurableFileCollection

    @get:Input
    @get:Optional
    abstract val overrideArchivePath: Property<String>

    @get:OutputDirectory
    abstract val runtimeExtractDir: DirectoryProperty

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @TaskAction
    fun prepare() {
        val archive = resolveAndVerifyArchive()
        val runtimeRoot = runtimeExtractDir.get().asFile
        val xcframework = runtimeRoot.resolve("onnxruntime.xcframework")
        if (!xcframework.isDirectory) {
            runtimeRoot.deleteRecursively()
            runtimeRoot.mkdirs()
            extractZip(archive, runtimeRoot)
        }
        check(xcframework.isDirectory) { "Missing onnxruntime.xcframework under ${runtimeRoot.absolutePath}" }

        val cFile = cSources.files.single { it.name == "onnx_kmp.c" }
        val includeDir = cFile.parentFile
        val outRoot = outputDir.get().asFile
        outRoot.mkdirs()

        buildSlice(
            targetName = "iosArm64",
            sdk = "iphoneos",
            sliceName = "ios-arm64",
            minVersionFlag = "-miphoneos-version-min=15.1",
            xcframework = xcframework,
            cFile = cFile,
            includeDir = includeDir,
            outRoot = outRoot,
        )
        buildSlice(
            targetName = "iosSimulatorArm64",
            sdk = "iphonesimulator",
            sliceName = "ios-arm64_x86_64-simulator",
            minVersionFlag = "-mios-simulator-version-min=15.1",
            xcframework = xcframework,
            cFile = cFile,
            includeDir = includeDir,
            outRoot = outRoot,
        )
    }

    private fun resolveAndVerifyArchive(): File {
        val explicit = overrideArchivePath.orNull?.let(::File)
        if (explicit != null) {
            check(explicit.isFile) { "Missing onnx.iosArchivePath file: ${explicit.absolutePath}" }
            verifySha256(explicit)
            return explicit
        }

        val cacheDir = File(System.getProperty("user.home"), ".gradle/caches/onnx-kmp")
        cacheDir.mkdirs()
        val cached = cacheDir.resolve("pod-archive-onnxruntime-c-$ORT_VERSION.zip")
        if (!cached.isFile || sha256(cached) != ORT_IOS_ARCHIVE_SHA256) {
            val part = cacheDir.resolve("pod-archive-onnxruntime-c-$ORT_VERSION.zip.download")
            downloadUrl(ORT_IOS_ARCHIVE_URL, part)
            Files.move(part.toPath(), cached.toPath(), StandardCopyOption.REPLACE_EXISTING)
            verifySha256(cached)
        }
        return cached
    }

    private fun downloadUrl(url: String, dest: File) {
        val connection = URI(url).toURL().openConnection() as HttpURLConnection
        connection.setRequestProperty("User-Agent", "onnx-kmp-gradle")
        connection.instanceFollowRedirects = true
        connection.connect()
        if (connection.responseCode != HttpURLConnection.HTTP_OK) {
            throw GradleException("Failed to download $url: HTTP ${connection.responseCode}")
        }
        connection.inputStream.use { input ->
            dest.outputStream().use { output -> input.copyTo(output) }
        }
    }

    private fun verifySha256(file: File) {
        val actual = sha256(file)
        if (actual != ORT_IOS_ARCHIVE_SHA256) {
            throw GradleException(
                "Checksum mismatch for ${file.absolutePath}: expected $ORT_IOS_ARCHIVE_SHA256, got $actual",
            )
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(16 * 1024)
            var read = input.read(buf)
            while (read >= 0) {
                if (read > 0) digest.update(buf, 0, read)
                read = input.read(buf)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun extractZip(archive: File, destDir: File) {
        val destCanonical = destDir.canonicalFile
        ZipFile(archive).use { zip ->
            val entries = zip.entries()
            while (entries.hasMoreElements()) {
                val entry = entries.nextElement()
                val outFile = destDir.resolve(entry.name).canonicalFile
                if (!outFile.path.startsWith(destCanonical.path + File.separator) && outFile != destCanonical) {
                    throw GradleException("Blocked unsafe zip entry: ${entry.name}")
                }
                if (entry.isDirectory) {
                    outFile.mkdirs()
                } else {
                    outFile.parentFile.mkdirs()
                    zip.getInputStream(entry).use { input ->
                        outFile.outputStream().use { output -> input.copyTo(output) }
                    }
                }
            }
        }
    }

    private fun buildSlice(
        targetName: String,
        sdk: String,
        sliceName: String,
        minVersionFlag: String,
        xcframework: File,
        cFile: File,
        includeDir: File,
        outRoot: File,
    ) {
        val targetOut = outRoot.resolve(targetName)
        targetOut.mkdirs()
        val frameworkDir = xcframework.resolve(sliceName)
        val objFile = targetOut.resolve("onnx_kmp.o")
        val bridgeArchive = targetOut.resolve("libonnx_kmp.a")
        bridgeArchive.delete()

        execOperations.exec {
            commandLine(
                "xcrun", "--sdk", sdk, "clang",
                "-arch", "arm64", minVersionFlag,
                "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                "-F", frameworkDir.absolutePath,
                "-I", includeDir.absolutePath,
                "-c", cFile.absolutePath,
                "-o", objFile.absolutePath,
            )
        }
        execOperations.exec {
            commandLine("xcrun", "ar", "rcs", bridgeArchive.absolutePath, objFile.absolutePath)
        }

        val ortStaticSrc = frameworkDir.resolve("onnxruntime.framework/onnxruntime")
        val ortStaticOut = targetOut.resolve("libonnxruntime.a")
        ortStaticOut.delete()
        val lipoOut = ByteArrayOutputStream()
        execOperations.exec {
            standardOutput = lipoOut
            commandLine("xcrun", "lipo", "-info", ortStaticSrc.absolutePath)
        }
        val lipoInfo = lipoOut.toString(Charsets.UTF_8)
        if (lipoInfo.contains("Architectures in the fat file")) {
            execOperations.exec {
                commandLine("xcrun", "lipo", ortStaticSrc.absolutePath, "-thin", "arm64", "-output", ortStaticOut.absolutePath)
            }
        } else {
            ortStaticSrc.copyTo(ortStaticOut, overwrite = true)
        }
    }

    companion object {
        const val ORT_VERSION: String = "1.30.0"
        const val ORT_IOS_ARCHIVE_URL: String =
            "https://download.onnxruntime.ai/pod-archive-onnxruntime-c-1.30.0.zip"
        const val ORT_IOS_ARCHIVE_SHA256: String =
            "e6f1670c14406fd9f082bb400ab197a9b0a9646058ca6366e440642e2b54a2ea"
    }
}

val prepareIosOnnxRuntime = tasks.register<PrepareIosOnnxRuntimeTask>("prepareIosOnnxRuntime") {
    group = "onnx"
    description = "Fetches SHA-256 verified ONNX Runtime 1.30.0 xcframework and builds the C11 bridge for iOS."
    onlyIf { System.getProperty("os.name", "").contains("Mac", ignoreCase = true) }
    cSources.from(fileTree("src/nativeInterop/cinterop") { include("onnx_kmp.h", "onnx_kmp.c") })
    overrideArchivePath.set(providers.gradleProperty("onnx.iosArchivePath"))
    runtimeExtractDir.set(layout.buildDirectory.dir("native/ios/runtime"))
    outputDir.set(layout.buildDirectory.dir("native/ios"))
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
        val jvmCommonMain by creating {
            dependsOn(commonMain.get())
        }
        jvmMain.get().dependsOn(jvmCommonMain)
        androidMain.get().dependsOn(jvmCommonMain)

        commonMain.dependencies {
            implementation(libs.kotlinx.coroutines.core)
        }
        jvmCommonMain.dependencies {
            compileOnly(libs.onnxruntime.jvm)
        }
        jvmMain.dependencies {
            implementation(libs.onnxruntime.jvm)
        }
        androidMain.dependencies {
            implementation(libs.onnxruntime.android)
        }
        wasmJsMain.dependencies {
            implementation(npm("onnxruntime-web", libs.versions.onnxRuntime.get()))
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
            dependencies {
                implementation(libs.junit)
                implementation(libs.kotlin.test)
            }
        }
        getByName("androidDeviceTest").dependencies {
            implementation(libs.androidx.test.runner)
            implementation(libs.junit)
        }
    }

    val isMacOs = System.getProperty("os.name", "").contains("Mac", ignoreCase = true)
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
            }
        }
    }
}

val prepareTestOrtAssets = tasks.register<Sync>("prepareTestOrtAssets") {
    group = "verification"
    dependsOn(rootProject.tasks.named("kotlinWasmNpmInstall"))
    from(rootProject.layout.buildDirectory.dir("wasm/node_modules/onnxruntime-web/dist")) {
        include("ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs")
    }
    into(layout.buildDirectory.dir("test-ort-assets/custom-ort"))
}

tasks.matching { it.name == "wasmJsTestProcessResources" }.configureEach {
    dependsOn(prepareTestOrtAssets)
}

kotlin.sourceSets.getByName("wasmJsTest").resources.srcDir(layout.buildDirectory.dir("test-ort-assets"))

tasks.withType<KotlinNativeSimulatorTest>().configureEach {
    val fixturesDir = layout.projectDirectory.dir("src/commonTest/resources/ie/redstar/onnx/fixtures")
    inputs.dir(fixturesDir).withPathSensitivity(PathSensitivity.RELATIVE)
    environment("SIMCTL_CHILD_ONNX_TEST_FIXTURES_DIR", fixturesDir.asFile.absolutePath)
}

detekt {
    toolVersion = libs.versions.detekt.get()
    config.setFrom(files(rootProject.file("gradle/detekt.yml")))
    buildUponDefaultConfig = true
    autoCorrect = false
    source.setFrom(
        files(
            "src/commonMain/kotlin",
            "src/jvmCommonMain/kotlin",
            "src/jvmMain/kotlin",
            "src/androidMain/kotlin",
            "src/iosMain/kotlin",
            "src/wasmJsMain/kotlin",
            "src/commonTest/kotlin",
            "src/jvmCommonTest/kotlin",
            "src/jvmTest/kotlin",
            "src/iosTest/kotlin",
            "src/wasmJsTest/kotlin",
            "src/androidHostTest/kotlin",
            "src/androidDeviceTest/kotlin",
        ),
    )
}

fun registerArchiveCheck(
    name: String,
    archive: Provider<RegularFile>,
    requiredEntries: List<String>,
    requiredContents: Map<String, String> = emptyMap(),
    forbiddenSuffixes: List<String> = listOf(".onnx"),
) = tasks.register(name) {
    group = "verification"
    inputs.file(archive)
    doLast {
        val file = archive.get().asFile
        check(file.isFile) { "Missing archive: ${file.absolutePath}" }
        ZipFile(file).use { zip ->
            val names = zip.entries().asSequence().map { it.name }.toList()
            val leaked = names.filter { entry -> forbiddenSuffixes.any { entry.endsWith(it) } }
            check(leaked.isEmpty()) { "Test fixture leaked into ${file.name}: $leaked" }
            requiredEntries.forEach { entry ->
                check(zip.getEntry(entry) != null) { "Missing $entry in ${file.name}" }
            }
            requiredContents.forEach { (entry, expectedSubstring) ->
                val zipEntry = checkNotNull(zip.getEntry(entry)) { "Missing $entry in ${file.name}" }
                val text = zip.getInputStream(zipEntry).bufferedReader().readText()
                check(text.contains(expectedSubstring)) {
                    "Expected '$expectedSubstring' inside $entry of ${file.name}"
                }
            }
        }
    }
}

val verifyAndroidPackaging = registerArchiveCheck(
    name = "verifyAndroidPackaging",
    archive = layout.buildDirectory.file("outputs/aar/onnx-kmp.aar"),
    requiredEntries = listOf("proguard.txt"),
    requiredContents = mapOf("proguard.txt" to "ai.onnxruntime"),
)
verifyAndroidPackaging.configure {
    dependsOn("bundleAndroidMainAar")
}

val verifyWasmPackaging = registerArchiveCheck(
    name = "verifyWasmPackaging",
    archive = tasks.named<Jar>("wasmJsJar").flatMap { it.archiveFile },
    requiredEntries = listOf("ie/redstar/onnx/worker.mjs"),
)

abstract class VerifyIosPackagingTask @Inject constructor(
    private val execOperations: ExecOperations,
) : DefaultTask() {
    @get:InputFiles
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val klibs: ConfigurableFileCollection

    @get:InputFiles
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val nativeArchives: ConfigurableFileCollection

    @TaskAction
    fun verify() {
        for (target in listOf("iosArm64", "iosSimulatorArm64")) {
            val ortLib = nativeArchives.files.single {
                it.parentFile.name == target && it.name == "libonnxruntime.a"
            }
            val bridgeLib = nativeArchives.files.single {
                it.parentFile.name == target && it.name == "libonnx_kmp.a"
            }
            val lipoOut = ByteArrayOutputStream()
            execOperations.exec {
                standardOutput = lipoOut
                commandLine("xcrun", "lipo", "-archs", ortLib.absolutePath)
            }
            val archs = lipoOut.toString(Charsets.UTF_8).trim()
            check(archs == "arm64") { "Expected thin arm64 for ${ortLib.absolutePath}, got '$archs'" }

            val otoolOut = ByteArrayOutputStream()
            execOperations.exec {
                standardOutput = otoolOut
                commandLine("xcrun", "otool", "-l", bridgeLib.absolutePath)
            }
            val otoolText = otoolOut.toString(Charsets.UTF_8)
            check(otoolText.contains("minos 15.1")) {
                "Expected minos 15.1 in ${bridgeLib.absolutePath}, got:\n$otoolText"
            }
        }
        klibs.files.forEach { klib ->
            check(klib.exists()) { "Missing iOS cinterop klib: ${klib.absolutePath}" }
        }
    }
}

val verifyIosPackaging = tasks.register<VerifyIosPackagingTask>("verifyIosPackaging") {
    group = "verification"
    onlyIf { System.getProperty("os.name", "").contains("Mac", ignoreCase = true) }
    dependsOn("cinteropOnnx_kmpIosArm64", "cinteropOnnx_kmpIosSimulatorArm64")
    nativeArchives.from(
        fileTree(layout.buildDirectory.dir("native/ios")) {
            include("iosArm64/libonnx_kmp.a", "iosArm64/libonnxruntime.a")
            include("iosSimulatorArm64/libonnx_kmp.a", "iosSimulatorArm64/libonnxruntime.a")
        },
    )
    klibs.from(
        layout.buildDirectory.dir("classes/kotlin/iosArm64/main/cinterop/onnx-kmp-cinterop-onnx_kmp"),
        layout.buildDirectory.dir("classes/kotlin/iosSimulatorArm64/main/cinterop/onnx-kmp-cinterop-onnx_kmp"),
    )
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
            javadocJar = JavadocJar.Empty(),
            sourcesJar = SourcesJar.Sources(),
        ),
    )
    pom {
        name.set("onnx-kmp")
        description.set(
            "Kotlin Multiplatform tensor-only wrapper for official Microsoft ONNX Runtime 1.30.0 " +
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

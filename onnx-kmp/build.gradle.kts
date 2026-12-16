import com.vanniktech.maven.publish.JavadocJar
import com.vanniktech.maven.publish.KotlinMultiplatform
import com.vanniktech.maven.publish.SourcesJar
import org.jetbrains.kotlin.gradle.ExperimentalWasmDsl
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget
import org.jetbrains.kotlin.gradle.targets.native.tasks.KotlinNativeSimulatorTest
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

val prepareIosOnnxRuntime = tasks.register<Exec>("prepareIosOnnxRuntime") {
    group = "onnx"
    description = "Verify ONNX Runtime for iOS and build the C bridge for device and simulator."
    onlyIf { System.getProperty("os.name").startsWith("Mac") }
    val script = rootProject.file("scripts/prepare_ios.sh")
    val sources = file("src/nativeInterop/cinterop")
    val output = layout.buildDirectory.dir("native/ios").get().asFile
    val runtimeFiles = iosRuntime.incoming.files
    inputs.files(script, sources, runtimeFiles)
    outputs.dir(output)
    executable("bash")
    argumentProviders.add(CommandLineArgumentProvider {
        listOf(script.path, runtimeFiles.singleFile.path, sources.path, output.path)
    })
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

tasks.register<Exec>("verifyIosPackaging") {
    group = "verification"
    onlyIf { System.getProperty("os.name").startsWith("Mac") }
    dependsOn("cinteropOnnx_kmpIosArm64", "cinteropOnnx_kmpIosSimulatorArm64")
    val classes = layout.buildDirectory.dir("classes/kotlin").get().asFile
    val packaged = listOf("iosArm64", "iosSimulatorArm64").map {
        classes.resolve("$it/main/cinterop/onnx-kmp-cinterop-onnx_kmp/default/targets")
    }
    inputs.files(packaged)
    commandLine("bash", rootProject.file("scripts/verify_ios.sh"), *packaged.toTypedArray())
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

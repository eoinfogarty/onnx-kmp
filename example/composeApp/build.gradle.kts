import org.jetbrains.kotlin.gradle.ExperimentalWasmDsl
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlin.multiplatform)
    alias(libs.plugins.android.kotlin.multiplatform.library)
    alias(libs.plugins.compose.multiplatform)
    alias(libs.plugins.kotlin.compose)
}

// Monorepo switch: external consumers only need `implementation("io.github.eoinfogarty:onnx-kmp:<version>")` in
// `commonMain` without `publishedVersion` or `wasmRootPackageJson`.
val publishedVersion = providers.gradleProperty("onnx.publishedVersion")
    .orElse(providers.gradleProperty("onnx.testPublished").flatMap { providers.gradleProperty("VERSION_NAME") })
    .orNull

// Switching between the local project and a Maven KLIB changes the generated Yarn workspace.
rootProject.tasks.matching { it.name == "wasmRootPackageJson" }.configureEach {
    inputs.property("exampleVersion", publishedVersion ?: "local")
}

kotlin {
    android {
        namespace = "ie.redstar.onnx.playground.shared"
        compileSdk {
            version = release(37) { minorApiLevel = 1 }
        }
        minSdk = 26
        androidResources.enable = true
        compilerOptions.jvmTarget.set(JvmTarget.JVM_17)
    }
    jvm {
        compilerOptions.jvmTarget.set(JvmTarget.JVM_17)
    }
    listOf(iosArm64(), iosSimulatorArm64()).forEach {
        it.binaries.framework {
            baseName = "ComposeApp"
            isStatic = true
        }
    }
    @OptIn(ExperimentalWasmDsl::class)
    wasmJs {
        browser {
            val usePublished = publishedVersion != null
            commonWebpackConfig {
                outputFileName = "playground.js"
                if (usePublished) configDirectory = null
            }
        }
        binaries.executable()
    }

    sourceSets {
        commonMain.dependencies {
            if (publishedVersion == null) {
                implementation(project(":onnx-kmp"))
            } else {
                implementation("io.github.eoinfogarty:onnx-kmp:$publishedVersion")
            }
            implementation(libs.compose.foundation)
            implementation(libs.compose.material3)
            implementation(libs.compose.ui)
            implementation(libs.compose.components.resources)
            implementation(libs.kotlinx.coroutines.core)
        }
        jvmMain.dependencies {
            implementation(libs.kotlinx.coroutines.swing)
        }
        wasmJsMain {
            // Only needed when consuming local `:onnx-kmp`; published Maven KLIBs already bundle the Web Worker assets.
            if (publishedVersion == null) {
                resources.srcDir(project(":onnx-kmp").tasks.matching { it.name == "wasmJsProcessResources" })
            }
        }
        commonTest.dependencies {
            implementation(libs.kotlin.test)
        }
    }
}

compose.desktop {
    application { mainClass = "ie.redstar.onnx.playground.MainKt" }
}

compose.resources {
    packageOfResClass = "ie.redstar.onnx.playground.resources"
    generateResClass = always
}

// Stage only the executable browser assets. Source maps and the unbundled worker stay local.
tasks.register<Sync>("stagePages") {
    dependsOn("wasmJsBrowserDistribution")
    val buildUri = rootProject.layout.buildDirectory.get().asFile.toPath().toUri().toASCIIString()
    inputs.property("buildUri", buildUri)
    from(layout.buildDirectory.dir("dist/wasmJs/productionExecutable")) {
        exclude("**/*.map", "ie/**")
        // Webpack expands import.meta.url to absolute paths in the runtime bundles.
        filesMatching("*.js") {
            filter { line -> line.replace(buildUri, "file:///").substringBefore("//# sourceMappingURL=") }
        }
    }
    from(rootProject.file("LICENSE"))
    from(rootProject.layout.buildDirectory.file("wasm/node_modules/@js-joda/core/LICENSE")) {
        rename { "js-joda-LICENSE.txt" }
    }
    into(layout.buildDirectory.dir("pages"))
}

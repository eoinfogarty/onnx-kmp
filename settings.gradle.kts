pluginManagement {
    repositories {
        gradlePluginPortal()
        google()
        mavenCentral()
    }
}

dependencyResolutionManagement {
    repositories {
        if (providers.gradleProperty("onnx.testPublished").isPresent) {
            exclusiveContent {
                forRepository { maven { url = uri("build/smoke-maven-repo") } }
                filter { includeGroup("io.github.eoinfogarty") }
            }
        }
        exclusiveContent {
            forRepository {
                ivy {
                    name = "onnxRuntimeNuGet"
                    url = uri("https://api.nuget.org/v3-flatcontainer/")
                    patternLayout { artifact("[module]/[revision]/[module].[revision].[ext]") }
                    metadataSources { artifact() }
                }
            }
            filter { includeModule("nuget", "microsoft.ml.onnxruntime") }
        }
        google()
        mavenCentral()
    }
}

rootProject.name = "onnx-kmp"

// The published KLIB and source project use the same Yarn workspace name.
// In consumer builds only the packaged library should be available.
if (!providers.gradleProperty("onnx.testPublished").isPresent &&
    !providers.gradleProperty("onnx.publishedVersion").isPresent
) {
    include(":onnx-kmp", ":example:cli")
}
include(":example:composeApp", ":example:androidApp")

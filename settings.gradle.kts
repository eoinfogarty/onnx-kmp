pluginManagement {
    repositories {
        gradlePluginPortal()
        google()
        mavenCentral()
    }
}

dependencyResolutionManagement {
    repositories {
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

include(":onnx-kmp")

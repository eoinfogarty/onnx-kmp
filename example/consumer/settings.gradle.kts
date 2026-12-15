pluginManagement {
    repositories {
        gradlePluginPortal()
        google()
        mavenCentral()
    }
}

dependencyResolutionManagement {
    repositories {
        val smokeRepo = providers.gradleProperty("onnx.smokeRepo").orNull
        if (smokeRepo != null) {
            exclusiveContent {
                forRepository { maven { url = uri(smokeRepo) } }
                filter { includeGroup("io.github.eoinfogarty") }
            }
        }
        google()
        mavenCentral()
    }
}

rootProject.name = "onnx-kmp-consumer"

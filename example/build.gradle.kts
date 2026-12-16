plugins {
    alias(libs.plugins.detekt)
}

detekt {
    toolVersion = libs.versions.detekt.get()
    config.setFrom(rootProject.file("gradle/detekt.yml"))
    buildUponDefaultConfig = true
    source.setFrom(fileTree(projectDir) { include("*/src/*/kotlin/**/*.kt") })
}

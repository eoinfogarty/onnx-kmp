import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlin.jvm)
    application
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}
kotlin.compilerOptions.jvmTarget.set(JvmTarget.JVM_17)
application.mainClass.set("ie.redstar.onnx.cli.MainKt")

dependencies {
    implementation(project(":onnx-kmp"))
}

tasks.processResources {
    from(rootProject.file("onnx-kmp/src/commonTest/resources/ie/redstar/onnx/fixtures/linear_dynamic.onnx"))
}

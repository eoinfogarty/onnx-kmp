package ie.redstar.onnx

import java.io.File
import java.nio.file.Files

internal actual suspend fun loadFixtureBytes(name: String): ByteArray {
    val resourcePath = "ie/redstar/onnx/fixtures/$name"
    val stream = Thread.currentThread().contextClassLoader?.getResourceAsStream(resourcePath)
        ?: error("Missing JVM test fixture: $resourcePath")
    return stream.use { it.readBytes() }
}

internal actual fun fixtureFilePathOrNull(name: String): String? {
    val resourcePath = "ie/redstar/onnx/fixtures/$name"
    val stream = Thread.currentThread().contextClassLoader?.getResourceAsStream(resourcePath) ?: return null
    val tmpDir = Files.createTempDirectory("onnx-kmp-fixtures").toFile().apply { deleteOnExit() }
    val outFile = File(tmpDir, name).apply { deleteOnExit() }
    stream.use { input -> outFile.outputStream().use { output -> input.copyTo(output) } }
    return outFile.absolutePath
}

internal actual fun fixtureWebUrlOrNull(name: String): String? = null

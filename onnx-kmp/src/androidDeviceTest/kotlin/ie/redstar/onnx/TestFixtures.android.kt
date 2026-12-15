package ie.redstar.onnx

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlin.test.Test
import kotlin.test.assertTrue

internal actual suspend fun loadFixtureBytes(name: String): ByteArray {
    val resourcePath = "ie/redstar/onnx/fixtures/$name"
    val stream = Thread.currentThread().contextClassLoader?.getResourceAsStream(resourcePath)
        ?: error("Missing Android device test fixture: $resourcePath")
    return stream.use { it.readBytes() }
}

internal actual fun fixtureFilePathOrNull(name: String): String? {
    val resourcePath = "ie/redstar/onnx/fixtures/$name"
    val stream = Thread.currentThread().contextClassLoader?.getResourceAsStream(resourcePath) ?: return null
    val cacheDir = InstrumentationRegistry.getInstrumentation().targetContext.cacheDir
    val outFile = File(cacheDir, "onnx-fixture-$name")
    stream.use { input -> outFile.outputStream().use { output -> input.copyTo(output) } }
    return outFile.absolutePath
}

internal actual fun fixtureWebUrlOrNull(name: String): String? = null

class AndroidDeviceAvailabilityTest {
    @Test
    fun androidOnnxRuntimeIsAvailable() {
        assertTrue(OnnxRuntime.isAvailable)
    }
}

package ie.redstar.onnx

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertTrue
import kotlinx.coroutines.test.runTest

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
    fun androidOnnxRuntimeIsAvailableAndSupportsFromPath() = runTest {
        assertTrue(OnnxRuntime.isAvailable)
        val path = checkNotNull(fixtureFilePathOrNull("linear_dynamic.onnx"))
        OnnxSession.fromPath(path).use { session ->
            val out = session.runSingle(
                OnnxTensor.Float32(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)),
            ) as OnnxTensor.Float32
            assertTrue(abs(-1.75f - out.values[0]) <= 1e-4f)
            assertTrue(abs(7.5f - out.values[1]) <= 1e-4f)
        }
    }
}

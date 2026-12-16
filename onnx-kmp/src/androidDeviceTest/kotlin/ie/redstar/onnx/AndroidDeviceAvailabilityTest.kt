package ie.redstar.onnx

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertTrue
import kotlinx.coroutines.test.runTest

class AndroidDeviceAvailabilityTest {
    @Test
    fun androidOnnxRuntimeIsAvailableAndSupportsFromPath() = runTest {
        assertTrue(OnnxRuntime.isAvailable)
        val cacheDir = InstrumentationRegistry.getInstrumentation().targetContext.cacheDir
        val outFile = File(cacheDir, "onnx-fixture-linear_dynamic.onnx").apply {
            writeBytes(SyntheticOnnxModels.linearDynamic())
        }
        OnnxSession.fromPath(outFile.absolutePath).use { session ->
            val out = session.runSingle(
                OnnxTensor.Float32(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)),
            ) as OnnxTensor.Float32
            assertTrue(abs(-1.75f - out.values[0]) <= 1e-4f)
            assertTrue(abs(7.5f - out.values[1]) <= 1e-4f)
        }
    }
}

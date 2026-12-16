@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)

package ie.redstar.onnx

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertTrue
import kotlinx.cinterop.toKString
import kotlinx.coroutines.test.runTest
import platform.posix.getenv

class IosAvailabilityTest {
    @Test
    fun iosOnnxRuntimeIsAvailableAndSupportsFromPath() = runTest {
        assertTrue(OnnxRuntime.isAvailable)
        val base = getenv("ONNX_TEST_FIXTURES_DIR")?.toKString()?.trimEnd('/')
            ?: error("Missing ONNX_TEST_FIXTURES_DIR environment variable for iOS test")
        OnnxSession.fromPath("$base/linear_dynamic.onnx").use { session ->
            val out = session.runSingle(
                OnnxTensor.Float32(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)),
            ) as OnnxTensor.Float32
            assertTrue(abs(-1.75f - out.values[0]) <= 1e-4f)
            assertTrue(abs(7.5f - out.values[1]) <= 1e-4f)
        }
    }
}

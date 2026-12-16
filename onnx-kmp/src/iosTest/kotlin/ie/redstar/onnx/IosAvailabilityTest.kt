@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)

package ie.redstar.onnx

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertTrue
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.usePinned
import kotlinx.coroutines.test.runTest
import platform.Foundation.NSTemporaryDirectory
import platform.posix.fclose
import platform.posix.fopen
import platform.posix.fwrite
import platform.posix.remove

class IosAvailabilityTest {
    @Test
    fun iosOnnxRuntimeIsAvailableAndSupportsFromPath() = runTest {
        assertTrue(OnnxRuntime.isAvailable)
        val path = "${NSTemporaryDirectory().trimEnd('/')}/onnx-fixture-linear_dynamic.onnx"
        writeTempFile(path, SyntheticOnnxModels.linearDynamic())
        try {
            OnnxSession.fromPath(path).use { session ->
                val out = session.runSingle(
                    OnnxTensor.Float32(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)),
                ) as OnnxTensor.Float32
                assertTrue(abs(-1.75f - out.values[0]) <= 1e-4f)
                assertTrue(abs(7.5f - out.values[1]) <= 1e-4f)
            }
        } finally {
            remove(path)
        }
    }

    private fun writeTempFile(path: String, bytes: ByteArray) {
        val file = fopen(path, "wb") ?: error("Failed to open temp file: $path")
        try {
            val written = bytes.usePinned { pinned ->
                fwrite(pinned.addressOf(0), 1u, bytes.size.toULong(), file)
            }
            check(written == bytes.size.toULong()) { "Short write to $path: $written != ${bytes.size}" }
        } finally {
            fclose(file)
        }
    }
}

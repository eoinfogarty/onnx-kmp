@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)

package ie.redstar.onnx

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertTrue
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.coroutines.test.runTest
import platform.posix.SEEK_END
import platform.posix.SEEK_SET
import platform.posix.fclose
import platform.posix.fopen
import platform.posix.fread
import platform.posix.fseek
import platform.posix.ftell
import platform.posix.getenv

internal actual suspend fun loadFixtureBytes(name: String): ByteArray {
    val path = fixtureFilePathOrNull(name)
        ?: error("Missing ONNX_TEST_FIXTURES_DIR environment variable for iOS test")
    val file = fopen(path, "rb") ?: error("Failed to open iOS fixture: $path")
    try {
        fseek(file, 0, SEEK_END)
        val size = ftell(file).toInt()
        fseek(file, 0, SEEK_SET)
        val bytes = ByteArray(size)
        if (size > 0) {
            bytes.usePinned { pinned ->
                val read = fread(pinned.addressOf(0), 1uL, size.toULong(), file).toInt()
                check(read == size) { "Expected $size bytes from $path, read $read" }
            }
        }
        return bytes
    } finally {
        fclose(file)
    }
}

internal actual fun fixtureFilePathOrNull(name: String): String? {
    val base = getenv("ONNX_TEST_FIXTURES_DIR")?.toKString()?.trimEnd('/') ?: return null
    return "$base/$name"
}

internal actual fun fixtureWebUrlOrNull(name: String): String? = null

class IosAvailabilityTest {
    @Test
    fun iosOnnxRuntimeIsAvailableAndSupportsFromPath() = runTest {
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

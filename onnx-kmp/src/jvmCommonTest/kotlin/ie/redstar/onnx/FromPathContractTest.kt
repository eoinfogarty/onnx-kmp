package ie.redstar.onnx

import java.nio.file.Files
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlinx.coroutines.test.runTest

class FromPathContractTest {
    @Test
    fun opensSessionFromFilePathAndRejectsBlankPath() = runTest {
        assertFailsWith<IllegalArgumentException> {
            OnnxSession.fromPath(" ")
        }
        if (!OnnxRuntime.isAvailable) return@runTest
        val file = Files.createTempFile("onnx-linear-", ".onnx").toFile().apply {
            deleteOnExit()
            writeBytes(SyntheticOnnxModels.linearDynamic())
        }
        OnnxSession.fromPath(file.absolutePath).use { session ->
            val out = session.runSingle(
                OnnxTensor.Float32(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)),
            ) as OnnxTensor.Float32
            assertTrue(abs(-1.75f - out.values[0]) <= 1e-4f)
            assertTrue(abs(7.5f - out.values[1]) <= 1e-4f)
        }
    }
}

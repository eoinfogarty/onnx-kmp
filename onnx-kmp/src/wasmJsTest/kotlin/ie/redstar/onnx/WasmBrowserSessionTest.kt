package ie.redstar.onnx

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.test.runTest

class WasmBrowserSessionTest {
    @Test
    fun webOnnxRuntimeIsAvailable() {
        assertTrue(OnnxRuntime.isAvailable)
    }

    @Test
    fun loadsWithFromUrlAndFromBytesWithExplicitOrtAssetBaseUrl() = runTest {
        val input = OnnxTensor.Float32(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L))
        OnnxSession.fromUrl(
            url = "/fixtures/linear_dynamic.onnx",
            ortAssetBaseUrl = "/custom-ort/",
        ).use { session ->
            val out = session.runSingle(input) as OnnxTensor.Float32
            assertEquals(listOf(1L, 2L), out.shape.toList())
            assertTrue(abs(-1.75f - out.values[0]) <= 1e-4f)
            assertTrue(abs(7.5f - out.values[1]) <= 1e-4f)
        }

        OnnxSession.fromBytes(
            bytes = SyntheticOnnxModels.linearDynamic(),
            ortAssetBaseUrl = "/custom-ort/",
        ).use { session ->
            val out = session.runSingle(input) as OnnxTensor.Float32
            assertTrue(abs(-1.75f - out.values[0]) <= 1e-4f)
            assertTrue(abs(7.5f - out.values[1]) <= 1e-4f)
        }
    }
}

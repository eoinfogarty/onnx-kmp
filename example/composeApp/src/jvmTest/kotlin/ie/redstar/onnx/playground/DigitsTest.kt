package ie.redstar.onnx.playground

import ie.redstar.onnx.OnnxExecutionProvider
import ie.redstar.onnx.OnnxSession
import ie.redstar.onnx.OnnxSessionOptions
import ie.redstar.onnx.playground.resources.Res
import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class DigitsTest {
    @Test
    fun samplesRunThroughBundledModel() = runBlocking {
        val options = OnnxSessionOptions(executionProvider = OnnxExecutionProvider.AUTO)
        OnnxSession.fromBytes(Res.readBytes("files/mnist-12.onnx"), options).use { session ->
            val summary = session.describeInput()
            assertTrue("28" in summary)
            assertTrue("float32" in summary)

            val actual = sampleDigits.map { stroke ->
                val pixels = rasterize(listOf(stroke))
                assertTrue(pixels.all { it in 0f..1f })
                val prediction = session.predict(pixels)
                assertEquals(100f, prediction.percentages.sum(), 0.001f)
                prediction.digit
            }
            assertEquals(listOf(3, 7, 2, 0), actual)
        }
    }

    @Test
    fun clearRemovesAllInk() {
        assertTrue(rasterize(emptyList()).all { it == 0f })
    }
}

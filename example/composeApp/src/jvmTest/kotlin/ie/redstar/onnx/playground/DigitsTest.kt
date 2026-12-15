package ie.redstar.onnx.playground

import ie.redstar.onnx.OnnxModelSource
import ie.redstar.onnx.OnnxRuntime
import ie.redstar.onnx.playground.resources.Res
import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class DigitsTest {
    @Test
    fun samplesRunThroughBundledModel() = runBlocking {
        val session = OnnxRuntime.openSession(OnnxModelSource.Bytes(Res.readBytes("files/mnist-12.onnx")))
        try {
            val actual = examples.map { stroke ->
                val pixels = rasterize(listOf(stroke))
                assertTrue(pixels.all { it in 0f..1f })
                val prediction = session.predict(pixels)
                assertEquals(100f, prediction.percentages.sum(), 0.001f)
                prediction.digit
            }
            assertEquals(listOf(3, 7, 2, 0), actual)
        } finally {
            session.close()
        }
    }

    @Test
    fun clearRemovesAllInk() {
        assertTrue(rasterize(emptyList()).all { it == 0f })
    }
}

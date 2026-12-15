package ie.redstar.onnx.consumer

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.test.runTest

internal expect suspend fun loadConsumerModelBytes(): ByteArray

class ConsumerConformanceTest {
    @Test
    fun resolvesPublishedArtifactAndRunsInference() = runTest {
        assertEquals("1.30.0", ConsumerSmoke.runtimeVersion())
        assertTrue(ConsumerSmoke.isAvailable())
        val output = ConsumerSmoke.runLinearSample(loadConsumerModelBytes())
        assertEquals(2, output.size)
        assertTrue(abs(-1.75f - output[0]) <= 1e-4f)
        assertTrue(abs(7.5f - output[1]) <= 1e-4f)
    }
}

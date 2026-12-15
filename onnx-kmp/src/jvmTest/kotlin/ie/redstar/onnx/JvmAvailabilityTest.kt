package ie.redstar.onnx

import kotlin.test.Test
import kotlin.test.assertTrue

class JvmAvailabilityTest {
    @Test
    fun desktopOnnxRuntimeIsAvailable() {
        assertTrue(OnnxRuntime.isAvailable)
    }
}

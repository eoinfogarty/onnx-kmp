package ie.redstar.onnx

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlinx.coroutines.test.runTest

class AndroidHostContractTest {
    @Test
    fun hostJvmReportsUnavailableWithoutAndroidJni() = runTest {
        assertEquals("1.30.0", OnnxRuntime.runtimeVersion)
        assertFalse(OnnxRuntime.isAvailable)
        assertFailsWith<OnnxUnavailableException> {
            OnnxRuntime.openSession(OnnxModelSource.Bytes(loadFixtureBytes("linear_dynamic.onnx")))
        }
    }
}

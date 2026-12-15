package ie.redstar.onnx

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class OnnxModelSourceTest {
    @Test
    fun validatesModelSourcesAndSessionOptions() {
        assertFailsWith<IllegalArgumentException> { OnnxModelSource.Bytes(byteArrayOf()) }
        assertFailsWith<IllegalArgumentException> { OnnxModelSource.FilePath("") }
        assertFailsWith<IllegalArgumentException> { OnnxModelSource.FilePath("   ") }
        assertFailsWith<IllegalArgumentException> { OnnxModelSource.WebUrl("") }

        assertFailsWith<IllegalArgumentException> { OnnxSessionOptions(intraOpNumThreads = 0) }
        assertFailsWith<IllegalArgumentException> { OnnxSessionOptions(interOpNumThreads = -1) }
        assertFailsWith<IllegalArgumentException> { OnnxSessionOptions(maxOutputElements = 0) }
        assertFailsWith<IllegalArgumentException> { OnnxSessionOptions(webOrtAssetBaseUrl = "  ") }

        val info = OnnxTensorInfo("input", OnnxElementType.FLOAT32, longArrayOf(-1L, 3L))
        assertEquals("input", info.name)
        assertEquals(-1L, info.shape[0])
        assertFailsWith<IllegalArgumentException> {
            OnnxTensorInfo("", OnnxElementType.FLOAT32, longArrayOf(1L))
        }
        assertFailsWith<IllegalArgumentException> {
            OnnxTensorInfo("x", OnnxElementType.FLOAT32, longArrayOf(-2L))
        }
    }
}

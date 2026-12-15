package ie.redstar.onnx

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotEquals

class FloatTensorTest {
    @Test
    fun acceptsValidMultiDimensionalShape() {
        val tensor = FloatTensor(
            values = floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f),
            shape = longArrayOf(2L, 3L),
        )
        assertEquals(6, tensor.elementCount)
        assertEquals(2L, tensor.shape[0])
        assertEquals(3L, tensor.shape[1])
    }

    @Test
    fun acceptsScalarAndZeroSizedTensors() {
        val scalar = FloatTensor(floatArrayOf(42f), longArrayOf())
        assertEquals(1, scalar.elementCount)

        val empty = FloatTensor(floatArrayOf(), longArrayOf(0L, 4L))
        assertEquals(0, empty.elementCount)

        val emptyLargeOtherDim = FloatTensor(floatArrayOf(), longArrayOf(0L, 1_000_000_000L, 1_000_000_000L))
        assertEquals(0, emptyLargeOtherDim.elementCount)
    }

    @Test
    fun rejectsNegativeDimensionsAndOverflowAndLengthMismatch() {
        assertFailsWith<IllegalArgumentException> {
            FloatTensor(floatArrayOf(1f), longArrayOf(-1L, 1L))
        }
        assertFailsWith<IllegalArgumentException> {
            FloatTensor(floatArrayOf(), longArrayOf(100_000L, 100_000L))
        }
        assertFailsWith<IllegalArgumentException> {
            FloatTensor(floatArrayOf(1f, 2f), longArrayOf(1L, 3L))
        }
    }

    @Test
    fun implementsStructuralEquality() {
        val a = FloatTensor(floatArrayOf(1f, 2f), longArrayOf(1L, 2L))
        val b = FloatTensor(floatArrayOf(1f, 2f), longArrayOf(1L, 2L))
        val c = FloatTensor(floatArrayOf(1f, 2f), longArrayOf(2L, 1L))
        assertEquals(a, b)
        assertEquals(a.hashCode(), b.hashCode())
        assertNotEquals(a, c)
    }
}

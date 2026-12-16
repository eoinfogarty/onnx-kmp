package ie.redstar.onnx

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotEquals

class OnnxTensorTest {
    @Test
    fun acceptsValidMultiDimensionalShape() {
        val tensor = OnnxTensor.Float32(
            values = floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f),
            shape = longArrayOf(2L, 3L),
        )
        assertEquals(OnnxElementType.FLOAT32, tensor.elementType)
        assertEquals(6, tensor.elementCount)
        assertEquals(2L, tensor.shape[0])
        assertEquals(3L, tensor.shape[1])
    }

    @Test
    fun acceptsAllTensorSubtypesWithScalarAndZeroSizedShapes() {
        val f = OnnxTensor.Float32(floatArrayOf(42f), longArrayOf())
        val i64 = OnnxTensor.Int64(longArrayOf(10L, -20L), longArrayOf(2L))
        val i32 = OnnxTensor.Int32(intArrayOf(), longArrayOf(0L, 4L))
        val u8 = OnnxTensor.UInt8(byteArrayOf(0, 200.toByte()), longArrayOf(1L, 2L))
        val b = OnnxTensor.Bool(booleanArrayOf(), longArrayOf(0L, 1_000_000_000L, 1_000_000_000L))

        assertEquals(OnnxElementType.FLOAT32, f.elementType)
        assertEquals(1, f.elementCount)
        assertEquals(OnnxElementType.INT64, i64.elementType)
        assertEquals(2, i64.elementCount)
        assertEquals(OnnxElementType.INT32, i32.elementType)
        assertEquals(0, i32.elementCount)
        assertEquals(OnnxElementType.UINT8, u8.elementType)
        assertEquals(2, u8.elementCount)
        assertEquals(OnnxElementType.BOOL, b.elementType)
        assertEquals(0, b.elementCount)
    }

    @Test
    fun rejectsNegativeDimensionsAndOverflowAndLengthMismatch() {
        assertFailsWith<IllegalArgumentException> {
            OnnxTensor.Float32(floatArrayOf(1f), longArrayOf(-1L, 1L))
        }
        assertFailsWith<IllegalArgumentException> {
            OnnxTensor.Int64(longArrayOf(), longArrayOf(100_000L, 100_000L))
        }
        assertFailsWith<IllegalArgumentException> {
            OnnxTensor.Int32(intArrayOf(1, 2), longArrayOf(1L, 3L))
        }
        assertFailsWith<IllegalArgumentException> {
            OnnxTensor.UInt8(byteArrayOf(1), longArrayOf(2L))
        }
        assertFailsWith<IllegalArgumentException> {
            OnnxTensor.Bool(booleanArrayOf(true), longArrayOf(-1L))
        }
    }

    @Test
    fun validatesOutputShapeAndDetectsOverflow() {
        assertEquals(1, validatedConcreteElementCount("x", longArrayOf()))
        assertEquals(6, validatedConcreteElementCount("x", longArrayOf(2, 3)))
        assertEquals(0, validatedConcreteElementCount("x", longArrayOf(Long.MAX_VALUE, 0)))
        assertFailsWith<OnnxException> {
            validatedConcreteElementCount("x", longArrayOf(0, -1))
        }
        assertFailsWith<OnnxException> {
            validatedConcreteElementCount("x", longArrayOf(2, Long.MAX_VALUE))
        }
    }

    @Test
    fun implementsStructuralEqualityAndValidatesSessionOptions() {
        val a = OnnxTensor.Int32(intArrayOf(1, 2), longArrayOf(1L, 2L))
        val b = OnnxTensor.Int32(intArrayOf(1, 2), longArrayOf(1L, 2L))
        val c = OnnxTensor.Int32(intArrayOf(1, 2), longArrayOf(2L, 1L))
        assertEquals(a, b)
        assertEquals(a.hashCode(), b.hashCode())
        assertNotEquals(a, c)

        assertEquals(OnnxExecutionProvider.CPU, OnnxSessionOptions().executionProvider)
        assertFailsWith<IllegalArgumentException> { OnnxSessionOptions(intraOpNumThreads = 0) }
        assertFailsWith<IllegalArgumentException> { OnnxSessionOptions(interOpNumThreads = -1) }
    }
}

@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package ie.redstar.onnx

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class WasmTypedArrayCopyTest {
    @Test
    fun roundTripsFloatsAcrossChunkBoundaries() {
        for (size in listOf(0, 1, 7, 16_383, 16_384, 16_385, 50_000)) {
            val input = FloatArray(size) { i ->
                when (i) {
                    0 -> -0.0f
                    1 -> Float.POSITIVE_INFINITY
                    2 -> Float.NEGATIVE_INFINITY
                    else -> ((i % 97) - 48) * 0.125f
                }
            }
            val jsArray = WasmTypedArrayCopy.toJsFloat32Array(input)
            val roundTrip = WasmTypedArrayCopy.toKotlinFloatArray(jsArray, size)
            assertEquals(input.size, roundTrip.size)
            for (i in input.indices) {
                assertEquals(input[i].toRawBits(), roundTrip[i].toRawBits(), "Bit mismatch at index $i (size=$size)")
            }
        }
        val nanTensor = WasmTypedArrayCopy.toKotlinFloatArray(
            WasmTypedArrayCopy.toJsFloat32Array(floatArrayOf(Float.NaN)),
            1,
        )
        assertTrue(nanTensor[0].isNaN())
    }

    @Test
    fun roundTripsInt64AcrossChunkBoundariesAndExtremes() {
        for (size in listOf(0, 1, 7, 16_383, 16_384, 16_385, 35_000)) {
            val input = LongArray(size) { i ->
                when (i) {
                    0 -> Long.MIN_VALUE
                    1 -> Long.MAX_VALUE
                    2 -> -1L
                    else -> (i.toLong() * 1_000_000_007L) - 500_000_000_000L
                }
            }
            val jsArray = WasmTypedArrayCopy.toJsInt64Array(input)
            val roundTrip = WasmTypedArrayCopy.toKotlinLongArray(jsArray, size)
            assertContentEquals(input, roundTrip)
        }
    }

    @Test
    fun roundTripsInt32Uint8AndBoolAcrossChunkBoundaries() {
        for (size in listOf(0, 1, 16_384, 16_385)) {
            val ints = IntArray(size) { i -> if (i == 0) Int.MIN_VALUE else (i * 131) - 10_000 }
            assertContentEquals(
                ints,
                WasmTypedArrayCopy.toKotlinIntArray(WasmTypedArrayCopy.toJsInt32Array(ints), size),
            )

            val bytes = ByteArray(size) { i -> (i * 31).toByte() }
            assertContentEquals(
                bytes,
                WasmTypedArrayCopy.toKotlinByteArray(WasmTypedArrayCopy.toJsUint8Array(bytes), size),
            )

            val bools = BooleanArray(size) { i -> i % 3 == 0 }
            assertContentEquals(
                bools,
                WasmTypedArrayCopy.toKotlinBooleanArray(WasmTypedArrayCopy.toJsBoolUint8Array(bools), size),
            )
        }
    }
}

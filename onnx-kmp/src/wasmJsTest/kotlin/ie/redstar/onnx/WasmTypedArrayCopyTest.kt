@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package ie.redstar.onnx

import kotlin.js.JsAny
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
    fun copiesBytesToUint8ArrayAcrossChunkBoundaries() {
        for (size in listOf(0, 1, 65_535, 65_536, 65_537, 140_000)) {
            val input = ByteArray(size) { i -> (i * 31).toByte() }
            val jsBytes = WasmTypedArrayCopy.toJsUint8Array(input)
            assertEquals(size, jsUint8Length(jsBytes))
            val sampled = ByteArray(size) { i -> jsUint8At(jsBytes, i).toByte() }
            assertContentEquals(input, sampled)
        }
    }
}

@JsFun("(arr) => arr.length")
private external fun jsUint8Length(arr: JsAny): Int

@JsFun("(arr, i) => arr[i]")
private external fun jsUint8At(arr: JsAny, i: Int): Int

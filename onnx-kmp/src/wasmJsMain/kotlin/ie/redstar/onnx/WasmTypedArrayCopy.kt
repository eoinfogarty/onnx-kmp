@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class, kotlin.wasm.unsafe.UnsafeWasmMemoryApi::class)

package ie.redstar.onnx

import kotlin.js.JsAny
import kotlin.wasm.unsafe.withScopedMemoryAllocator

internal object WasmTypedArrayCopy {
    private const val CHUNK_FLOATS: Int = 16_384
    private const val CHUNK_BYTES: Int = CHUNK_FLOATS * Float.SIZE_BYTES

    private val supportsLinearMemoryBulkCopy: Boolean by lazy {
        hasWasmMemory() && isLittleEndian()
    }

    fun toJsFloat32Array(source: FloatArray): JsAny {
        val total = source.size
        val target = newJsFloat32Array(total)
        if (total == 0) return target
        if (!supportsLinearMemoryBulkCopy) {
            for (i in 0 until total) {
                jsFloat32Set(target, i, source[i])
            }
            return target
        }
        val chunkSize = minOf(total, CHUNK_FLOATS)
        withScopedMemoryAllocator { allocator ->
            val ptr = allocator.allocate(chunkSize * Float.SIZE_BYTES)
            var offset = 0
            while (offset < total) {
                val count = minOf(chunkSize, total - offset)
                for (i in 0 until count) {
                    (ptr + i * Float.SIZE_BYTES).storeInt(source[offset + i].toRawBits())
                }
                copyLinearToJsFloat32(ptr.address.toInt(), target, offset, count)
                offset += count
            }
        }
        return target
    }

    fun toKotlinFloatArray(source: JsAny, expectedLength: Int): FloatArray {
        val actualLength = jsArrayLikeLength(source)
        requireInference(actualLength == expectedLength) {
            "Float32Array length $actualLength does not match expected $expectedLength"
        }
        val result = FloatArray(actualLength)
        if (actualLength == 0) return result
        if (!supportsLinearMemoryBulkCopy) {
            for (i in 0 until actualLength) {
                result[i] = jsFloat32Get(source, i)
            }
            return result
        }
        val chunkSize = minOf(actualLength, CHUNK_FLOATS)
        withScopedMemoryAllocator { allocator ->
            val ptr = allocator.allocate(chunkSize * Float.SIZE_BYTES)
            var offset = 0
            while (offset < actualLength) {
                val count = minOf(chunkSize, actualLength - offset)
                copyJsFloat32ToLinear(source, offset, ptr.address.toInt(), count)
                for (i in 0 until count) {
                    result[offset + i] = Float.fromBits((ptr + i * Float.SIZE_BYTES).loadInt())
                }
                offset += count
            }
        }
        return result
    }

    fun toJsUint8Array(source: ByteArray): JsAny {
        val total = source.size
        val target = newJsUint8Array(total)
        if (total == 0) return target
        if (!supportsLinearMemoryBulkCopy) {
            for (i in 0 until total) {
                jsUint8Set(target, i, source[i].toInt() and 0xFF)
            }
            return target
        }
        val chunkSize = minOf(total, CHUNK_BYTES)
        withScopedMemoryAllocator { allocator ->
            val ptr = allocator.allocate(chunkSize)
            var offset = 0
            while (offset < total) {
                val count = minOf(chunkSize, total - offset)
                for (i in 0 until count) {
                    (ptr + i).storeByte(source[offset + i])
                }
                copyLinearToJsUint8(ptr.address.toInt(), target, offset, count)
                offset += count
            }
        }
        return target
    }
}

@JsFun("() => typeof wasmExports !== 'undefined' && wasmExports?.memory?.buffer instanceof ArrayBuffer")
private external fun hasWasmMemory(): Boolean

@JsFun("() => new Uint16Array(new Uint8Array([1, 0]).buffer)[0] === 1")
private external fun isLittleEndian(): Boolean

@JsFun("(length) => new Float32Array(length)")
private external fun newJsFloat32Array(length: Int): JsAny

@JsFun("(length) => new Uint8Array(length)")
private external fun newJsUint8Array(length: Int): JsAny

@JsFun("(arr) => arr.length")
private external fun jsArrayLikeLength(arr: JsAny): Int

@JsFun("(arr, index, value) => { arr[index] = value; }")
private external fun jsFloat32Set(arr: JsAny, index: Int, value: Float)

@JsFun("(arr, index) => arr[index]")
private external fun jsFloat32Get(arr: JsAny, index: Int): Float

@JsFun("(arr, index, value) => { arr[index] = value; }")
private external fun jsUint8Set(arr: JsAny, index: Int, value: Int)

@JsFun(
    """
    (ptr, target, offset, count) => {
      target.set(new Float32Array(wasmExports.memory.buffer, ptr, count), offset);
    }
    """,
)
private external fun copyLinearToJsFloat32(ptr: Int, target: JsAny, offset: Int, count: Int)

@JsFun(
    """
    (source, offset, ptr, count) => {
      new Float32Array(wasmExports.memory.buffer, ptr, count).set(source.subarray(offset, offset + count));
    }
    """,
)
private external fun copyJsFloat32ToLinear(source: JsAny, offset: Int, ptr: Int, count: Int)

@JsFun(
    """
    (ptr, target, offset, count) => {
      target.set(new Uint8Array(wasmExports.memory.buffer, ptr, count), offset);
    }
    """,
)
private external fun copyLinearToJsUint8(ptr: Int, target: JsAny, offset: Int, count: Int)

@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class, kotlin.wasm.unsafe.UnsafeWasmMemoryApi::class)

package ie.redstar.onnx

import kotlin.js.JsAny
import kotlin.wasm.unsafe.MemoryAllocator
import kotlin.wasm.unsafe.Pointer
import kotlin.wasm.unsafe.withScopedMemoryAllocator

internal object WasmTypedArrayCopy {
    private const val CHUNK_ELEMENTS: Int = 16_384
    private const val CHUNK_BYTES: Int = CHUNK_ELEMENTS * Long.SIZE_BYTES

    private val supportsLinearMemoryBulkCopy: Boolean by lazy {
        hasWasmMemory() && isLittleEndian()
    }

    fun toJsFloat32Array(source: FloatArray): JsAny {
        val total = source.size
        val target = newJsFloat32Array(total)
        if (total == 0) return target
        if (!supportsLinearMemoryBulkCopy) {
            for (i in 0 until total) jsFloat32Set(target, i, source[i])
            return target
        }
        val chunkSize = minOf(total, CHUNK_ELEMENTS)
        withScopedMemoryAllocator { allocator ->
            val ptr = alignedAllocate(allocator, chunkSize * Float.SIZE_BYTES, Float.SIZE_BYTES)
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
        val actualLength = verifiedLength(source, expectedLength, "Float32Array")
        val result = FloatArray(actualLength)
        if (actualLength == 0) return result
        if (!supportsLinearMemoryBulkCopy) {
            for (i in 0 until actualLength) result[i] = jsFloat32Get(source, i)
            return result
        }
        val chunkSize = minOf(actualLength, CHUNK_ELEMENTS)
        withScopedMemoryAllocator { allocator ->
            val ptr = alignedAllocate(allocator, chunkSize * Float.SIZE_BYTES, Float.SIZE_BYTES)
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

    fun toJsInt64Array(source: LongArray): JsAny {
        val total = source.size
        val target = newJsBigInt64Array(total)
        if (total == 0) return target
        if (!supportsLinearMemoryBulkCopy) {
            for (i in 0 until total) {
                val value = source[i]
                jsBigInt64SetParts(target, i, value.toInt(), (value shr 32).toInt())
            }
            return target
        }
        val chunkSize = minOf(total, CHUNK_ELEMENTS)
        withScopedMemoryAllocator { allocator ->
            val ptr = alignedAllocate(allocator, chunkSize * Long.SIZE_BYTES, Long.SIZE_BYTES)
            var offset = 0
            while (offset < total) {
                val count = minOf(chunkSize, total - offset)
                for (i in 0 until count) {
                    (ptr + i * Long.SIZE_BYTES).storeLong(source[offset + i])
                }
                copyLinearToJsBigInt64(ptr.address.toInt(), target, offset, count)
                offset += count
            }
        }
        return target
    }

    fun toKotlinLongArray(source: JsAny, expectedLength: Int): LongArray {
        val actualLength = verifiedLength(source, expectedLength, "BigInt64Array")
        val result = LongArray(actualLength)
        if (actualLength == 0) return result
        if (!supportsLinearMemoryBulkCopy) {
            for (i in 0 until actualLength) {
                val lo = jsBigInt64GetLo(source, i).toLong() and LOW_MASK
                val hi = jsBigInt64GetHi(source, i).toLong() shl 32
                result[i] = hi or lo
            }
            return result
        }
        val chunkSize = minOf(actualLength, CHUNK_ELEMENTS)
        withScopedMemoryAllocator { allocator ->
            val ptr = alignedAllocate(allocator, chunkSize * Long.SIZE_BYTES, Long.SIZE_BYTES)
            var offset = 0
            while (offset < actualLength) {
                val count = minOf(chunkSize, actualLength - offset)
                copyJsBigInt64ToLinear(source, offset, ptr.address.toInt(), count)
                for (i in 0 until count) {
                    result[offset + i] = (ptr + i * Long.SIZE_BYTES).loadLong()
                }
                offset += count
            }
        }
        return result
    }

    fun toJsInt32Array(source: IntArray): JsAny {
        val total = source.size
        val target = newJsInt32Array(total)
        if (total == 0) return target
        if (!supportsLinearMemoryBulkCopy) {
            for (i in 0 until total) jsInt32Set(target, i, source[i])
            return target
        }
        val chunkSize = minOf(total, CHUNK_ELEMENTS)
        withScopedMemoryAllocator { allocator ->
            val ptr = alignedAllocate(allocator, chunkSize * Int.SIZE_BYTES, Int.SIZE_BYTES)
            var offset = 0
            while (offset < total) {
                val count = minOf(chunkSize, total - offset)
                for (i in 0 until count) {
                    (ptr + i * Int.SIZE_BYTES).storeInt(source[offset + i])
                }
                copyLinearToJsInt32(ptr.address.toInt(), target, offset, count)
                offset += count
            }
        }
        return target
    }

    fun toKotlinIntArray(source: JsAny, expectedLength: Int): IntArray {
        val actualLength = verifiedLength(source, expectedLength, "Int32Array")
        val result = IntArray(actualLength)
        if (actualLength == 0) return result
        if (!supportsLinearMemoryBulkCopy) {
            for (i in 0 until actualLength) result[i] = jsInt32Get(source, i)
            return result
        }
        val chunkSize = minOf(actualLength, CHUNK_ELEMENTS)
        withScopedMemoryAllocator { allocator ->
            val ptr = alignedAllocate(allocator, chunkSize * Int.SIZE_BYTES, Int.SIZE_BYTES)
            var offset = 0
            while (offset < actualLength) {
                val count = minOf(chunkSize, actualLength - offset)
                copyJsInt32ToLinear(source, offset, ptr.address.toInt(), count)
                for (i in 0 until count) {
                    result[offset + i] = (ptr + i * Int.SIZE_BYTES).loadInt()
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
            for (i in 0 until total) jsUint8Set(target, i, source[i].toInt() and BYTE_MASK)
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

    fun toKotlinByteArray(source: JsAny, expectedLength: Int): ByteArray {
        val actualLength = verifiedLength(source, expectedLength, "Uint8Array")
        val result = ByteArray(actualLength)
        if (actualLength == 0) return result
        if (!supportsLinearMemoryBulkCopy) {
            for (i in 0 until actualLength) result[i] = jsUint8Get(source, i).toByte()
            return result
        }
        val chunkSize = minOf(actualLength, CHUNK_BYTES)
        withScopedMemoryAllocator { allocator ->
            val ptr = allocator.allocate(chunkSize)
            var offset = 0
            while (offset < actualLength) {
                val count = minOf(chunkSize, actualLength - offset)
                copyJsUint8ToLinear(source, offset, ptr.address.toInt(), count)
                for (i in 0 until count) {
                    result[offset + i] = (ptr + i).loadByte()
                }
                offset += count
            }
        }
        return result
    }

    fun toJsBoolUint8Array(source: BooleanArray): JsAny =
        toJsUint8Array(ByteArray(source.size) { i -> if (source[i]) 1 else 0 })

    fun toKotlinBooleanArray(source: JsAny, expectedLength: Int): BooleanArray {
        val bytes = toKotlinByteArray(source, expectedLength)
        return BooleanArray(bytes.size) { i -> bytes[i] != 0.toByte() }
    }

    private const val BYTE_MASK: Int = 0xFF
    private const val LOW_MASK: Long = 0xFFFF_FFFFL
}

private fun verifiedLength(source: JsAny, expectedLength: Int, typeName: String): Int {
    val actualLength = jsArrayLikeLength(source)
    requireOnnx(actualLength == expectedLength) {
        "$typeName length $actualLength does not match expected $expectedLength"
    }
    return actualLength
}

private fun alignedAllocate(allocator: MemoryAllocator, bytes: Int, align: Int): Pointer {
    val raw = allocator.allocate(bytes + align - 1)
    val addr = raw.address.toInt()
    val alignedAddr = (addr + align - 1) and (align - 1).inv()
    return raw + (alignedAddr - addr)
}

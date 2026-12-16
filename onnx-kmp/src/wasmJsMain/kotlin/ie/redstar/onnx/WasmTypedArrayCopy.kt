@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class, kotlin.wasm.unsafe.UnsafeWasmMemoryApi::class)

package ie.redstar.onnx

import kotlin.js.JsAny
import kotlin.wasm.unsafe.MemoryAllocator
import kotlin.wasm.unsafe.Pointer
import kotlin.wasm.unsafe.withScopedMemoryAllocator

internal object WasmTypedArrayCopy {
    private const val BYTE_MASK: Int = 0xFF
    private const val LOW_MASK: Long = 0xFFFF_FFFFL

    fun toJsFloat32Array(source: FloatArray): JsAny {
        val target = newJsFloat32Array(source.size)
        return copyToJs(
            total = source.size,
            elemBytes = Float.SIZE_BYTES,
            target = target,
            fallbackSet = { i -> jsFloat32Set(target, i, source[i]) },
            storeElement = { ptr, i -> ptr.storeInt(source[i].toRawBits()) },
        )
    }

    fun toKotlinFloatArray(source: JsAny, expectedLength: Int): FloatArray {
        val result = FloatArray(expectedLength)
        copyFromJs(
            source = source,
            expectedLength = expectedLength,
            typeName = "Float32Array",
            elemBytes = Float.SIZE_BYTES,
            fallbackGet = { i -> result[i] = jsFloat32Get(source, i) },
            loadElement = { ptr, i -> result[i] = Float.fromBits(ptr.loadInt()) },
        )
        return result
    }

    fun toJsInt64Array(source: LongArray): JsAny {
        val target = newJsBigInt64Array(source.size)
        return copyToJs(
            total = source.size,
            elemBytes = Long.SIZE_BYTES,
            target = target,
            fallbackSet = { i ->
                val value = source[i]
                jsBigInt64SetParts(target, i, value.toInt(), (value shr 32).toInt())
            },
            storeElement = { ptr, i -> ptr.storeLong(source[i]) },
        )
    }

    fun toKotlinLongArray(source: JsAny, expectedLength: Int): LongArray {
        val result = LongArray(expectedLength)
        copyFromJs(
            source = source,
            expectedLength = expectedLength,
            typeName = "BigInt64Array",
            elemBytes = Long.SIZE_BYTES,
            fallbackGet = { i ->
                val lo = jsBigInt64GetLo(source, i).toLong() and LOW_MASK
                val hi = jsBigInt64GetHi(source, i).toLong() shl 32
                result[i] = hi or lo
            },
            loadElement = { ptr, i -> result[i] = ptr.loadLong() },
        )
        return result
    }

    fun toJsInt32Array(source: IntArray): JsAny {
        val target = newJsInt32Array(source.size)
        return copyToJs(
            total = source.size,
            elemBytes = Int.SIZE_BYTES,
            target = target,
            fallbackSet = { i -> jsIntSet(target, i, source[i]) },
            storeElement = { ptr, i -> ptr.storeInt(source[i]) },
        )
    }

    fun toKotlinIntArray(source: JsAny, expectedLength: Int): IntArray {
        val result = IntArray(expectedLength)
        copyFromJs(
            source = source,
            expectedLength = expectedLength,
            typeName = "Int32Array",
            elemBytes = Int.SIZE_BYTES,
            fallbackGet = { i -> result[i] = jsIntGet(source, i) },
            loadElement = { ptr, i -> result[i] = ptr.loadInt() },
        )
        return result
    }

    fun toJsUint8Array(source: ByteArray): JsAny {
        val target = newJsUint8Array(source.size)
        return copyToJs(
            total = source.size,
            elemBytes = Byte.SIZE_BYTES,
            target = target,
            fallbackSet = { i -> jsIntSet(target, i, source[i].toInt() and BYTE_MASK) },
            storeElement = { ptr, i -> ptr.storeByte(source[i]) },
        )
    }

    fun toKotlinByteArray(source: JsAny, expectedLength: Int): ByteArray {
        val result = ByteArray(expectedLength)
        copyFromJs(
            source = source,
            expectedLength = expectedLength,
            typeName = "Uint8Array",
            elemBytes = Byte.SIZE_BYTES,
            fallbackGet = { i -> result[i] = jsIntGet(source, i).toByte() },
            loadElement = { ptr, i -> result[i] = ptr.loadByte() },
        )
        return result
    }

    fun toJsBoolUint8Array(source: BooleanArray): JsAny {
        val target = newJsUint8Array(source.size)
        return copyToJs(
            total = source.size,
            elemBytes = Byte.SIZE_BYTES,
            target = target,
            fallbackSet = { i -> jsIntSet(target, i, if (source[i]) 1 else 0) },
            storeElement = { ptr, i -> ptr.storeByte(if (source[i]) 1 else 0) },
        )
    }

    fun toKotlinBooleanArray(source: JsAny, expectedLength: Int): BooleanArray {
        val result = BooleanArray(expectedLength)
        copyFromJs(
            source = source,
            expectedLength = expectedLength,
            typeName = "Uint8Array",
            elemBytes = Byte.SIZE_BYTES,
            fallbackGet = { i -> result[i] = jsIntGet(source, i) != 0 },
            loadElement = { ptr, i -> result[i] = ptr.loadByte() != 0.toByte() },
        )
        return result
    }
}

private const val CHUNK_ELEMENTS: Int = 16_384
private const val CHUNK_BYTES: Int = CHUNK_ELEMENTS * Long.SIZE_BYTES

private val supportsLinearMemoryBulkCopy: Boolean by lazy { hasWasmMemory() }

private inline fun copyToJs(
    total: Int,
    elemBytes: Int,
    target: JsAny,
    fallbackSet: (index: Int) -> Unit,
    storeElement: (ptr: Pointer, index: Int) -> Unit,
): JsAny {
    if (total == 0) return target
    if (!supportsLinearMemoryBulkCopy) {
        for (i in 0 until total) fallbackSet(i)
        return target
    }
    val chunkSize = minOf(total, if (elemBytes == 1) CHUNK_BYTES else CHUNK_ELEMENTS)
    withScopedMemoryAllocator { allocator ->
        val ptr = alignedAllocate(allocator, chunkSize * elemBytes, elemBytes)
        var offset = 0
        while (offset < total) {
            val count = minOf(chunkSize, total - offset)
            for (i in 0 until count) {
                storeElement(ptr + i * elemBytes, offset + i)
            }
            copyLinearBytesToJs(
                ptr.address.toInt(),
                target,
                (offset.toLong() * elemBytes).toDouble(),
                count * elemBytes,
            )
            offset += count
        }
    }
    return target
}

private inline fun copyFromJs(
    source: JsAny,
    expectedLength: Int,
    typeName: String,
    elemBytes: Int,
    fallbackGet: (index: Int) -> Unit,
    loadElement: (ptr: Pointer, index: Int) -> Unit,
) {
    val actualLength = verifiedLength(source, expectedLength, typeName)
    if (actualLength == 0) return
    if (!supportsLinearMemoryBulkCopy) {
        for (i in 0 until actualLength) fallbackGet(i)
        return
    }
    val chunkSize = minOf(actualLength, if (elemBytes == 1) CHUNK_BYTES else CHUNK_ELEMENTS)
    withScopedMemoryAllocator { allocator ->
        val ptr = alignedAllocate(allocator, chunkSize * elemBytes, elemBytes)
        var offset = 0
        while (offset < actualLength) {
            val count = minOf(chunkSize, actualLength - offset)
            copyJsBytesToLinear(
                source,
                (offset.toLong() * elemBytes).toDouble(),
                ptr.address.toInt(),
                count * elemBytes,
            )
            for (i in 0 until count) {
                loadElement(ptr + i * elemBytes, offset + i)
            }
            offset += count
        }
    }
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

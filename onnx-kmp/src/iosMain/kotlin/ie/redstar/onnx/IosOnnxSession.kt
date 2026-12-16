@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)

package ie.redstar.onnx

import ie.redstar.onnx.ios.cinterop.OnnxKmpInputTensor
import ie.redstar.onnx.ios.cinterop.OnnxKmpOutputTensor
import ie.redstar.onnx.ios.cinterop.OnnxKmpRunResult
import ie.redstar.onnx.ios.cinterop.onnx_kmp_close
import ie.redstar.onnx.ios.cinterop.onnx_kmp_get_inputs
import ie.redstar.onnx.ios.cinterop.onnx_kmp_get_outputs
import ie.redstar.onnx.ios.cinterop.onnx_kmp_run
import ie.redstar.onnx.ios.cinterop.onnx_kmp_run_result_free
import ie.redstar.onnx.ios.cinterop.onnx_kmp_tensor_info_list_free
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.MemScope
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.cstr
import kotlinx.cinterop.get
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.pointed
import kotlinx.cinterop.refTo
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.set
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.IO
import kotlinx.coroutines.withContext
import platform.Foundation.NSLock
import platform.posix.memcpy

internal class IosOnnxSession(
    private val handle: COpaquePointer,
) : OnnxSession {
    private val lock = NSLock()
    private var closed = false

    override val inputs: List<OnnxTensorInfo> = loadMetadata(handle, isInput = true)

    override val outputs: List<OnnxTensorInfo> = loadMetadata(handle, isInput = false)

    override suspend fun run(
        inputs: Map<String, OnnxTensor>,
        outputNames: List<String>,
    ): Map<String, OnnxTensor> {
        requireOnnx(outputNames.isNotEmpty()) { "At least one output tensor name is required" }
        return withContext(Dispatchers.IO) {
            lock.lock()
            try {
                if (closed) throw OnnxException("ONNX session is closed")
                executeRun(inputs, outputNames)
            } finally {
                lock.unlock()
            }
        }
    }

    override fun close() {
        lock.lock()
        try {
            if (closed) return
            closed = true
            onnx_kmp_close(handle.reinterpret())
        } finally {
            lock.unlock()
        }
    }

    private fun executeRun(
        inputs: Map<String, OnnxTensor>,
        outputNames: List<String>,
    ): Map<String, OnnxTensor> = memScoped {
        val cInputs = if (inputs.isEmpty()) null else allocArray<OnnxKmpInputTensor>(inputs.size)
        inputs.entries.forEachIndexed { index, (name, tensor) ->
            bindInput(cInputs!![index], name, tensor)
        }
        val cOutputNames = allocArray<CPointerVar<ByteVar>>(outputNames.size)
        for (index in outputNames.indices) {
            cOutputNames[index] = outputNames[index].cstr.ptr
        }
        val result = onnx_kmp_run(
            handle.reinterpret(),
            cInputs,
            inputs.size.toULong(),
            cOutputNames,
            outputNames.size.toULong(),
        ) ?: throw OnnxException("Cannot allocate ONNX inference result")
        defer { onnx_kmp_run_result_free(result) }
        decodeRunResult(result)
    }

    private fun MemScope.bindInput(spec: OnnxKmpInputTensor, name: String, tensor: OnnxTensor) {
        spec.name = name.cstr.ptr
        spec.rank = tensor.shape.size.toULong()
        spec.shape = if (tensor.shape.isEmpty()) null else tensor.shape.refTo(0).getPointer(this)
        when (tensor) {
            is OnnxTensor.Float32 -> {
                spec.element_type = ORT_FLOAT32
                spec.byte_length = (tensor.values.size.toLong() * Float.SIZE_BYTES).toULong()
                spec.data = if (tensor.values.isEmpty()) null else tensor.values.refTo(0).getPointer(this)
            }
            is OnnxTensor.Int64 -> {
                spec.element_type = ORT_INT64
                spec.byte_length = (tensor.values.size.toLong() * Long.SIZE_BYTES).toULong()
                spec.data = if (tensor.values.isEmpty()) null else tensor.values.refTo(0).getPointer(this)
            }
            is OnnxTensor.Int32 -> {
                spec.element_type = ORT_INT32
                spec.byte_length = (tensor.values.size.toLong() * Int.SIZE_BYTES).toULong()
                spec.data = if (tensor.values.isEmpty()) null else tensor.values.refTo(0).getPointer(this)
            }
            is OnnxTensor.UInt8 -> {
                spec.element_type = ORT_UINT8
                spec.byte_length = tensor.values.size.toULong()
                spec.data = if (tensor.values.isEmpty()) null else tensor.values.refTo(0).getPointer(this)
            }
            is OnnxTensor.Bool -> {
                val encoded = ByteArray(tensor.values.size) { i -> if (tensor.values[i]) 1 else 0 }
                spec.element_type = ORT_BOOL
                spec.byte_length = encoded.size.toULong()
                spec.data = if (encoded.isEmpty()) null else encoded.refTo(0).getPointer(this)
            }
        }
    }

    private fun decodeRunResult(result: CPointer<OnnxKmpRunResult>): Map<String, OnnxTensor> {
        val pointed = result.pointed
        pointed.error?.let { throw OnnxException("ONNX Runtime inference failed: ${it.toKString()}") }
        val count = pointed.count.toInt()
        val tensors = requireOnnxNotNull(pointed.tensors) {
            "ONNX Runtime returned no output tensors"
        }
        val outputMap = LinkedHashMap<String, OnnxTensor>(count)
        for (i in 0 until count) {
            val cTensor = tensors[i]
            val name = requireOnnxNotNull(cTensor.name?.toKString()) {
                "Output tensor $i has no name"
            }
            outputMap[name] = decodeOutputTensor(name, cTensor)
        }
        return outputMap
    }

    private fun decodeOutputTensor(name: String, cTensor: OnnxKmpOutputTensor): OnnxTensor {
        val shape = LongArray(cTensor.rank.toInt()) { cTensor.shape!![it] }
        val elemCount = validatedConcreteElementCount(name, shape)
        val byteLen = cTensor.byte_length
        val src = if (elemCount > 0) {
            requireOnnxNotNull(cTensor.data) { "Missing data buffer for output '$name'" }
        } else {
            null
        }
        return when (cTensor.element_type) {
            ORT_FLOAT32 -> {
                requireOnnx(byteLen == (elemCount.toLong() * Float.SIZE_BYTES).toULong()) {
                    "Output tensor '$name' byte size mismatch"
                }
                val values = FloatArray(elemCount)
                if (elemCount > 0) values.usePinned { memcpy(it.addressOf(0), src, byteLen) }
                OnnxTensor.Float32(values, shape)
            }
            ORT_INT64 -> {
                requireOnnx(byteLen == (elemCount.toLong() * Long.SIZE_BYTES).toULong()) {
                    "Output tensor '$name' byte size mismatch"
                }
                val values = LongArray(elemCount)
                if (elemCount > 0) values.usePinned { memcpy(it.addressOf(0), src, byteLen) }
                OnnxTensor.Int64(values, shape)
            }
            ORT_INT32 -> {
                requireOnnx(byteLen == (elemCount.toLong() * Int.SIZE_BYTES).toULong()) {
                    "Output tensor '$name' byte size mismatch"
                }
                val values = IntArray(elemCount)
                if (elemCount > 0) values.usePinned { memcpy(it.addressOf(0), src, byteLen) }
                OnnxTensor.Int32(values, shape)
            }
            ORT_UINT8 -> {
                requireOnnx(byteLen == elemCount.toULong()) {
                    "Output tensor '$name' byte size mismatch"
                }
                val values = ByteArray(elemCount)
                if (elemCount > 0) values.usePinned { memcpy(it.addressOf(0), src, byteLen) }
                OnnxTensor.UInt8(values, shape)
            }
            ORT_BOOL -> {
                requireOnnx(byteLen == elemCount.toULong()) {
                    "Output tensor '$name' byte size mismatch"
                }
                val bytes = ByteArray(elemCount)
                if (elemCount > 0) bytes.usePinned { memcpy(it.addressOf(0), src, byteLen) }
                OnnxTensor.Bool(BooleanArray(elemCount) { bytes[it] != 0.toByte() }, shape)
            }
            else -> throw OnnxException("Unsupported output tensor type ${cTensor.element_type} for '$name'")
        }
    }

    private companion object {
        const val ORT_FLOAT32 = 1
        const val ORT_UINT8 = 2
        const val ORT_INT32 = 6
        const val ORT_INT64 = 7
        const val ORT_BOOL = 9

        fun loadMetadata(handle: COpaquePointer, isInput: Boolean): List<OnnxTensorInfo> {
            val listPtr = if (isInput) {
                onnx_kmp_get_inputs(handle.reinterpret())
            } else {
                onnx_kmp_get_outputs(handle.reinterpret())
            }
            if (listPtr == null) {
                onnx_kmp_close(handle.reinterpret())
                throw OnnxException("Cannot allocate ONNX tensor metadata list")
            }
            return try {
                val pointed = listPtr.pointed
                requireOnnx(pointed.error == null) {
                    "Failed to inspect ONNX tensor metadata: ${pointed.error!!.toKString()}"
                }
                val count = pointed.count.toInt()
                val items = pointed.items
                List(count) { index ->
                    val item = items!![index]
                    val name = item.name?.toKString() ?: "tensor_$index"
                    val rank = item.rank.toInt()
                    val shape = LongArray(rank) { d ->
                        val dim = item.shape!![d]
                        if (dim < 0L) -1L else dim
                    }
                    OnnxTensorInfo(name, mapElementType(item.element_type), shape)
                }
            } catch (error: OnnxException) {
                onnx_kmp_close(handle.reinterpret())
                throw error
            } finally {
                onnx_kmp_tensor_info_list_free(listPtr)
            }
        }

        // Values match ONNXTensorElementDataType in onnxruntime_c_api.h.
        @Suppress("CyclomaticComplexMethod")
        fun mapElementType(code: Int): OnnxElementType = when (code) {
            ORT_FLOAT32 -> OnnxElementType.FLOAT32
            ORT_UINT8 -> OnnxElementType.UINT8
            3 -> OnnxElementType.INT8
            4 -> OnnxElementType.UINT16
            5 -> OnnxElementType.INT16
            ORT_INT32 -> OnnxElementType.INT32
            ORT_INT64 -> OnnxElementType.INT64
            8 -> OnnxElementType.STRING
            ORT_BOOL -> OnnxElementType.BOOL
            10 -> OnnxElementType.FLOAT16
            11 -> OnnxElementType.FLOAT64
            12 -> OnnxElementType.UINT32
            13 -> OnnxElementType.UINT64
            else -> OnnxElementType.UNKNOWN
        }
    }
}

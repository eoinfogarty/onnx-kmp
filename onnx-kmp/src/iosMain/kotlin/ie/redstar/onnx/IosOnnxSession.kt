@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)

package ie.redstar.onnx

import ie.redstar.onnx.ios.cinterop.OnnxKmpInputTensor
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
import platform.posix.memcpy

internal class IosOnnxSession(
    private val handle: COpaquePointer,
    private val maxOutputElements: Int,
) : SerializedOnnxSession(Dispatchers.IO) {
    override val inputs: List<OnnxTensorInfo> = loadMetadata(handle, isInput = true)

    override val outputs: List<OnnxTensorInfo> = loadMetadata(handle, isInput = false)

    override suspend fun release() = onnx_kmp_close(handle.reinterpret())

    override suspend fun executeRun(
        inputs: Map<String, FloatTensor>,
        outputNames: List<String>,
    ): Map<String, FloatTensor> = memScoped {
        // refTo pins each non-empty array for this scope, including on failure.
        val cInputs = if (inputs.isEmpty()) null else allocArray<OnnxKmpInputTensor>(inputs.size)
        inputs.entries.forEachIndexed { index, (name, tensor) ->
            val spec = cInputs!![index]
            spec.name = name.cstr.ptr
            spec.data_count = tensor.values.size.toULong()
            spec.data = if (tensor.values.isEmpty()) null else tensor.values.refTo(0).getPointer(this)
            spec.rank = tensor.shape.size.toULong()
            spec.shape = if (tensor.shape.isEmpty()) null else tensor.shape.refTo(0).getPointer(this)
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
            maxOutputElements.toULong(),
        ) ?: throw OnnxInferenceException("Cannot allocate ONNX inference result")
        defer { onnx_kmp_run_result_free(result) }
        decodeRunResult(result)
    }

    private fun decodeRunResult(result: CPointer<OnnxKmpRunResult>): Map<String, FloatTensor> {
        val pointed = result.pointed
        pointed.error?.let { throw OnnxInferenceException("ONNX Runtime inference failed: ${it.toKString()}") }
        val count = pointed.count.toInt()
        val tensors = requireInferenceNotNull(pointed.tensors) {
            "ONNX Runtime returned no output tensors"
        }
        val outputMap = LinkedHashMap<String, FloatTensor>(count)
        for (i in 0 until count) {
            val cTensor = tensors[i]
            val name = requireInferenceNotNull(cTensor.name?.toKString()) {
                "Output tensor $i has no name"
            }
            val shape = LongArray(cTensor.rank.toInt()) { cTensor.shape!![it] }
            val elemCount = validatedConcreteElementCount(name, shape, maxOutputElements)
            requireInference(cTensor.data_count == elemCount.toULong()) {
                "Output tensor '$name' size does not match its shape"
            }
            val values = FloatArray(elemCount)
            if (elemCount > 0) {
                val src = requireInferenceNotNull(cTensor.data) {
                    "Missing data buffer for output '$name'"
                }
                values.usePinned { dst ->
                    memcpy(dst.addressOf(0), src, (elemCount.toLong() * Float.SIZE_BYTES).toULong())
                }
            }
            outputMap[name] = FloatTensor(values, shape)
        }
        return outputMap
    }

    private companion object {
        fun loadMetadata(handle: COpaquePointer, isInput: Boolean): List<OnnxTensorInfo> {
            val listPtr = if (isInput) {
                onnx_kmp_get_inputs(handle.reinterpret())
            } else {
                onnx_kmp_get_outputs(handle.reinterpret())
            }
            if (listPtr == null) {
                onnx_kmp_close(handle.reinterpret())
                throw OnnxInferenceException("Cannot allocate ONNX tensor metadata list")
            }
            return try {
                val pointed = listPtr.pointed
                requireInference(pointed.error == null) {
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
            1 -> OnnxElementType.FLOAT32
            2 -> OnnxElementType.UINT8
            3 -> OnnxElementType.INT8
            4 -> OnnxElementType.UINT16
            5 -> OnnxElementType.INT16
            6 -> OnnxElementType.INT32
            7 -> OnnxElementType.INT64
            8 -> OnnxElementType.STRING
            9 -> OnnxElementType.BOOL
            10 -> OnnxElementType.FLOAT16
            11 -> OnnxElementType.FLOAT64
            12 -> OnnxElementType.UINT32
            13 -> OnnxElementType.UINT64
            else -> OnnxElementType.UNKNOWN
        }
    }
}

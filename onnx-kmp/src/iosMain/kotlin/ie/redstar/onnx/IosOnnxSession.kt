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
import kotlinx.cinterop.Pinned
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.cstr
import kotlinx.cinterop.get
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.pin
import kotlinx.cinterop.pointed
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.set
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.IO
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import platform.posix.memcpy

internal class IosOnnxSession(
    handle: COpaquePointer,
    private val maxOutputElements: Int,
) : OnnxSession {
    private val mutex = Mutex()
    private var sessionHandle: COpaquePointer? = handle

    override val inputs: List<OnnxTensorInfo> = loadMetadata(handle, isInput = true)

    override val outputs: List<OnnxTensorInfo> = loadMetadata(handle, isInput = false)

    override suspend fun run(
        inputs: Map<String, FloatTensor>,
        outputNames: List<String>,
    ): Map<String, FloatTensor> {
        if (outputNames.isEmpty()) {
            throw OnnxInferenceException("At least one output tensor name is required")
        }
        return withContext(Dispatchers.IO) {
            mutex.withLock {
                val active = sessionHandle ?: throw OnnxSessionClosedException()
                executeRun(active, inputs, outputNames)
            }
        }
    }

    override suspend fun close() {
        withContext(NonCancellable + Dispatchers.IO) {
            mutex.withLock {
                sessionHandle?.let { onnx_kmp_close(it.reinterpret()) }
                sessionHandle = null
            }
        }
    }

    private fun executeRun(
        active: COpaquePointer,
        inputs: Map<String, FloatTensor>,
        outputNames: List<String>,
    ): Map<String, FloatTensor> {
        val entries = inputs.entries.toList()
        val pinnedData = ArrayList<Pinned<FloatArray>>(entries.size)
        val pinnedShapes = ArrayList<Pinned<LongArray>>(entries.size)
        return try {
            memScoped {
                val cInputs: CPointer<OnnxKmpInputTensor>? = if (entries.isEmpty()) {
                    null
                } else {
                    allocArray<OnnxKmpInputTensor>(entries.size).also { array ->
                        for (i in entries.indices) {
                            val (name, tensor) = entries[i]
                            array[i].name = name.cstr.ptr
                            array[i].data_count = tensor.values.size.toULong()
                            array[i].data = if (tensor.values.isNotEmpty()) {
                                val p = tensor.values.pin()
                                pinnedData.add(p)
                                p.addressOf(0)
                            } else {
                                null
                            }
                            array[i].rank = tensor.shape.size.toULong()
                            array[i].shape = if (tensor.shape.isNotEmpty()) {
                                val p = tensor.shape.pin()
                                pinnedShapes.add(p)
                                p.addressOf(0)
                            } else {
                                null
                            }
                        }
                    }
                }
                val cOutputNames = allocArray<CPointerVar<ByteVar>>(outputNames.size)
                for (index in outputNames.indices) {
                    cOutputNames[index] = outputNames[index].cstr.ptr
                }
                val result = onnx_kmp_run(
                    active.reinterpret(),
                    cInputs,
                    entries.size.toULong(),
                    cOutputNames,
                    outputNames.size.toULong(),
                    maxOutputElements.toULong(),
                ) ?: throw OnnxInferenceException("Cannot allocate ONNX inference result")
                try {
                    decodeRunResult(result)
                } finally {
                    onnx_kmp_run_result_free(result)
                }
            }
        } finally {
            pinnedData.forEach { it.unpin() }
            pinnedShapes.forEach { it.unpin() }
        }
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
            val elemCountLong = cTensor.data_count.toLong()
            requireInference(elemCountLong <= maxOutputElements.toLong()) {
                "Output tensor '$name' exceeds maxOutputElements ($maxOutputElements)"
            }
            val elemCount = elemCountLong.toInt()
            val rank = cTensor.rank.toInt()
            val shape = LongArray(rank) { dimIdx ->
                val d = cTensor.shape!![dimIdx]
                requireInference(d >= 0L) {
                    "Concrete output tensor '$name' has negative dimension $d"
                }
                d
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

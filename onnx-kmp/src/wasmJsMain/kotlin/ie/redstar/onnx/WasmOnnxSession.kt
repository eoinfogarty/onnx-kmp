@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package ie.redstar.onnx

import kotlin.js.JsAny
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

internal class WasmOnnxSession(
    private val worker: OnnxWorkerHandle,
    private val options: OnnxSessionOptions,
) : OnnxSession {
    private val mutex = Mutex()
    private var closed = false
    private var pending: CompletableDeferred<JsAny?>? = null
    private var messageId = 0
    private var workerFailure: String? = null

    override var inputs: List<OnnxTensorInfo> = emptyList()
        private set
    override var outputs: List<OnnxTensorInfo> = emptyList()
        private set

    init {
        worker.setCallbacks(
            onMessage = { id, payload, error ->
                if (id != messageId) return@setCallbacks
                if (error == null) {
                    pending?.complete(payload)
                } else {
                    pending?.completeExceptionally(OnnxException(error))
                }
            },
            onError = { message ->
                workerFailure = message
                pending?.completeExceptionally(OnnxException(message))
            },
        )
    }

    suspend fun initialize(
        bytes: ByteArray? = null,
        modelUrl: String? = null,
        ortAssetBaseUrl: String? = null,
    ) {
        val response = sendRequest { worker.postInit(it, bytes, modelUrl, options, ortAssetBaseUrl) }
            ?: throw OnnxException("ONNX Web Worker returned empty initialization payload")
        inputs = decodeMetadata(jsProp(response, "inputs"))
        outputs = decodeMetadata(jsProp(response, "outputs"))
    }

    override suspend fun run(
        inputs: Map<String, OnnxTensor>,
        outputNames: List<String>,
    ): Map<String, OnnxTensor> {
        requireOnnx(outputNames.isNotEmpty()) { "At least one output tensor name is required" }
        return mutex.withLock {
            if (closed) throw OnnxException("ONNX session is closed")
            // Hold the session lock until the worker settles even if the caller cancels.
            val payload = withContext(NonCancellable) {
                sendRequest { worker.postRun(it, inputs, outputNames) }
            } ?: throw OnnxException("ONNX Web Worker returned empty inference payload")
            decodeOutputs(payload)
        }
    }

    override fun close() {
        if (closed) return
        closed = true
        val activePending = pending
        pending = null
        worker.terminate()
        activePending?.completeExceptionally(OnnxException("ONNX session is closed"))
    }

    @Suppress("TooGenericExceptionCaught")
    private suspend fun sendRequest(dispatch: (Int) -> Unit): JsAny? {
        requireOnnx(!closed) { "ONNX session is closed" }
        requireOnnx(workerFailure == null) { workerFailure.orEmpty() }
        val reply = CompletableDeferred<JsAny?>()
        pending = reply
        try {
            dispatch(++messageId)
            return reply.await()
        } catch (error: Throwable) {
            if (error is OnnxException || error is CancellationException) throw error
            throw OnnxException("Failed to post message to ONNX Web Worker", error)
        } finally {
            if (pending === reply) pending = null
        }
    }

    private fun decodeMetadata(array: JsAny?): List<OnnxTensorInfo> {
        val count = jsListLength(array)
        return List(count) { index ->
            val item = jsListGet(array!!, index)
            val name = jsStringProp(item, "name").ifBlank { "tensor_$index" }
            val elementType = jsStringProp(item, "elementType")
            val type = OnnxElementType.entries.firstOrNull { it.name.equals(elementType, ignoreCase = true) }
                ?: OnnxElementType.UNKNOWN
            val shapeArr = jsProp(item, "shape")
            val rank = jsListLength(shapeArr)
            val shape = LongArray(rank) { d ->
                val raw = jsNumberAt(shapeArr!!, d).toLong()
                if (raw < 0L) -1L else raw
            }
            OnnxTensorInfo(name, type, shape)
        }
    }

    private fun decodeOutputs(payload: JsAny): Map<String, OnnxTensor> {
        val outputsArr = jsProp(payload, "outputs")
        val count = jsListLength(outputsArr)
        val result = LinkedHashMap<String, OnnxTensor>(count)
        for (i in 0 until count) {
            val item = jsListGet(outputsArr!!, i)
            val name = jsStringProp(item, "name")
            val elemType = jsStringProp(item, "elementType")
            val shapeArr = jsProp(item, "shape")
            val rank = jsListLength(shapeArr)
            val shape = LongArray(rank) { d -> jsNumberAt(shapeArr!!, d).toLong() }
            val expectedCount = validatedConcreteElementCount(name, shape)
            val jsData = jsProp(item, "data")
                ?: throw OnnxException("Missing data array for output '$name'")
            result[name] = decodeOutputTensor(elemType, jsData, expectedCount, shape, name)
        }
        return result
    }

    private fun decodeOutputTensor(
        elemType: String,
        jsData: JsAny,
        expectedCount: Int,
        shape: LongArray,
        name: String,
    ): OnnxTensor = when (elemType) {
        "float32" -> OnnxTensor.Float32(WasmTypedArrayCopy.toKotlinFloatArray(jsData, expectedCount), shape)
        "int64" -> OnnxTensor.Int64(WasmTypedArrayCopy.toKotlinLongArray(jsData, expectedCount), shape)
        "int32" -> OnnxTensor.Int32(WasmTypedArrayCopy.toKotlinIntArray(jsData, expectedCount), shape)
        "uint8" -> OnnxTensor.UInt8(WasmTypedArrayCopy.toKotlinByteArray(jsData, expectedCount), shape)
        "bool" -> OnnxTensor.Bool(WasmTypedArrayCopy.toKotlinBooleanArray(jsData, expectedCount), shape)
        else -> throw OnnxException("Unsupported output tensor type '$elemType' for '$name'")
    }
}

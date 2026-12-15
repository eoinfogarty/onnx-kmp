@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package ie.redstar.onnx

import kotlin.js.JsAny
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

internal class WasmOnnxSession(
    private val worker: OnnxWorkerHandle,
    private val options: OnnxSessionOptions,
) : SerializedOnnxSession() {
    // Initialization precedes publication, then run and close share the session lock.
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
                    pending?.completeExceptionally(OnnxInferenceException(error))
                }
            },
            onError = { message ->
                workerFailure = message
                pending?.completeExceptionally(OnnxInferenceException(message))
            },
        )
    }

    suspend fun initialize(source: OnnxModelSource) {
        val response = sendRequest { worker.postInit(it, source, options) }
            ?: throw OnnxInferenceException("ONNX Web Worker returned empty initialization payload")
        inputs = decodeMetadata(jsProp(response, "inputs"))
        outputs = decodeMetadata(jsProp(response, "outputs"))
    }

    override suspend fun executeRun(
        inputs: Map<String, FloatTensor>,
        outputNames: List<String>,
    ): Map<String, FloatTensor> {
        // Hold the session lock until the worker settles even if the caller cancels.
        val payload = withContext(NonCancellable) {
            sendRequest { worker.postRun(it, inputs, outputNames, options.maxOutputElements) }
        } ?: throw OnnxInferenceException("ONNX Web Worker returned empty inference payload")
        return decodeOutputs(payload)
    }

    override suspend fun release() {
        try {
            if (workerFailure == null) {
                withTimeoutOrNull(CLOSE_TIMEOUT_MS) { sendRequest(worker::postClose) }
            }
        } catch (_: OnnxException) {
            // Terminate even when the close handshake fails.
        } finally {
            worker.terminate()
        }
    }

    @Suppress("TooGenericExceptionCaught")
    private suspend fun sendRequest(dispatch: (Int) -> Unit): JsAny? {
        requireInference(workerFailure == null) { workerFailure.orEmpty() }
        val reply = CompletableDeferred<JsAny?>()
        pending = reply
        try {
            dispatch(++messageId)
            return reply.await()
        } catch (error: Throwable) {
            if (error is OnnxException || error is CancellationException) throw error
            throw OnnxInferenceException("Failed to post message to ONNX Web Worker", error)
        } finally {
            pending = null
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

    private fun decodeOutputs(payload: JsAny): Map<String, FloatTensor> {
        val outputsArr = jsProp(payload, "outputs")
        val count = jsListLength(outputsArr)
        val result = LinkedHashMap<String, FloatTensor>(count)
        for (i in 0 until count) {
            val item = jsListGet(outputsArr!!, i)
            val name = jsStringProp(item, "name")
            val shapeArr = jsProp(item, "shape")
            val rank = jsListLength(shapeArr)
            val shape = LongArray(rank) { d -> jsNumberAt(shapeArr!!, d).toLong() }
            val expectedCount = validatedConcreteElementCount(name, shape, options.maxOutputElements)
            val jsData = jsProp(item, "data")
                ?: throw OnnxInferenceException("Missing data array for output '$name'")
            val floats = WasmTypedArrayCopy.toKotlinFloatArray(jsData, expectedCount)
            result[name] = FloatTensor(floats, shape)
        }
        return result
    }

    private companion object {
        const val CLOSE_TIMEOUT_MS: Long = 2_000L
    }
}

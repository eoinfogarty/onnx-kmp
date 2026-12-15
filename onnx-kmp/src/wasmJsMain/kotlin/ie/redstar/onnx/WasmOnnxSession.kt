@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package ie.redstar.onnx

import kotlin.js.JsAny
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

internal class WasmOnnxSession internal constructor(
    private val worker: OnnxWorkerHandle,
    private val maxOutputElements: Int,
) : OnnxSession {
    private val mutex = Mutex()
    private val pending = LinkedHashMap<Int, CompletableDeferred<JsAny?>>()
    private var nextMessageId = 1
    private var closed = false
    private var workerFailedMessage: String? = null

    private var _inputs: List<OnnxTensorInfo> = emptyList()
    private var _outputs: List<OnnxTensorInfo> = emptyList()

    override val inputs: List<OnnxTensorInfo>
        get() = _inputs

    override val outputs: List<OnnxTensorInfo>
        get() = _outputs

    init {
        worker.setCallbacks(
            onMessage = { id, payload, error ->
                val deferred = pending.remove(id) ?: return@setCallbacks
                if (error != null) {
                    deferred.completeExceptionally(OnnxInferenceException(error))
                } else {
                    deferred.complete(payload)
                }
            },
            onError = { message ->
                failAllPending(message)
            },
        )
    }

    internal suspend fun initialize(
        source: OnnxModelSource,
        options: OnnxSessionOptions,
        baseUrlProvider: () -> String? = ::browserBaseUrl,
    ) {
        val resolvedBase = baseUrlProvider()
        val resolvedAssetBase = options.webOrtAssetBaseUrl?.let { resolveBrowserUrl(it, resolvedBase) }
        val (kind, bytes, url) = when (source) {
            is OnnxModelSource.Bytes -> Triple("bytes", WasmTypedArrayCopy.toJsUint8Array(source.bytes), null)
            is OnnxModelSource.WebUrl -> Triple("url", null, resolveBrowserUrl(source.url, resolvedBase))
            is OnnxModelSource.FilePath ->
                throw OnnxUnavailableException("OnnxModelSource.FilePath is not supported on Web")
        }
        val response = sendRequest { reqId, handle ->
            handle.postInit(
                id = reqId,
                sourceKind = kind,
                modelBytes = bytes,
                modelUrl = url,
                intraOpNumThreads = options.intraOpNumThreads,
                interOpNumThreads = options.interOpNumThreads,
                webOrtAssetBaseUrl = resolvedAssetBase,
            )
        } ?: throw OnnxInferenceException("ONNX Web Worker returned empty initialization payload")

        _inputs = decodeMetadata(jsProp(response, "inputs"))
        _outputs = decodeMetadata(jsProp(response, "outputs"))
    }

    override suspend fun run(
        inputs: Map<String, FloatTensor>,
        outputNames: List<String>,
    ): Map<String, FloatTensor> {
        if (outputNames.isEmpty()) {
            throw OnnxInferenceException("At least one output tensor name is required")
        }
        return mutex.withLock {
            if (closed) {
                throw OnnxSessionClosedException()
            }
            requireInference(workerFailedMessage == null) { workerFailedMessage!! }
            val inputList = inputs.entries.map { it.key to it.value }
            // Keep session ownership across suspension until the worker settles or errors.
            val payload = requireInferenceNotNull(
                withContext(NonCancellable) {
                    sendRequest { reqId, handle ->
                        handle.postRun(
                            id = reqId,
                            inputs = inputList,
                            outputNames = outputNames,
                            maxOutputElements = maxOutputElements,
                        )
                    }
                },
            ) { "ONNX Web Worker returned empty inference payload" }
            decodeOutputs(payload)
        }
    }

    override suspend fun close() {
        withContext(NonCancellable) {
            mutex.withLock {
                if (closed) return@withLock
                closed = true
                try {
                    if (workerFailedMessage == null) {
                        withTimeoutOrNull(CLOSE_TIMEOUT_MS) {
                            sendCloseIfAlive()
                        }
                    }
                } finally {
                    failAllPending("ONNX session is closed")
                    worker.terminate()
                }
            }
        }
    }

    private suspend fun sendCloseIfAlive() {
        try {
            sendRequest { reqId, handle -> handle.postClose(reqId) }
        } catch (_: OnnxException) {
            // Worker is terminated in finally regardless of close handshake outcome.
        }
    }

    @Suppress("TooGenericExceptionCaught")
    private suspend fun sendRequest(dispatch: (Int, OnnxWorkerHandle) -> Unit): JsAny? {
        requireInference(workerFailedMessage == null) { workerFailedMessage!! }
        val id = nextMessageId++
        val deferred = CompletableDeferred<JsAny?>()
        pending[id] = deferred
        try {
            dispatch(id, worker)
        } catch (error: Throwable) {
            pending.remove(id)
            if (error is OnnxException) throw error
            throw OnnxInferenceException("Failed to post message to ONNX Web Worker", error)
        }
        return deferred.await()
    }

    private fun failAllPending(message: String) {
        if (workerFailedMessage == null && !closed) {
            workerFailedMessage = message
        }
        val entries = pending.values.toList()
        pending.clear()
        val cause = if (closed) OnnxSessionClosedException() else OnnxInferenceException(message)
        for (entry in entries) {
            entry.completeExceptionally(cause)
        }
    }

    private fun decodeMetadata(array: JsAny?): List<OnnxTensorInfo> {
        val count = jsListLength(array)
        return List(count) { index ->
            val item = jsListGet(array!!, index)
            val name = jsStringProp(item, "name").ifBlank { "tensor_$index" }
            val type = mapElementType(jsStringProp(item, "elementType"))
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
            val expectedCount = validatedConcreteElementCount(name, shape, maxOutputElements)
            val jsData = jsProp(item, "data")
                ?: throw OnnxInferenceException("Missing data array for output '$name'")
            val floats = WasmTypedArrayCopy.toKotlinFloatArray(jsData, expectedCount)
            result[name] = FloatTensor(floats, shape)
        }
        return result
    }

    private companion object {
        const val CLOSE_TIMEOUT_MS: Long = 2_000L

        @Suppress("CyclomaticComplexMethod")
        fun mapElementType(name: String): OnnxElementType = when (name) {
            "float32" -> OnnxElementType.FLOAT32
            "float16" -> OnnxElementType.FLOAT16
            "float64" -> OnnxElementType.FLOAT64
            "int8" -> OnnxElementType.INT8
            "uint8" -> OnnxElementType.UINT8
            "int16" -> OnnxElementType.INT16
            "uint16" -> OnnxElementType.UINT16
            "int32" -> OnnxElementType.INT32
            "uint32" -> OnnxElementType.UINT32
            "int64" -> OnnxElementType.INT64
            "uint64" -> OnnxElementType.UINT64
            "bool" -> OnnxElementType.BOOL
            "string" -> OnnxElementType.STRING
            else -> OnnxElementType.UNKNOWN
        }
    }
}

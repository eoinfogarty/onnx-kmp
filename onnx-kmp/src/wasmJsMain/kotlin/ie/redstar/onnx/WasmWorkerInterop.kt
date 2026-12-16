@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package ie.redstar.onnx

import kotlin.js.JsAny

private const val MAX_JS_SAFE_INTEGER = 9_007_199_254_740_991L

internal interface OnnxWorkerHandle {
    fun setCallbacks(
        onMessage: (id: Int, payload: JsAny?, error: String?) -> Unit,
        onError: (String) -> Unit,
    )

    fun postInit(
        id: Int,
        bytes: ByteArray?,
        modelUrl: String?,
        options: OnnxSessionOptions,
        ortAssetBaseUrl: String?,
    )

    fun postRun(
        id: Int,
        inputs: Map<String, OnnxTensor>,
        outputNames: List<String>,
    )

    fun terminate()
}

internal class BrowserOnnxWorkerHandle : OnnxWorkerHandle {
    private val worker: JsAny = createOnnxWorker()

    override fun setCallbacks(
        onMessage: (id: Int, payload: JsAny?, error: String?) -> Unit,
        onError: (String) -> Unit,
    ) {
        installOnnxWorkerCallbacks(worker, onMessage, onError)
    }

    override fun postInit(
        id: Int,
        bytes: ByteArray?,
        modelUrl: String?,
        options: OnnxSessionOptions,
        ortAssetBaseUrl: String?,
    ) {
        val base = browserBaseUrl()
        val resolvedAssetBase = ortAssetBaseUrl?.let { resolveBrowserUrl(it, base) }
        val resolvedModelUrl = modelUrl?.let { resolveBrowserUrl(it, base) }
        val threads = options.intraOpNumThreads ?: 1
        val ep = if (options.executionProvider == OnnxExecutionProvider.AUTO) "auto" else "cpu"
        val jsBytes = bytes?.let(WasmTypedArrayCopy::toJsUint8Array)
        postWorkerInit(worker, id, jsBytes, resolvedModelUrl, threads, resolvedAssetBase, ep)
    }

    override fun postRun(
        id: Int,
        inputs: Map<String, OnnxTensor>,
        outputNames: List<String>,
    ) {
        val jsInputs = newJsArray()
        val transfer = newJsArray()
        for ((name, tensor) in inputs) {
            val (typeName, jsData) = encodeTensor(tensor)
            val jsShape = newJsArray()
            for (dim in tensor.shape) {
                requireOnnx(dim <= MAX_JS_SAFE_INTEGER) {
                    "Tensor dimension $dim exceeds JavaScript safe integer range"
                }
                pushJsNumber(jsShape, dim.toDouble())
            }
            pushJsInputSpec(jsInputs, transfer, name, typeName, jsData, jsShape)
        }
        val jsOutputNames = newJsArray()
        for (name in outputNames) {
            pushJsString(jsOutputNames, name)
        }
        postWorkerRun(worker, id, jsInputs, jsOutputNames, transfer)
    }

    override fun terminate() {
        terminateOnnxWorker(worker)
    }

    private fun encodeTensor(tensor: OnnxTensor): Pair<String, JsAny> = when (tensor) {
        is OnnxTensor.Float32 -> "float32" to WasmTypedArrayCopy.toJsFloat32Array(tensor.values)
        is OnnxTensor.Int64 -> "int64" to WasmTypedArrayCopy.toJsInt64Array(tensor.values)
        is OnnxTensor.Int32 -> "int32" to WasmTypedArrayCopy.toJsInt32Array(tensor.values)
        is OnnxTensor.UInt8 -> "uint8" to WasmTypedArrayCopy.toJsUint8Array(tensor.values)
        is OnnxTensor.Bool -> "bool" to WasmTypedArrayCopy.toJsBoolUint8Array(tensor.values)
    }
}

@JsFun("() => typeof Worker !== 'undefined' && typeof WebAssembly !== 'undefined'")
internal external fun isBrowserWasmOnnxAvailable(): Boolean

@JsFun(
    """
    () => (typeof document !== "undefined" && document?.baseURI) || globalThis.location?.href || null
    """,
)
internal external fun browserBaseUrl(): String?

@JsFun("(url, base) => (base ? new URL(url, base).href : url)")
internal external fun resolveBrowserUrl(url: String, base: String?): String

@JsFun(
    """
    () => new Worker(
      new URL("onnx-kmp-onnx-kmp/ie/redstar/onnx/worker.mjs", import.meta.url),
      { type: "module" }
    )
    """,
)
private external fun createOnnxWorker(): JsAny

@JsFun(
    """
    (worker, onMessage, onError) => {
      worker.onmessage = (event) => {
        const data = event?.data ?? {};
        const id = typeof data.id === "number" ? data.id : -1;
        const err = data.error ? String(data.error) : null;
        onMessage(id, err ? null : data, err);
      };
      worker.onerror = (event) => {
        const msg = event?.message || event?.error?.message || "ONNX Web Worker error";
        onError(String(msg));
      };
      worker.onmessageerror = () => {
        onError("ONNX Web Worker message deserialization error");
      };
    }
    """,
)
private external fun installOnnxWorkerCallbacks(
    worker: JsAny,
    onMessage: (Int, JsAny?, String?) -> Unit,
    onError: (String) -> Unit,
)

@JsFun(
    """
    (worker, id, bytes, modelUrl, intraOpNumThreads, webOrtAssetBaseUrl, executionProvider) => {
      worker.postMessage(
        { id, type: "init", bytes, modelUrl, intraOpNumThreads, webOrtAssetBaseUrl, executionProvider },
        bytes ? [bytes.buffer] : []
      );
    }
    """,
)
private external fun postWorkerInit(
    worker: JsAny,
    id: Int,
    modelBytes: JsAny?,
    modelUrl: String?,
    intraOpNumThreads: Int,
    webOrtAssetBaseUrl: String?,
    executionProvider: String,
)

@JsFun(
    """
    (worker, id, inputs, outputNames, transfer) => {
      worker.postMessage({ id, type: "run", inputs, outputNames }, transfer);
    }
    """,
)
private external fun postWorkerRun(
    worker: JsAny,
    id: Int,
    inputs: JsAny,
    outputNames: JsAny,
    transfer: JsAny,
)

@JsFun(
    """
    (worker) => {
      try {
        worker.onmessage = null;
        worker.onerror = null;
        worker.onmessageerror = null;
        worker.terminate();
      } catch (_) {}
    }
    """,
)
private external fun terminateOnnxWorker(worker: JsAny)

@JsFun(
    """
    (inputs, transfer, name, type, data, shape) => {
      inputs.push({ name, type, data, shape });
      if (data && data.buffer) {
        transfer.push(data.buffer);
      }
    }
    """,
)
private external fun pushJsInputSpec(
    inputs: JsAny,
    transfer: JsAny,
    name: String,
    type: String,
    data: JsAny,
    shape: JsAny,
)

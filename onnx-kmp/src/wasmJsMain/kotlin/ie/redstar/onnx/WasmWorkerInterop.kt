@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package ie.redstar.onnx

import kotlin.js.JsAny

internal interface OnnxWorkerHandle {
    fun setCallbacks(
        onMessage: (id: Int, payload: JsAny?, error: String?) -> Unit,
        onError: (String) -> Unit,
    )

    fun postInit(
        id: Int,
        sourceKind: String,
        modelBytes: JsAny?,
        modelUrl: String?,
        intraOpNumThreads: Int?,
        interOpNumThreads: Int?,
        webOrtAssetBaseUrl: String?,
    )

    fun postRun(
        id: Int,
        inputs: List<Pair<String, FloatTensor>>,
        outputNames: List<String>,
        maxOutputElements: Int,
    )

    fun postClose(id: Int)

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
        sourceKind: String,
        modelBytes: JsAny?,
        modelUrl: String?,
        intraOpNumThreads: Int?,
        interOpNumThreads: Int?,
        webOrtAssetBaseUrl: String?,
    ) {
        postWorkerInit(
            worker = worker,
            id = id,
            sourceKind = sourceKind,
            modelBytes = modelBytes,
            modelUrl = modelUrl,
            intraOpNumThreads = intraOpNumThreads ?: 0,
            interOpNumThreads = interOpNumThreads ?: 0,
            webOrtAssetBaseUrl = webOrtAssetBaseUrl,
        )
    }

    override fun postRun(
        id: Int,
        inputs: List<Pair<String, FloatTensor>>,
        outputNames: List<String>,
        maxOutputElements: Int,
    ) {
        val jsInputs = newJsArray()
        val transfer = newJsArray()
        for ((name, tensor) in inputs) {
            val jsFloatData = WasmTypedArrayCopy.toJsFloat32Array(tensor.values)
            val jsShape = newJsArray()
            for (dim in tensor.shape) {
                pushJsInt(jsShape, dim.toInt())
            }
            pushJsInputSpec(jsInputs, transfer, name, jsFloatData, jsShape)
        }
        val jsOutputNames = newJsArray()
        for (name in outputNames) {
            pushJsString(jsOutputNames, name)
        }
        postWorkerRun(worker, id, jsInputs, jsOutputNames, maxOutputElements, transfer)
    }

    override fun postClose(id: Int) {
        postWorkerClose(worker, id)
    }

    override fun terminate() {
        terminateOnnxWorker(worker)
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
    (worker, id, sourceKind, modelBytes, modelUrl, intraOpNumThreads, interOpNumThreads, webOrtAssetBaseUrl) => {
      const msg = {
        id,
        type: "init",
        sourceKind,
        bytes: modelBytes,
        modelUrl,
        intraOpNumThreads: intraOpNumThreads > 0 ? intraOpNumThreads : null,
        interOpNumThreads: interOpNumThreads > 0 ? interOpNumThreads : null,
        webOrtAssetBaseUrl,
      };
      if (modelBytes && modelBytes.buffer) {
        worker.postMessage(msg, [modelBytes.buffer]);
      } else {
        worker.postMessage(msg);
      }
    }
    """,
)
private external fun postWorkerInit(
    worker: JsAny,
    id: Int,
    sourceKind: String,
    modelBytes: JsAny?,
    modelUrl: String?,
    intraOpNumThreads: Int,
    interOpNumThreads: Int,
    webOrtAssetBaseUrl: String?,
)

@JsFun(
    """
    (worker, id, inputs, outputNames, maxOutputElements, transfer) => {
      worker.postMessage({ id, type: "run", inputs, outputNames, maxOutputElements }, transfer);
    }
    """,
)
private external fun postWorkerRun(
    worker: JsAny,
    id: Int,
    inputs: JsAny,
    outputNames: JsAny,
    maxOutputElements: Int,
    transfer: JsAny,
)

@JsFun("(worker, id) => { worker.postMessage({ id, type: 'close' }); }")
private external fun postWorkerClose(worker: JsAny, id: Int)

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
    (inputs, transfer, name, data, shape) => {
      inputs.push({ name, data, shape });
      if (data && data.buffer) {
        transfer.push(data.buffer);
      }
    }
    """,
)
private external fun pushJsInputSpec(inputs: JsAny, transfer: JsAny, name: String, data: JsAny, shape: JsAny)

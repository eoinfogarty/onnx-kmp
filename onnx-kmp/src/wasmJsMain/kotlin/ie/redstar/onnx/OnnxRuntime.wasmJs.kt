@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)
@file:Suppress("MatchingDeclarationName")

package ie.redstar.onnx

import kotlinx.coroutines.CancellationException

/** Browser WASM implementation backed by `onnxruntime-web` (`1.30.0`) inside a dedicated Web Worker. */
actual object OnnxRuntime {
    actual val isAvailable: Boolean
        get() = isBrowserWasmOnnxAvailable()

    actual val runtimeVersion: String = ONNX_RUNTIME_VERSION
}

internal actual suspend fun openSessionFromBytes(
    bytes: ByteArray,
    options: OnnxSessionOptions,
): OnnxSession = openWebSession(
    options = options,
    bytes = bytes,
    modelUrl = null,
    ortAssetBaseUrl = null,
)

internal suspend fun openWebSessionFromBytes(
    bytes: ByteArray,
    options: OnnxSessionOptions,
    ortAssetBaseUrl: String,
): OnnxSession = openWebSession(
    options = options,
    bytes = bytes,
    modelUrl = null,
    ortAssetBaseUrl = ortAssetBaseUrl,
)

internal suspend fun openWebSessionFromUrl(
    url: String,
    options: OnnxSessionOptions,
    ortAssetBaseUrl: String?,
): OnnxSession = openWebSession(
    options = options,
    bytes = null,
    modelUrl = url,
    ortAssetBaseUrl = ortAssetBaseUrl,
)

@Suppress("TooGenericExceptionCaught")
private suspend fun openWebSession(
    options: OnnxSessionOptions,
    bytes: ByteArray?,
    modelUrl: String?,
    ortAssetBaseUrl: String?,
): OnnxSession {
    requireOnnx(OnnxRuntime.isAvailable) {
        "Browser Web Worker or WebAssembly runtime is unavailable"
    }
    val session = WasmOnnxSession(BrowserOnnxWorkerHandle(), options)
    return try {
        session.initialize(bytes = bytes, modelUrl = modelUrl, ortAssetBaseUrl = ortAssetBaseUrl)
        session
    } catch (error: CancellationException) {
        session.close()
        throw error
    } catch (error: Throwable) {
        session.close()
        throw (error as? OnnxException)
            ?: OnnxException("Failed to initialize ONNX Web Worker: ${error.message}", error)
    }
}

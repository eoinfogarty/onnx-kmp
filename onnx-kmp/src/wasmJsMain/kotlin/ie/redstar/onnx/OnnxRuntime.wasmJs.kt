@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)
@file:Suppress("MatchingDeclarationName")

package ie.redstar.onnx

import kotlinx.coroutines.CancellationException

/** Browser WASM implementation backed by `onnxruntime-web` (`1.30.0`) inside a dedicated Web Worker. */
actual object OnnxRuntime {
    actual val isAvailable: Boolean
        get() = isBrowserWasmOnnxAvailable()

    actual val runtimeVersion: String = ONNX_RUNTIME_VERSION

    actual suspend fun openSession(
        source: OnnxModelSource,
        options: OnnxSessionOptions,
    ): OnnxSession {
        if (!isAvailable) {
            throw OnnxUnavailableException("Browser Web Worker or WebAssembly runtime is unavailable")
        }
        if (source is OnnxModelSource.FilePath) {
            throw OnnxUnavailableException("OnnxModelSource.FilePath is not supported on Web")
        }
        val handle = BrowserOnnxWorkerHandle()
        val session = WasmOnnxSession(handle, options.maxOutputElements)
        return initializeSession(handle, session, source, options)
    }

    @Suppress("TooGenericExceptionCaught")
    private suspend fun initializeSession(
        handle: BrowserOnnxWorkerHandle,
        session: WasmOnnxSession,
        source: OnnxModelSource,
        options: OnnxSessionOptions,
    ): OnnxSession = try {
        session.initialize(source, options)
        session
    } catch (error: CancellationException) {
        handle.terminate()
        throw error
    } catch (error: Throwable) {
        handle.terminate()
        if (error is OnnxException) throw error
        throw OnnxInferenceException("Failed to initialize ONNX Web Worker: ${error.message}", error)
    }
}

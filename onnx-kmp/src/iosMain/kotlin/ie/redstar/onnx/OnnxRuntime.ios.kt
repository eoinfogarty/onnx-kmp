@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)

package ie.redstar.onnx

import ie.redstar.onnx.ios.cinterop.onnx_kmp_create_from_bytes
import ie.redstar.onnx.ios.cinterop.onnx_kmp_create_from_file
import ie.redstar.onnx.ios.cinterop.onnx_kmp_is_available
import ie.redstar.onnx.ios.cinterop.onnx_kmp_session_error
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.IO
import kotlinx.coroutines.withContext

/** iOS implementation backed by statically linked official Microsoft ONNX Runtime (`1.30.0`). */
actual object OnnxRuntime {
    actual val isAvailable: Boolean
        get() = onnx_kmp_is_available() != 0

    actual val runtimeVersion: String = ONNX_RUNTIME_VERSION

    actual suspend fun openSession(
        source: OnnxModelSource,
        options: OnnxSessionOptions,
    ): OnnxSession {
        if (source is OnnxModelSource.WebUrl) {
            throw OnnxUnavailableException("OnnxModelSource.WebUrl is not supported on iOS")
        }
        return withContext(Dispatchers.IO) {
            val intra = options.intraOpNumThreads ?: 0
            val inter = options.interOpNumThreads ?: 0
            val rawHandle = when (source) {
                is OnnxModelSource.FilePath -> onnx_kmp_create_from_file(source.path, intra, inter)
                is OnnxModelSource.Bytes -> source.bytes.usePinned { pinned ->
                    onnx_kmp_create_from_bytes(
                        pinned.addressOf(0).reinterpret(),
                        source.bytes.size.toULong(),
                        intra,
                        inter,
                    )
                }
                is OnnxModelSource.WebUrl -> null
            }
            val handle = requireInferenceNotNull(rawHandle) { "Cannot allocate native ONNX session" }

            val failure = onnx_kmp_session_error(handle)?.toKString()
            if (failure != null) {
                ie.redstar.onnx.ios.cinterop.onnx_kmp_close(handle)
                throw OnnxInferenceException("Failed to open ONNX session: $failure")
            }

            IosOnnxSession(handle, options.maxOutputElements)
        }
    }
}

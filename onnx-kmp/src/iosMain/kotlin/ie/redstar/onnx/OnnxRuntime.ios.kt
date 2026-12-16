@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)
@file:Suppress("MatchingDeclarationName")

package ie.redstar.onnx

import ie.redstar.onnx.ios.cinterop.onnx_kmp_close
import ie.redstar.onnx.ios.cinterop.onnx_kmp_create_from_bytes
import ie.redstar.onnx.ios.cinterop.onnx_kmp_create_from_file
import ie.redstar.onnx.ios.cinterop.onnx_kmp_is_available
import ie.redstar.onnx.ios.cinterop.onnx_kmp_session_error
import kotlinx.cinterop.COpaquePointer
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
}

internal actual suspend fun openSessionFromBytes(
    bytes: ByteArray,
    options: OnnxSessionOptions,
): OnnxSession = openIosSession(options) { intra, inter, useAutoEp ->
    bytes.usePinned { pinned ->
        onnx_kmp_create_from_bytes(
            pinned.addressOf(0).reinterpret(),
            bytes.size.toULong(),
            intra,
            inter,
            useAutoEp,
        )
    }
}

internal actual suspend fun openSessionFromPath(
    path: String,
    options: OnnxSessionOptions,
): OnnxSession = openIosSession(options) { intra, inter, useAutoEp ->
    onnx_kmp_create_from_file(path, intra, inter, useAutoEp)
}

private suspend inline fun openIosSession(
    options: OnnxSessionOptions,
    crossinline create: (intra: Int, inter: Int, useAutoEp: Int) -> COpaquePointer?,
): OnnxSession = withContext(Dispatchers.IO) {
    val intra = options.intraOpNumThreads ?: 0
    val inter = options.interOpNumThreads ?: 0
    val useAutoEp = if (options.executionProvider == OnnxExecutionProvider.AUTO) 1 else 0
    val handle = requireOnnxNotNull(create(intra, inter, useAutoEp)) {
        "Cannot allocate native ONNX session"
    }
    val failure = onnx_kmp_session_error(handle.reinterpret())?.toKString()
    if (failure != null) {
        onnx_kmp_close(handle.reinterpret())
        throw OnnxException("Failed to open ONNX session: $failure")
    }
    IosOnnxSession(handle)
}

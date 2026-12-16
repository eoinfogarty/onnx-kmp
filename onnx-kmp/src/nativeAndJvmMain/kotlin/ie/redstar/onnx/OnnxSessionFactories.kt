package ie.redstar.onnx

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.IO
import kotlinx.coroutines.withContext

/** Opens an [OnnxSession] from a local model file at [path]. */
suspend fun OnnxSession.Companion.fromPath(
    path: String,
    options: OnnxSessionOptions = OnnxSessionOptions(),
): OnnxSession {
    require(path.isNotBlank()) { "Model file path must not be blank" }
    return openSessionFromPath(path, options)
}

internal expect suspend fun openSessionFromPath(
    path: String,
    options: OnnxSessionOptions,
): OnnxSession

// withContext can discard the result if the caller is cancelled on the return dispatch.
internal suspend fun <T : AutoCloseable> openOnIo(create: () -> T): T {
    var pending: T? = null
    try {
        val resource = withContext(Dispatchers.IO) {
            create().also { pending = it }
        }
        pending = null
        return resource
    } finally {
        pending?.close()
    }
}

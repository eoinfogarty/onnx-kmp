package ie.redstar.onnx

import kotlin.coroutines.CoroutineContext
import kotlin.coroutines.EmptyCoroutineContext
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Serialized, resource-owning ONNX inference session.
 *
 * Calls to [run] and [close] are serialized per session so callers may share one session across coroutines.
 */
interface OnnxSession {
    /** Input tensor descriptors declared by the model. */
    val inputs: List<OnnxTensorInfo>

    /** Output tensor descriptors declared by the model. */
    val outputs: List<OnnxTensorInfo>

    /** Runs inference for the supplied named [inputs] and returns the requested [outputNames]. */
    suspend fun run(
        inputs: Map<String, FloatTensor>,
        outputNames: List<String> = outputs.map { it.name },
    ): Map<String, FloatTensor>

    /** Convenience wrapper for single-input / single-output models. */
    suspend fun runSingle(
        input: FloatTensor,
        inputName: String = inputs.firstOrNull()?.name
            ?: throw OnnxInferenceException("Model exposes no input tensors"),
        outputName: String = outputs.firstOrNull()?.name
            ?: throw OnnxInferenceException("Model exposes no output tensors"),
    ): FloatTensor {
        val result = run(mapOf(inputName to input), listOf(outputName))
        return result[outputName]
            ?: throw OnnxInferenceException("Missing output tensor '$outputName'")
    }

    /** Releases native or worker session resources. Safe to call multiple times. */
    suspend fun close()
}

internal abstract class SerializedOnnxSession(
    private val context: CoroutineContext = EmptyCoroutineContext,
) : OnnxSession {
    private val mutex = Mutex()
    private var closed = false

    final override suspend fun run(
        inputs: Map<String, FloatTensor>,
        outputNames: List<String>,
    ): Map<String, FloatTensor> {
        requireInference(outputNames.isNotEmpty()) { "At least one output tensor name is required" }
        return withContext(context) {
            mutex.withLock {
                if (closed) throw OnnxSessionClosedException()
                executeRun(inputs, outputNames)
            }
        }
    }

    final override suspend fun close() {
        withContext(context + NonCancellable) {
            mutex.withLock {
                if (closed) return@withLock
                closed = true
                release()
            }
        }
    }

    protected abstract suspend fun executeRun(
        inputs: Map<String, FloatTensor>,
        outputNames: List<String>,
    ): Map<String, FloatTensor>

    protected abstract suspend fun release()
}

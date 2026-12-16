package ie.redstar.onnx

/**
 * Serialized, resource-owning ONNX inference session.
 *
 * Calls to [run] are serialized per session so callers may share one session across coroutines.
 * Close the session when it is no longer needed (for example with [use]).
 */
interface OnnxSession : AutoCloseable {
    /** Input tensor descriptors declared by the model. */
    val inputs: List<OnnxTensorInfo>

    /** Output tensor descriptors declared by the model. */
    val outputs: List<OnnxTensorInfo>

    /** Runs inference for the supplied named [inputs] and returns the requested [outputNames]. */
    suspend fun run(
        inputs: Map<String, OnnxTensor>,
        outputNames: List<String> = outputs.map { it.name },
    ): Map<String, OnnxTensor>

    /** Convenience wrapper for single-input / single-output models. */
    suspend fun runSingle(
        input: OnnxTensor,
        inputName: String = inputs.firstOrNull()?.name
            ?: throw OnnxException("Model exposes no input tensors"),
        outputName: String = outputs.firstOrNull()?.name
            ?: throw OnnxException("Model exposes no output tensors"),
    ): OnnxTensor {
        val result = run(mapOf(inputName to input), listOf(outputName))
        return result[outputName]
            ?: throw OnnxException("Missing output tensor '$outputName'")
    }

    /**
     * Releases native or Web Worker resources. Safe to call multiple times.
     *
     * Waits for any active [run] to finish on Android, JVM, and iOS; on Web, terminates the
     * worker immediately and fails any in-flight [run].
     */
    override fun close()

    companion object {
        /** Opens an [OnnxSession] from raw in-memory ONNX model [bytes]. */
        suspend fun fromBytes(
            bytes: ByteArray,
            options: OnnxSessionOptions = OnnxSessionOptions(),
        ): OnnxSession {
            require(bytes.isNotEmpty()) { "Model byte array must not be empty" }
            return openSessionFromBytes(bytes, options)
        }
    }
}

internal expect suspend fun openSessionFromBytes(
    bytes: ByteArray,
    options: OnnxSessionOptions,
): OnnxSession

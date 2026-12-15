package ie.redstar.onnx

internal const val ONNX_RUNTIME_VERSION: String = "1.30.0"

/** Entry point for querying runtime availability and opening [OnnxSession] instances. */
expect object OnnxRuntime {
    /** Whether ONNX Runtime can execute on the current target environment. */
    val isAvailable: Boolean

    /** Pinned upstream Microsoft ONNX Runtime version wrapped by this library. */
    val runtimeVersion: String

    /** Opens a session from [source] with the supplied [options]. */
    suspend fun openSession(
        source: OnnxModelSource,
        options: OnnxSessionOptions = OnnxSessionOptions(),
    ): OnnxSession
}

package ie.redstar.onnx

internal const val ONNX_RUNTIME_VERSION: String = "1.30.0"

/** Entry point for querying ONNX Runtime availability and version. */
expect object OnnxRuntime {
    /** Whether ONNX Runtime can execute on the current target environment. */
    val isAvailable: Boolean

    /** Pinned upstream Microsoft ONNX Runtime version wrapped by this library. */
    val runtimeVersion: String
}

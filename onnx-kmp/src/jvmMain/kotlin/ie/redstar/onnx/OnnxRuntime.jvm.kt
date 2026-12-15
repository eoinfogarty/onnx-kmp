package ie.redstar.onnx

/** Desktop JVM implementation backed by Microsoft ONNX Runtime (`com.microsoft.onnxruntime:onnxruntime`). */
actual object OnnxRuntime {
    actual val isAvailable: Boolean
        get() = JvmOnnxRuntime.isAvailable

    actual val runtimeVersion: String = ONNX_RUNTIME_VERSION

    actual suspend fun openSession(
        source: OnnxModelSource,
        options: OnnxSessionOptions,
    ): OnnxSession = JvmOnnxRuntime.openSession(source, options)
}

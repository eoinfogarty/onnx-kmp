package ie.redstar.onnx

/** Execution provider preference for an [OnnxSession]. */
enum class OnnxExecutionProvider {
    /** Execute on CPU or WebAssembly (deterministic default across all targets). */
    CPU,

    /**
     * Enable platform hardware acceleration (XNNPACK on Android, CoreML on iOS, WebGPU on Web)
     * and fall back cleanly to CPU / WebAssembly if unavailable or unsupported for a model.
     */
    AUTO,
}

/**
 * Configuration for opening an [OnnxSession].
 *
 * @property intraOpNumThreads Threads within an operator. Web defaults to one and requires isolation for more.
 * @property interOpNumThreads Threads across independent operators on Android, JVM and iOS.
 * @property executionProvider Preferred execution provider ([OnnxExecutionProvider.CPU] by default).
 */
data class OnnxSessionOptions(
    val intraOpNumThreads: Int? = null,
    val interOpNumThreads: Int? = null,
    val executionProvider: OnnxExecutionProvider = OnnxExecutionProvider.CPU,
) {
    init {
        require(intraOpNumThreads == null || intraOpNumThreads > 0) {
            "intraOpNumThreads must be positive when provided"
        }
        require(interOpNumThreads == null || interOpNumThreads > 0) {
            "interOpNumThreads must be positive when provided"
        }
    }
}

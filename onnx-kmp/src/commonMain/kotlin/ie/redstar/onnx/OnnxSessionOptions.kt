package ie.redstar.onnx

/**
 * Configuration for opening an [OnnxSession].
 *
 * @property intraOpNumThreads Number of threads used within an operator node (`null` keeps runtime default).
 * @property interOpNumThreads Number of threads used across independent operators (`null` keeps runtime default).
 * @property maxOutputElements Defensive upper bound on elements per output tensor to guard against oversized outputs.
 * @property webOrtAssetBaseUrl Optional base URL where `onnxruntime-web` `.wasm` assets are served in browser apps.
 */
data class OnnxSessionOptions(
    val intraOpNumThreads: Int? = null,
    val interOpNumThreads: Int? = null,
    val maxOutputElements: Int = DEFAULT_MAX_OUTPUT_ELEMENTS,
    val webOrtAssetBaseUrl: String? = null,
) {
    init {
        require(intraOpNumThreads == null || intraOpNumThreads > 0) {
            "intraOpNumThreads must be positive when provided"
        }
        require(interOpNumThreads == null || interOpNumThreads > 0) {
            "interOpNumThreads must be positive when provided"
        }
        require(maxOutputElements > 0) {
            "maxOutputElements must be positive"
        }
        require(webOrtAssetBaseUrl == null || webOrtAssetBaseUrl.isNotBlank()) {
            "webOrtAssetBaseUrl must not be blank when provided"
        }
    }

    companion object {
        const val DEFAULT_MAX_OUTPUT_ELEMENTS: Int = 32 * 1024 * 1024
    }
}

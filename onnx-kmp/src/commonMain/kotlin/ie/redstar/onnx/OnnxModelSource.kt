package ie.redstar.onnx

/** Source of an ONNX model to load into an [OnnxSession]. */
sealed interface OnnxModelSource {
    /** Raw in-memory ONNX model bytes. Supported on all platforms. */
    class Bytes(val bytes: ByteArray) : OnnxModelSource {
        init {
            require(bytes.isNotEmpty()) { "Model byte array must not be empty" }
        }
    }

    /** Path to an ONNX model file on the local filesystem. Supported on Android, Desktop JVM, and iOS. */
    data class FilePath(val path: String) : OnnxModelSource {
        init {
            require(path.isNotBlank()) { "Model file path must not be blank" }
        }
    }

    /** URL fetched by the browser ONNX Web Worker. Supported on Web (`wasmJs`). */
    data class WebUrl(val url: String) : OnnxModelSource {
        init {
            require(url.isNotBlank()) { "Model URL must not be blank" }
        }
    }
}

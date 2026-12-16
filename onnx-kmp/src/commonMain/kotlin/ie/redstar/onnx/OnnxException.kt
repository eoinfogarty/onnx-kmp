package ie.redstar.onnx

/** Exception thrown when ONNX Runtime initialization, session loading, or inference fails. */
class OnnxException(
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause)

internal inline fun requireOnnx(condition: Boolean, lazyMessage: () -> String) {
    if (!condition) throw OnnxException(lazyMessage())
}

internal inline fun <T : Any> requireOnnxNotNull(value: T?, lazyMessage: () -> String): T =
    value ?: throw OnnxException(lazyMessage())

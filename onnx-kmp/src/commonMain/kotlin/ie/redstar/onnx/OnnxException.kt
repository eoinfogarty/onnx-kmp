package ie.redstar.onnx

import kotlin.contracts.ExperimentalContracts
import kotlin.contracts.contract

/** Base exception for ONNX Runtime initialization, session lifecycle, and inference failures. */
open class OnnxException(message: String, cause: Throwable? = null) : Exception(message, cause)

/** Thrown when ONNX Runtime or the requested [OnnxModelSource] kind is unavailable on the current platform. */
class OnnxUnavailableException(message: String, cause: Throwable? = null) : OnnxException(message, cause)

/** Thrown when attempting to run inference on a closed [OnnxSession]. */
class OnnxSessionClosedException(
    message: String = "ONNX session is closed",
) : OnnxException(message)

/** Thrown when model loading, tensor binding, or session execution fails. */
class OnnxInferenceException(message: String, cause: Throwable? = null) : OnnxException(message)

@OptIn(ExperimentalContracts::class)
internal inline fun requireInference(condition: Boolean, lazyMessage: () -> String) {
    contract {
        returns() implies condition
    }
    if (!condition) {
        throw OnnxInferenceException(lazyMessage())
    }
}

@OptIn(ExperimentalContracts::class)
internal inline fun <T : Any> requireInferenceNotNull(value: T?, lazyMessage: () -> String): T {
    contract {
        returns() implies (value != null)
    }
    if (value == null) {
        throw OnnxInferenceException(lazyMessage())
    }
    return value
}

package ie.redstar.onnx

/** Dense row-major `float32` tensor validated against its static [shape]. */
class FloatTensor(
    val values: FloatArray,
    val shape: LongArray,
) {
    /** Total number of scalar elements in [values]. */
    val elementCount: Int
        get() = values.size

    init {
        val expectedCount = checkedElementCount(shape, Int.MAX_VALUE)
        require(values.size == expectedCount) {
            "FloatTensor values.size (${values.size}) does not match shape ${shape.contentToString()} ($expectedCount)"
        }
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is FloatTensor) return false
        return shape.contentEquals(other.shape) && values.contentEquals(other.values)
    }

    override fun hashCode(): Int = 31 * shape.contentHashCode() + values.contentHashCode()

    override fun toString(): String = "FloatTensor(shape=${shape.contentToString()}, elementCount=$elementCount)"
}

internal fun validatedConcreteElementCount(name: String, shape: LongArray, maxOutputElements: Int): Int =
    try {
        checkedElementCount(shape, maxOutputElements)
    } catch (error: IllegalArgumentException) {
        throw OnnxInferenceException("Invalid output tensor '$name': ${error.message}", error)
    }

private fun checkedElementCount(shape: LongArray, limit: Int): Int {
    // Check every dimension before multiplying. A zero anywhere makes the product zero.
    for (dim in shape) {
        require(dim >= 0) { "Tensor dimension must be non-negative, got $dim" }
    }
    if (0L in shape) return 0
    var count = 1L
    for (dim in shape) {
        require(count <= limit / dim) { "Tensor shape ${shape.contentToString()} exceeds $limit elements" }
        count *= dim
    }
    return count.toInt()
}

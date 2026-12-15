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
        val expectedCount = computeExpectedCount(shape)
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

    private companion object {
        fun computeExpectedCount(shape: LongArray): Int {
            var hasZero = false
            for (dim in shape) {
                require(dim >= 0L) { "Tensor dimension must be non-negative, got $dim" }
                if (dim == 0L) {
                    hasZero = true
                }
            }
            if (hasZero) return 0
            var product = 1L
            for (dim in shape) {
                require(product <= Int.MAX_VALUE.toLong() / dim) {
                    "Tensor element count overflows Int.MAX_VALUE for shape ${shape.contentToString()}"
                }
                product *= dim
            }
            return product.toInt()
        }
    }
}

internal fun validatedConcreteElementCount(
    name: String,
    shape: LongArray,
    maxOutputElements: Int,
): Int {
    var hasZero = false
    for (dim in shape) {
        if (dim < 0L) {
            throw OnnxInferenceException("Concrete output tensor '$name' has negative dimension $dim")
        }
        if (dim == 0L) {
            hasZero = true
        }
    }
    if (hasZero) return 0
    var product = 1L
    for (dim in shape) {
        if (product > maxOutputElements.toLong() / dim) {
            throw OnnxInferenceException(
                "Output tensor '$name' exceeds maxOutputElements ($maxOutputElements)",
            )
        }
        product *= dim
    }
    return product.toInt()
}

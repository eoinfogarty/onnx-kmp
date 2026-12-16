package ie.redstar.onnx

/** Dense row-major ONNX tensor validated against its static [shape]. */
sealed interface OnnxTensor {
    /** Static dimensions of this tensor. */
    val shape: LongArray

    /** Element data type of this tensor. */
    val elementType: OnnxElementType

    /** Total number of scalar elements in this tensor. */
    val elementCount: Int

    /** Dense row-major `float32` tensor. */
    class Float32(
        val values: FloatArray,
        override val shape: LongArray,
    ) : OnnxTensor {
        override val elementType: OnnxElementType get() = OnnxElementType.FLOAT32
        override val elementCount: Int get() = values.size

        init {
            validateShapeMatchesSize(shape, values.size, "Float32")
        }

        override fun equals(other: Any?): Boolean = this === other ||
            (other is Float32 && shape.contentEquals(other.shape) && values.contentEquals(other.values))

        override fun hashCode(): Int = 31 * shape.contentHashCode() + values.contentHashCode()

        override fun toString(): String =
            "OnnxTensor.Float32(shape=${shape.contentToString()}, elementCount=$elementCount)"
    }

    /** Dense row-major `int64` tensor. */
    class Int64(
        val values: LongArray,
        override val shape: LongArray,
    ) : OnnxTensor {
        override val elementType: OnnxElementType get() = OnnxElementType.INT64
        override val elementCount: Int get() = values.size

        init {
            validateShapeMatchesSize(shape, values.size, "Int64")
        }

        override fun equals(other: Any?): Boolean = this === other ||
            (other is Int64 && shape.contentEquals(other.shape) && values.contentEquals(other.values))

        override fun hashCode(): Int = 31 * shape.contentHashCode() + values.contentHashCode()

        override fun toString(): String =
            "OnnxTensor.Int64(shape=${shape.contentToString()}, elementCount=$elementCount)"
    }

    /** Dense row-major `int32` tensor. */
    class Int32(
        val values: IntArray,
        override val shape: LongArray,
    ) : OnnxTensor {
        override val elementType: OnnxElementType get() = OnnxElementType.INT32
        override val elementCount: Int get() = values.size

        init {
            validateShapeMatchesSize(shape, values.size, "Int32")
        }

        override fun equals(other: Any?): Boolean = this === other ||
            (other is Int32 && shape.contentEquals(other.shape) && values.contentEquals(other.values))

        override fun hashCode(): Int = 31 * shape.contentHashCode() + values.contentHashCode()

        override fun toString(): String =
            "OnnxTensor.Int32(shape=${shape.contentToString()}, elementCount=$elementCount)"
    }

    /** Dense row-major unsigned 8-bit (`uint8`) tensor backed by a [ByteArray]. */
    class UInt8(
        val values: ByteArray,
        override val shape: LongArray,
    ) : OnnxTensor {
        override val elementType: OnnxElementType get() = OnnxElementType.UINT8
        override val elementCount: Int get() = values.size

        init {
            validateShapeMatchesSize(shape, values.size, "UInt8")
        }

        override fun equals(other: Any?): Boolean = this === other ||
            (other is UInt8 && shape.contentEquals(other.shape) && values.contentEquals(other.values))

        override fun hashCode(): Int = 31 * shape.contentHashCode() + values.contentHashCode()

        override fun toString(): String =
            "OnnxTensor.UInt8(shape=${shape.contentToString()}, elementCount=$elementCount)"
    }

    /** Dense row-major boolean (`bool`) tensor. */
    class Bool(
        val values: BooleanArray,
        override val shape: LongArray,
    ) : OnnxTensor {
        override val elementType: OnnxElementType get() = OnnxElementType.BOOL
        override val elementCount: Int get() = values.size

        init {
            validateShapeMatchesSize(shape, values.size, "Bool")
        }

        override fun equals(other: Any?): Boolean = this === other ||
            (other is Bool && shape.contentEquals(other.shape) && values.contentEquals(other.values))

        override fun hashCode(): Int = 31 * shape.contentHashCode() + values.contentHashCode()

        override fun toString(): String =
            "OnnxTensor.Bool(shape=${shape.contentToString()}, elementCount=$elementCount)"
    }
}

private fun validateShapeMatchesSize(shape: LongArray, actualSize: Int, kind: String) {
    val expectedCount = checkedElementCount(shape)
    require(actualSize == expectedCount) {
        "OnnxTensor.$kind values.size ($actualSize) does not match shape ${shape.contentToString()} ($expectedCount)"
    }
}

internal fun validatedConcreteElementCount(name: String, shape: LongArray): Int =
    try {
        checkedElementCount(shape)
    } catch (error: IllegalArgumentException) {
        throw OnnxException("Invalid output tensor '$name': ${error.message}", error)
    }

private fun checkedElementCount(shape: LongArray): Int {
    // Check every dimension before multiplying. A zero anywhere makes the product zero.
    for (dim in shape) {
        require(dim >= 0) { "Tensor dimension must be non-negative, got $dim" }
    }
    if (0L in shape) return 0
    var count = 1L
    for (dim in shape) {
        require(count <= Int.MAX_VALUE / dim) {
            "Tensor shape ${shape.contentToString()} exceeds ${Int.MAX_VALUE} elements"
        }
        count *= dim
    }
    return count.toInt()
}

package ie.redstar.onnx

/** Element data types exposed in ONNX model tensor metadata. */
enum class OnnxElementType {
    FLOAT32,
    FLOAT16,
    FLOAT64,
    INT8,
    UINT8,
    INT16,
    UINT16,
    INT32,
    UINT32,
    INT64,
    UINT64,
    BOOL,
    STRING,
    UNKNOWN,
}

/** Input or output tensor metadata exposed by an [OnnxSession]. Dynamic dimensions are reported as `-1L`. */
class OnnxTensorInfo(
    val name: String,
    val elementType: OnnxElementType,
    val shape: LongArray,
) {
    init {
        require(name.isNotBlank()) { "Tensor name must not be blank" }
        for (dim in shape) {
            require(dim >= -1L) { "Tensor metadata dimension must be >= -1, got $dim" }
        }
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is OnnxTensorInfo) return false
        return name == other.name &&
            elementType == other.elementType &&
            shape.contentEquals(other.shape)
    }

    override fun hashCode(): Int {
        var result = name.hashCode()
        result = 31 * result + elementType.hashCode()
        result = 31 * result + shape.contentHashCode()
        return result
    }

    override fun toString(): String =
        "OnnxTensorInfo(name='$name', elementType=$elementType, shape=${shape.contentToString()})"
}

package ie.redstar.onnx

internal object SyntheticOnnxModels {
    private const val ONNX_FLOAT = 1
    private const val ONNX_UINT8 = 2
    private const val ONNX_UINT16 = 4
    private const val ONNX_INT32 = 6
    private const val ONNX_INT64 = 7
    private const val ONNX_BOOL = 9
    private const val ONNX_UINT32 = 12
    private const val ONNX_UINT64 = 13
    private const val ONNX_IR_VERSION = 7L
    private const val ONNX_OPSET = 13

    private sealed interface Dim {
        data class Fixed(val value: Long) : Dim
        data class Named(val name: String) : Dim
    }

    fun linearDynamic(): ByteArray = model(
        graphName = "linear_dynamic",
        nodes = listOf(
            node("MatMul", listOf("input", "W"), listOf("mm"), "matmul_0"),
            node("Add", listOf("mm", "b"), listOf("output"), "add_0"),
        ),
        initializers = listOf(
            floatInitializer("W", listOf(3, 2), floatArrayOf(1.0f, 0.0f, 0.0f, 2.0f, -1.0f, 0.5f)),
            floatInitializer("b", listOf(2), floatArrayOf(0.25f, -0.5f)),
        ),
        inputs = listOf(tensorValueInfo("input", listOf(Dim.Named("batch"), Dim.Fixed(3)))),
        outputs = listOf(tensorValueInfo("output", listOf(Dim.Named("batch"), Dim.Fixed(2)))),
    )

    fun splitNamed(): ByteArray = model(
        graphName = "split_named",
        nodes = listOf(
            node("Mul", listOf("images", "scale"), listOf("output0"), "mul_0"),
            node("MatMul", listOf("images", "proj"), listOf("output1"), "matmul_1"),
        ),
        initializers = listOf(
            floatInitializer("scale", listOf(1, 4), floatArrayOf(2.0f, 2.0f, 2.0f, 2.0f)),
            floatInitializer("proj", listOf(4, 2), floatArrayOf(1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f)),
        ),
        inputs = listOf(tensorValueInfo("images", listOf(Dim.Fixed(1), Dim.Fixed(4)))),
        outputs = listOf(
            tensorValueInfo("output0", listOf(Dim.Fixed(1), Dim.Fixed(4))),
            tensorValueInfo("output1", listOf(Dim.Fixed(1), Dim.Fixed(2))),
        ),
    )

    fun addTwo(): ByteArray = model(
        graphName = "add_two",
        nodes = listOf(node("Add", listOf("a", "b"), listOf("sum"), "add_ab")),
        initializers = emptyList(),
        inputs = listOf(
            tensorValueInfo("a", listOf(Dim.Fixed(1), Dim.Fixed(3))),
            tensorValueInfo("b", listOf(Dim.Fixed(1), Dim.Fixed(3))),
        ),
        outputs = listOf(tensorValueInfo("sum", listOf(Dim.Fixed(1), Dim.Fixed(3)))),
    )

    fun unsignedIdentity(): ByteArray {
        val types = listOf(ONNX_UINT16, ONNX_UINT32, ONNX_UINT64)
        val shape = listOf(Dim.Fixed(1))
        return model(
            graphName = "unsigned_identity",
            nodes = types.map { node("Identity", listOf("in_$it"), listOf("out_$it"), "identity_$it") },
            initializers = emptyList(),
            inputs = types.map { tensorValueInfo("in_$it", shape, it) },
            outputs = types.map { tensorValueInfo("out_$it", shape, it) },
        )
    }

    fun castToUInt32(): ByteArray {
        // Cast's "to" attribute is an AttributeProto of type INT.
        val to = fieldString(1, "to") + fieldVarint(3, ONNX_UINT32.toLong()) + fieldVarint(20, 2)
        val cast = node("Cast", listOf("input"), listOf("output"), "cast") + fieldBytes(5, to)
        return model(
            graphName = "cast_uint32",
            nodes = listOf(cast),
            initializers = emptyList(),
            inputs = listOf(tensorValueInfo("input", listOf(Dim.Fixed(1)))),
            outputs = listOf(tensorValueInfo("output", listOf(Dim.Fixed(1)), ONNX_UINT32)),
        )
    }

    fun multiDtype(): ByteArray {
        val cI64 = longArrayOf(1_000_000_000_000L, -5L)
        val cI32 = intArrayOf(10, -3)
        val batch2 = listOf(Dim.Named("batch"), Dim.Fixed(2))
        return model(
            graphName = "multi_dtype",
            nodes = listOf(
                node("Add", listOf("i64", "c_i64"), listOf("out_i64"), "add_i64"),
                node("Add", listOf("i32", "c_i32"), listOf("out_i32"), "add_i32"),
                node("Add", listOf("u8", "c_u8"), listOf("out_u8"), "add_u8"),
                node("Not", listOf("flag"), listOf("out_bool"), "not_bool"),
            ),
            initializers = listOf(
                initializer("c_i64", listOf(1, 2), ONNX_INT64, littleEndian(8, cI64.size) { cI64[it] }),
                initializer("c_i32", listOf(1, 2), ONNX_INT32, littleEndian(4, cI32.size) { cI32[it].toLong() }),
                initializer("c_u8", listOf(1, 2), ONNX_UINT8, byteArrayOf(1, 2)),
            ),
            inputs = listOf(
                tensorValueInfo("i64", batch2, ONNX_INT64),
                tensorValueInfo("i32", batch2, ONNX_INT32),
                tensorValueInfo("u8", batch2, ONNX_UINT8),
                tensorValueInfo("flag", batch2, ONNX_BOOL),
            ),
            outputs = listOf(
                tensorValueInfo("out_i64", batch2, ONNX_INT64),
                tensorValueInfo("out_i32", batch2, ONNX_INT32),
                tensorValueInfo("out_u8", batch2, ONNX_UINT8),
                tensorValueInfo("out_bool", batch2, ONNX_BOOL),
            ),
            opset = 14,
        )
    }

    private fun model(
        graphName: String,
        nodes: List<ByteArray>,
        initializers: List<ByteArray>,
        inputs: List<ByteArray>,
        outputs: List<ByteArray>,
        opset: Int = ONNX_OPSET,
    ): ByteArray {
        val graph = concat(
            nodes.map { fieldBytes(1, it) } +
                listOf(fieldString(2, graphName)) +
                initializers.map { fieldBytes(5, it) } +
                inputs.map { fieldBytes(11, it) } +
                outputs.map { fieldBytes(12, it) },
        )
        val opsetImport = concat(listOf(fieldString(1, ""), fieldVarint(2, opset.toLong())))
        return concat(
            listOf(
                fieldVarint(1, ONNX_IR_VERSION),
                fieldString(2, "onnx-kmp-fixtures"),
                fieldBytes(7, graph),
                fieldBytes(8, opsetImport),
            ),
        )
    }

    private fun node(
        opType: String,
        inputs: List<String>,
        outputs: List<String>,
        name: String,
    ): ByteArray = concat(
        inputs.map { fieldString(1, it) } +
            outputs.map { fieldString(2, it) } +
            listOf(fieldString(3, name), fieldString(4, opType)),
    )

    private fun tensorValueInfo(
        name: String,
        shape: List<Dim>,
        elemType: Int = ONNX_FLOAT,
    ): ByteArray {
        val shapeMsg = concat(
            shape.map { dim ->
                val encoded = when (dim) {
                    is Dim.Fixed -> fieldVarint(1, dim.value)
                    is Dim.Named -> fieldString(2, dim.name)
                }
                fieldBytes(1, encoded)
            },
        )
        val tensorType = concat(listOf(fieldVarint(1, elemType.toLong()), fieldBytes(2, shapeMsg)))
        return concat(listOf(fieldString(1, name), fieldBytes(2, fieldBytes(1, tensorType))))
    }

    private fun floatInitializer(name: String, dims: List<Int>, values: FloatArray): ByteArray =
        initializer(name, dims, ONNX_FLOAT, littleEndian(4, values.size) { values[it].toBits().toLong() })

    private fun initializer(name: String, dims: List<Int>, elemType: Int, raw: ByteArray): ByteArray = concat(
        dims.map { fieldVarint(1, it.toLong()) } +
            listOf(fieldVarint(2, elemType.toLong()), fieldString(8, name), fieldBytes(9, raw)),
    )

    private fun littleEndian(byteWidth: Int, count: Int, bitsAt: (Int) -> Long): ByteArray {
        val out = ByteArray(count * byteWidth)
        for (i in 0 until count) {
            val bits = bitsAt(i)
            val base = i * byteWidth
            for (b in 0 until byteWidth) {
                out[base + b] = (bits ushr (b * 8)).toByte()
            }
        }
        return out
    }

    private fun fieldVarint(fieldNum: Int, value: Long): ByteArray =
        concat(listOf(varint((fieldNum shl 3).toLong()), varint(value)))

    private fun fieldBytes(fieldNum: Int, payload: ByteArray): ByteArray =
        concat(listOf(varint(((fieldNum shl 3) or 2).toLong()), varint(payload.size.toLong()), payload))

    private fun fieldString(fieldNum: Int, value: String): ByteArray =
        fieldBytes(fieldNum, value.encodeToByteArray())

    private fun varint(value: Long): ByteArray {
        var remaining = value
        val out = ArrayList<Byte>(10)
        while (true) {
            val low = (remaining and 0x7FL).toInt()
            remaining = remaining ushr 7
            if (remaining == 0L) {
                out.add(low.toByte())
                return out.toByteArray()
            }
            out.add((low or 0x80).toByte())
        }
    }

    private fun concat(parts: List<ByteArray>): ByteArray {
        val total = parts.sumOf { it.size }
        val out = ByteArray(total)
        var offset = 0
        for (part in parts) {
            part.copyInto(out, offset)
            offset += part.size
        }
        return out
    }
}

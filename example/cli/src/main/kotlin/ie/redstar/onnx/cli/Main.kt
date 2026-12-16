package ie.redstar.onnx.cli

import ie.redstar.onnx.OnnxSession
import ie.redstar.onnx.OnnxTensor

private val DEFAULT_VALUES = floatArrayOf(2f, 3f, 4f)

suspend fun main(args: Array<String>) {
    val values = if (args.isEmpty()) DEFAULT_VALUES else args.map(String::toFloat).toFloatArray()
    require(values.size == 3) { "Pass three numbers, for example 2 3 4" }

    val model = checkNotNull(object {}.javaClass.getResourceAsStream("/linear_dynamic.onnx")).use { it.readBytes() }
    OnnxSession.fromBytes(model).use { session ->
        val input = OnnxTensor.Float32(
            values = values,
            shape = longArrayOf(1L, 3L),
        )
        val output = session.runSingle(input) as OnnxTensor.Float32
        println("${values.contentToString()} -> ${output.values.contentToString()}")
    }
}

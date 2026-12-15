package ie.redstar.onnx.cli

import ie.redstar.onnx.FloatTensor
import ie.redstar.onnx.OnnxModelSource
import ie.redstar.onnx.OnnxRuntime

suspend fun main(args: Array<String>) {
    val values = if (args.isEmpty()) floatArrayOf(2f, 3f, 4f) else args.map(String::toFloat).toFloatArray()
    require(values.size == 3) { "Pass three numbers, for example 2 3 4" }

    val model = checkNotNull(OnnxRuntime::class.java.getResource("/linear_dynamic.onnx")).readBytes()
    val session = OnnxRuntime.openSession(OnnxModelSource.Bytes(model))
    try {
        val output = session.runSingle(FloatTensor(values, longArrayOf(1, 3)))
        println("${values.contentToString()} -> ${output.values.contentToString()}")
    } finally {
        session.close()
    }
}

package ie.redstar.onnx.consumer

import ie.redstar.onnx.FloatTensor
import ie.redstar.onnx.OnnxModelSource
import ie.redstar.onnx.OnnxRuntime

/** Clean consumer verification entrypoint referencing only published `io.github.eoinfogarty:onnx-kmp` APIs. */
object ConsumerSmoke {
    fun runtimeVersion(): String = OnnxRuntime.runtimeVersion

    fun isAvailable(): Boolean = OnnxRuntime.isAvailable

    suspend fun runLinearSample(modelBytes: ByteArray): FloatArray {
        val session = OnnxRuntime.openSession(OnnxModelSource.Bytes(modelBytes))
        return try {
            val out = session.runSingle(FloatTensor(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)))
            out.values
        } finally {
            session.close()
        }
    }
}

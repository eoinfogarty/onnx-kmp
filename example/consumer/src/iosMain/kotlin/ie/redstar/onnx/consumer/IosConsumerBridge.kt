package ie.redstar.onnx.consumer

import kotlinx.coroutines.runBlocking

/** Exported symbol keeping ONNX Runtime bridge symbols linked into the iOS static framework. */
fun consumerRuntimeInfo(): String = "${ConsumerSmoke.runtimeVersion()}:${ConsumerSmoke.isAvailable()}"

fun runConsumerLinearModel(modelBytes: ByteArray): FloatArray = runBlocking {
    ConsumerSmoke.runLinearSample(modelBytes)
}

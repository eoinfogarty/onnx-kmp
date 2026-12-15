package ie.redstar.onnx.consumer

internal actual suspend fun loadConsumerModelBytes(): ByteArray =
    Thread.currentThread().contextClassLoader!!
        .getResourceAsStream("linear_dynamic.onnx")!!
        .use { it.readBytes() }

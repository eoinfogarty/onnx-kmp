@file:Suppress("MatchingDeclarationName")

package ie.redstar.onnx

import ai.onnxruntime.NodeInfo
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor as OrtOnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.TensorInfo.OnnxTensorType as OrtTensorType
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.nio.LongBuffer
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

actual object OnnxRuntime {
    actual val runtimeVersion: String = ONNX_RUNTIME_VERSION
    actual val isAvailable: Boolean by lazy { probeAvailability() }

    private fun probeAvailability(): Boolean = try {
        acquireEnvironment()
        true
    } catch (_: OnnxException) {
        false
    }
}

internal actual suspend fun openSessionFromBytes(
    bytes: ByteArray,
    options: OnnxSessionOptions,
): OnnxSession = openJvmSession(options) { env, ortOptions ->
    env.createSession(bytes, ortOptions)
}

internal actual suspend fun openSessionFromPath(
    path: String,
    options: OnnxSessionOptions,
): OnnxSession = openJvmSession(options) { env, ortOptions ->
    env.createSession(path, ortOptions)
}

internal expect fun configureAutoExecutionProvider(ortOptions: OrtSession.SessionOptions): Boolean

private suspend fun openJvmSession(
    options: OnnxSessionOptions,
    create: (OrtEnvironment, OrtSession.SessionOptions) -> OrtSession,
): OnnxSession = openOnIo {
    val env = acquireEnvironment()
    val session = createOrtSession(env, options, create)
    runCatching {
        JvmOnnxSession(environment = env, session = session)
    }.getOrElse { error ->
        session.close()
        if (error is OrtException) throw OnnxException("Failed to inspect ONNX model metadata", error)
        throw error
    }
}

private fun acquireEnvironment(): OrtEnvironment = try {
    OrtEnvironment.getEnvironment()
} catch (error: LinkageError) {
    throw OnnxException("ONNX Runtime native library is unavailable", error)
} catch (error: OrtException) {
    throw OnnxException("Failed to initialize ONNX Runtime environment", error)
}

private fun createOrtSession(
    env: OrtEnvironment,
    options: OnnxSessionOptions,
    create: (OrtEnvironment, OrtSession.SessionOptions) -> OrtSession,
): OrtSession = try {
    openWithAutoEpFallback(env, options, create)
} catch (error: LinkageError) {
    throw OnnxException("ONNX Runtime native library is unavailable", error)
} catch (error: IOException) {
    throw OnnxException("Failed to read ONNX model: ${error.message}", error)
}

private fun openWithAutoEpFallback(
    env: OrtEnvironment,
    options: OnnxSessionOptions,
    create: (OrtEnvironment, OrtSession.SessionOptions) -> OrtSession,
): OrtSession {
    val tryAuto = options.executionProvider == OnnxExecutionProvider.AUTO
    var autoApplied = false
    return try {
        buildOrtOptions(options, applyAutoEp = tryAuto) { applied, ortOptions ->
            autoApplied = applied
            create(env, ortOptions)
        }
    } catch (error: OrtException) {
        if (!autoApplied) throw OnnxException("Failed to open ONNX session: ${error.message}", error)
        // Hardware/accelerator EP failed for this model; fall back cleanly to CPU.
        createCpuFallbackSession(env, options, create)
    } catch (error: IllegalArgumentException) {
        throw OnnxException("Invalid ONNX session configuration: ${error.message}", error)
    }
}

private fun createCpuFallbackSession(
    env: OrtEnvironment,
    options: OnnxSessionOptions,
    create: (OrtEnvironment, OrtSession.SessionOptions) -> OrtSession,
): OrtSession = try {
    buildOrtOptions(options, applyAutoEp = false) { _, ortOptions ->
        create(env, ortOptions)
    }
} catch (error: OrtException) {
    throw OnnxException("Failed to open ONNX session: ${error.message}", error)
}

private inline fun <T> buildOrtOptions(
    options: OnnxSessionOptions,
    applyAutoEp: Boolean,
    block: (autoApplied: Boolean, OrtSession.SessionOptions) -> T,
): T = OrtSession.SessionOptions().use { ortOptions ->
    options.intraOpNumThreads?.let { ortOptions.setIntraOpNumThreads(it) }
    options.interOpNumThreads?.let { ortOptions.setInterOpNumThreads(it) }
    val applied = if (applyAutoEp) configureAutoExecutionProvider(ortOptions) else false
    block(applied, ortOptions)
}

internal class JvmOnnxSession(
    private val environment: OrtEnvironment,
    private val session: OrtSession,
) : OnnxSession {
    private val lock = ReentrantLock()
    private var closed = false

    override val inputs: List<OnnxTensorInfo> =
        extractMetadata(session.inputNames, session.inputInfo)

    override val outputs: List<OnnxTensorInfo> =
        extractMetadata(session.outputNames, session.outputInfo)

    override suspend fun run(
        inputs: Map<String, OnnxTensor>,
        outputNames: List<String>,
    ): Map<String, OnnxTensor> {
        requireOnnx(outputNames.isNotEmpty()) { "At least one output tensor name is required" }
        return withContext(Dispatchers.IO) {
            lock.withLock {
                if (closed) throw OnnxException("ONNX session is closed")
                executeRun(inputs, outputNames)
            }
        }
    }

    override fun close() {
        lock.withLock {
            if (closed) return
            closed = true
            session.close()
        }
    }

    private fun executeRun(
        inputs: Map<String, OnnxTensor>,
        outputNames: List<String>,
    ): Map<String, OnnxTensor> {
        val ortInputs = LinkedHashMap<String, OrtOnnxTensor>(inputs.size)
        return try {
            for ((name, tensor) in inputs) {
                ortInputs[name] = createOrtTensor(tensor)
            }
            val requestedSet = outputNames.toSet()
            session.run(ortInputs, requestedSet).use { result ->
                extractOutputs(result, outputNames)
            }
        } catch (error: OrtException) {
            throw OnnxException("ONNX Runtime inference failed: ${error.message}", error)
        } catch (error: IllegalArgumentException) {
            throw OnnxException("Invalid ONNX input or output tensor: ${error.message}", error)
        } finally {
            for (tensor in ortInputs.values) {
                tensor.close()
            }
        }
    }

    private fun createOrtTensor(tensor: OnnxTensor): OrtOnnxTensor = when (tensor) {
        is OnnxTensor.Float32 ->
            OrtOnnxTensor.createTensor(environment, FloatBuffer.wrap(tensor.values), tensor.shape)
        is OnnxTensor.Int64 ->
            OrtOnnxTensor.createTensor(environment, LongBuffer.wrap(tensor.values), tensor.shape)
        is OnnxTensor.Int32 ->
            OrtOnnxTensor.createTensor(environment, IntBuffer.wrap(tensor.values), tensor.shape)
        is OnnxTensor.UInt8 ->
            OrtOnnxTensor.createTensor(environment, ByteBuffer.wrap(tensor.values), tensor.shape, OnnxJavaType.UINT8)
        is OnnxTensor.Bool -> {
            val encoded = ByteArray(tensor.values.size) { i -> if (tensor.values[i]) 1 else 0 }
            OrtOnnxTensor.createTensor(environment, ByteBuffer.wrap(encoded), tensor.shape, OnnxJavaType.BOOL)
        }
    }

    private fun extractOutputs(
        result: OrtSession.Result,
        outputNames: List<String>,
    ): Map<String, OnnxTensor> {
        val outputMap = LinkedHashMap<String, OnnxTensor>(outputNames.size)
        for (name in outputNames) {
            val value = requireOnnxNotNull(result.get(name).orElse(null)) {
                "Missing output tensor '$name'"
            }
            val tensor = requireOnnxNotNull(value as? OrtOnnxTensor) {
                "Output '$name' is not a tensor"
            }
            outputMap[name] = decodeOrtTensor(name, tensor)
        }
        return outputMap
    }

    private fun decodeOrtTensor(name: String, tensor: OrtOnnxTensor): OnnxTensor {
        val info = tensor.info
        val shape = info.shape
        val count = validatedConcreteElementCount(name, shape)
        return when (val type = mapElementType(info.onnxType)) {
            OnnxElementType.FLOAT32 -> OnnxTensor.Float32(readFloats(name, tensor, count), shape)
            OnnxElementType.INT64 -> OnnxTensor.Int64(readLongs(name, tensor, count), shape)
            OnnxElementType.INT32 -> OnnxTensor.Int32(readInts(name, tensor, count), shape)
            OnnxElementType.UINT8 -> OnnxTensor.UInt8(readBytes(name, tensor, count), shape)
            OnnxElementType.BOOL -> {
                val bytes = readBytes(name, tensor, count)
                OnnxTensor.Bool(BooleanArray(count) { bytes[it] != 0.toByte() }, shape)
            }
            else -> throw OnnxException("Unsupported output tensor type $type for '$name'")
        }
    }

    private fun readFloats(name: String, tensor: OrtOnnxTensor, count: Int): FloatArray {
        val buffer = tensor.floatBuffer
        requireOnnx(buffer.remaining() == count) {
            "Output tensor '$name' buffer size ${buffer.remaining()} != expected $count"
        }
        return if (buffer.hasArray() && buffer.arrayOffset() == 0 && buffer.array().size == count) {
            buffer.array()
        } else {
            FloatArray(count).also { buffer.get(it) }
        }
    }

    private fun readLongs(name: String, tensor: OrtOnnxTensor, count: Int): LongArray {
        val buffer = tensor.longBuffer
        requireOnnx(buffer.remaining() == count) {
            "Output tensor '$name' buffer size ${buffer.remaining()} != expected $count"
        }
        return if (buffer.hasArray() && buffer.arrayOffset() == 0 && buffer.array().size == count) {
            buffer.array()
        } else {
            LongArray(count).also { buffer.get(it) }
        }
    }

    private fun readInts(name: String, tensor: OrtOnnxTensor, count: Int): IntArray {
        val buffer = tensor.intBuffer
        requireOnnx(buffer.remaining() == count) {
            "Output tensor '$name' buffer size ${buffer.remaining()} != expected $count"
        }
        return if (buffer.hasArray() && buffer.arrayOffset() == 0 && buffer.array().size == count) {
            buffer.array()
        } else {
            IntArray(count).also { buffer.get(it) }
        }
    }

    private fun readBytes(name: String, tensor: OrtOnnxTensor, count: Int): ByteArray {
        val buffer = tensor.byteBuffer
        requireOnnx(buffer.remaining() == count) {
            "Output tensor '$name' buffer size ${buffer.remaining()} != expected $count"
        }
        return if (buffer.hasArray() && buffer.arrayOffset() == 0 && buffer.array().size == count) {
            buffer.array()
        } else {
            ByteArray(count).also { buffer.get(it) }
        }
    }

    private fun extractMetadata(
        names: Iterable<String>,
        infoMap: Map<String, NodeInfo>,
    ): List<OnnxTensorInfo> = names.map { name ->
        val nodeInfo = infoMap[name]?.info as? TensorInfo
        if (nodeInfo == null) {
            OnnxTensorInfo(name, OnnxElementType.UNKNOWN, LongArray(0))
        } else {
            val shape = nodeInfo.shape
            val normalizedShape = LongArray(shape.size) { shape[it].coerceAtLeast(-1L) }
            OnnxTensorInfo(name, mapElementType(nodeInfo.onnxType), normalizedShape)
        }
    }

    // OnnxJavaType uses the same signed storage type for e.g. UINT32 and INT32.
    private fun mapElementType(type: OrtTensorType): OnnxElementType = when (type) {
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT -> OnnxElementType.FLOAT32
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 -> OnnxElementType.FLOAT16
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE -> OnnxElementType.FLOAT64
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 -> OnnxElementType.INT8
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 -> OnnxElementType.UINT8
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16 -> OnnxElementType.INT16
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 -> OnnxElementType.UINT16
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 -> OnnxElementType.INT32
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32 -> OnnxElementType.UINT32
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 -> OnnxElementType.INT64
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64 -> OnnxElementType.UINT64
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL -> OnnxElementType.BOOL
        OrtTensorType.ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING -> OnnxElementType.STRING
        else -> OnnxElementType.UNKNOWN
    }
}

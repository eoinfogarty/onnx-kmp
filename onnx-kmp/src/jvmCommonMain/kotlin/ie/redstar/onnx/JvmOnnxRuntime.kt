package ie.redstar.onnx

import ai.onnxruntime.NodeInfo
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.IOException
import java.nio.FloatBuffer

internal object JvmOnnxRuntime {
    val isAvailable: Boolean by lazy { probeAvailability() }

    private fun probeAvailability(): Boolean = try {
        OrtEnvironment.getEnvironment()
        true
    } catch (_: LinkageError) {
        false
    } catch (_: OrtException) {
        false
    }

    suspend fun openSession(
        source: OnnxModelSource,
        options: OnnxSessionOptions,
    ): OnnxSession {
        if (source is OnnxModelSource.WebUrl) {
            throw OnnxUnavailableException("OnnxModelSource.WebUrl is not supported on JVM or Android")
        }
        return withContext(Dispatchers.IO) {
            val env = acquireEnvironment()
            val session = createOrtSession(env, source, options)
            try {
                JvmOnnxSession(
                    environment = env,
                    session = session,
                    maxOutputElements = options.maxOutputElements,
                )
            } catch (error: OrtException) {
                session.close()
                throw OnnxInferenceException("Failed to inspect ONNX model metadata", error)
            }
        }
    }

    private fun acquireEnvironment(): OrtEnvironment = try {
        OrtEnvironment.getEnvironment()
    } catch (error: LinkageError) {
        throw OnnxUnavailableException("ONNX Runtime native library is unavailable", error)
    } catch (error: OrtException) {
        throw OnnxUnavailableException("Failed to initialize ONNX Runtime environment", error)
    }

    private fun createOrtSession(
        env: OrtEnvironment,
        source: OnnxModelSource,
        options: OnnxSessionOptions,
    ): OrtSession = try {
        OrtSession.SessionOptions().use { ortOptions ->
            options.intraOpNumThreads?.let { ortOptions.setIntraOpNumThreads(it) }
            options.interOpNumThreads?.let { ortOptions.setInterOpNumThreads(it) }
            when (source) {
                is OnnxModelSource.FilePath -> env.createSession(source.path, ortOptions)
                is OnnxModelSource.Bytes -> env.createSession(source.bytes, ortOptions)
                is OnnxModelSource.WebUrl ->
                    throw OnnxUnavailableException("OnnxModelSource.WebUrl is not supported on JVM or Android")
            }
        }
    } catch (error: LinkageError) {
        throw OnnxUnavailableException("ONNX Runtime native library is unavailable", error)
    } catch (error: OrtException) {
        throw OnnxInferenceException("Failed to open ONNX session: ${error.message}", error)
    } catch (error: IOException) {
        throw OnnxInferenceException("Failed to read ONNX model: ${error.message}", error)
    } catch (error: IllegalArgumentException) {
        throw OnnxInferenceException("Invalid ONNX session configuration: ${error.message}", error)
    }
}

internal class JvmOnnxSession(
    private val environment: OrtEnvironment,
    private val session: OrtSession,
    private val maxOutputElements: Int,
) : OnnxSession {
    private val mutex = Mutex()
    private var closed = false

    override val inputs: List<OnnxTensorInfo> =
        extractMetadata(session.inputNames, session.inputInfo)

    override val outputs: List<OnnxTensorInfo> =
        extractMetadata(session.outputNames, session.outputInfo)

    override suspend fun run(
        inputs: Map<String, FloatTensor>,
        outputNames: List<String>,
    ): Map<String, FloatTensor> {
        if (outputNames.isEmpty()) {
            throw OnnxInferenceException("At least one output tensor name is required")
        }
        return withContext(Dispatchers.IO) {
            mutex.withLock {
                if (closed) {
                    throw OnnxSessionClosedException()
                }
                executeRun(inputs, outputNames)
            }
        }
    }

    override suspend fun close() {
        withContext(NonCancellable + Dispatchers.IO) {
            mutex.withLock {
                if (!closed) {
                    closed = true
                    session.close()
                }
            }
        }
    }

    private fun executeRun(
        inputs: Map<String, FloatTensor>,
        outputNames: List<String>,
    ): Map<String, FloatTensor> {
        val ortInputs = LinkedHashMap<String, OnnxTensor>(inputs.size)
        return try {
            for ((name, tensor) in inputs) {
                val buffer = if (tensor.values.isEmpty()) {
                    FloatBuffer.allocate(0)
                } else {
                    FloatBuffer.wrap(tensor.values)
                }
                ortInputs[name] = OnnxTensor.createTensor(environment, buffer, tensor.shape)
            }
            val requestedSet = outputNames.toSet()
            session.run(ortInputs, requestedSet).use { result ->
                extractOutputs(result, outputNames)
            }
        } catch (error: OrtException) {
            throw OnnxInferenceException("ONNX Runtime inference failed: ${error.message}", error)
        } catch (error: IllegalArgumentException) {
            throw OnnxInferenceException("Invalid ONNX input or output tensor: ${error.message}", error)
        } finally {
            for (tensor in ortInputs.values) {
                tensor.close()
            }
        }
    }

    private fun extractOutputs(
        result: OrtSession.Result,
        outputNames: List<String>,
    ): Map<String, FloatTensor> {
        val outputMap = LinkedHashMap<String, FloatTensor>(outputNames.size)
        for (name in outputNames) {
            val value = requireInferenceNotNull(result.get(name).orElse(null)) {
                "Missing output tensor '$name'"
            }
            val tensor = requireInferenceNotNull(value as? OnnxTensor) {
                "Output '$name' is not a tensor"
            }
            val info = tensor.info
            requireInference(info.type == OnnxJavaType.FLOAT) {
                "Expected float32 output tensor '$name', got ${info.type}"
            }
            val shape = info.shape
            val elementCount = validatedConcreteElementCount(name, shape, maxOutputElements)
            val values = FloatArray(elementCount)
            if (elementCount > 0) {
                val buffer = tensor.floatBuffer
                requireInference(buffer.remaining() == elementCount) {
                    "Output tensor '$name' buffer size ${buffer.remaining()} != expected $elementCount"
                }
                buffer.get(values)
            }
            outputMap[name] = FloatTensor(values, shape)
        }
        return outputMap
    }

    private companion object {
        fun extractMetadata(
            names: Iterable<String>,
            infoMap: Map<String, NodeInfo>,
        ): List<OnnxTensorInfo> = names.map { name ->
            val nodeInfo = infoMap[name]?.info as? TensorInfo
            if (nodeInfo == null) {
                OnnxTensorInfo(name, OnnxElementType.UNKNOWN, LongArray(0))
            } else {
                val normalizedShape = LongArray(nodeInfo.shape.size) { index ->
                    val dim = nodeInfo.shape[index]
                    if (dim < 0L) -1L else dim
                }
                OnnxTensorInfo(name, mapElementType(nodeInfo.type), normalizedShape)
            }
        }

        fun mapElementType(type: OnnxJavaType): OnnxElementType = when (type) {
            OnnxJavaType.FLOAT -> OnnxElementType.FLOAT32
            OnnxJavaType.FLOAT16 -> OnnxElementType.FLOAT16
            OnnxJavaType.DOUBLE -> OnnxElementType.FLOAT64
            OnnxJavaType.INT8 -> OnnxElementType.INT8
            OnnxJavaType.UINT8 -> OnnxElementType.UINT8
            OnnxJavaType.INT16 -> OnnxElementType.INT16
            OnnxJavaType.INT32 -> OnnxElementType.INT32
            OnnxJavaType.INT64 -> OnnxElementType.INT64
            OnnxJavaType.BOOL -> OnnxElementType.BOOL
            OnnxJavaType.STRING -> OnnxElementType.STRING
            else -> OnnxElementType.UNKNOWN
        }
    }
}

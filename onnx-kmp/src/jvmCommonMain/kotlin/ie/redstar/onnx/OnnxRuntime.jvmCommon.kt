package ie.redstar.onnx

import ai.onnxruntime.NodeInfo
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.IOException
import java.nio.FloatBuffer

actual object OnnxRuntime {
    actual val runtimeVersion: String = ONNX_RUNTIME_VERSION
    actual val isAvailable: Boolean by lazy { probeAvailability() }

    private fun probeAvailability(): Boolean = try {
        acquireEnvironment()
        true
    } catch (_: OnnxUnavailableException) {
        false
    }

    actual suspend fun openSession(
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
) : SerializedOnnxSession(Dispatchers.IO) {
    override val inputs: List<OnnxTensorInfo> =
        extractMetadata(session.inputNames, session.inputInfo)

    override val outputs: List<OnnxTensorInfo> =
        extractMetadata(session.outputNames, session.outputInfo)

    override suspend fun release() = session.close()

    override suspend fun executeRun(
        inputs: Map<String, FloatTensor>,
        outputNames: List<String>,
    ): Map<String, FloatTensor> {
        val ortInputs = LinkedHashMap<String, OnnxTensor>(inputs.size)
        return try {
            for ((name, tensor) in inputs) {
                val buffer = FloatBuffer.wrap(tensor.values)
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
            // ORT returns a detached heap copy for float32. Reuse it when it spans the entire array.
            val buffer = tensor.floatBuffer
            requireInference(buffer.remaining() == elementCount) {
                "Output tensor '$name' buffer size ${buffer.remaining()} != expected $elementCount"
            }
            val values = if (buffer.hasArray() && buffer.array().size == elementCount) {
                buffer.array()
            } else {
                FloatArray(elementCount).also { buffer.get(it) }
            }
            outputMap[name] = FloatTensor(values, shape)
        }
        return outputMap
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
            OnnxTensorInfo(name, mapElementType(nodeInfo.type), normalizedShape)
        }
    }

    private fun mapElementType(type: OnnxJavaType): OnnxElementType = when (type) {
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

@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package ie.redstar.onnx

import kotlin.js.JsAny
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlinx.coroutines.test.runTest

class WasmWorkerProtocolTest {
    private class FakeWorkerHandle : OnnxWorkerHandle {
        lateinit var onMsg: (Int, JsAny?, String?) -> Unit
        lateinit var onErr: (String) -> Unit
        var terminated = false
        var lastExecutionProvider: String? = null
        var failNextRunWithWorkerError: String? = null

        override fun setCallbacks(
            onMessage: (id: Int, payload: JsAny?, error: String?) -> Unit,
            onError: (String) -> Unit,
        ) {
            onMsg = onMessage
            onErr = onError
        }

        override fun postInit(
            id: Int,
            bytes: ByteArray?,
            modelUrl: String?,
            options: OnnxSessionOptions,
            ortAssetBaseUrl: String?,
        ) {
            lastExecutionProvider = if (options.executionProvider == OnnxExecutionProvider.AUTO) "auto" else "cpu"
            onMsg(id, fakeInitPayload(), null)
        }

        override fun postRun(
            id: Int,
            inputs: Map<String, OnnxTensor>,
            outputNames: List<String>,
        ) {
            failNextRunWithWorkerError?.let { err ->
                onErr(err)
                return
            }
            onMsg(id, null, "Synthetic worker error")
        }

        override fun terminate() {
            terminated = true
        }
    }

    @Test
    fun terminatesIdempotentlyOnCloseAndRejectsPostCloseRuns() = runTest {
        val fake = FakeWorkerHandle()
        val session = WasmOnnxSession(fake, OnnxSessionOptions(executionProvider = OnnxExecutionProvider.AUTO))
        session.initialize(modelUrl = "https://example.com/model.onnx")
        assertEquals("auto", fake.lastExecutionProvider)
        assertEquals("x", session.inputs[0].name)
        assertEquals(-1L, session.inputs[0].shape[0])
        assertEquals(OnnxElementType.FLOAT32, session.outputs[0].elementType)

        assertFailsWith<OnnxException> {
            session.runSingle(OnnxTensor.Float32(floatArrayOf(1f), longArrayOf(1L)))
        }

        session.close()
        session.close()
        assertTrue(fake.terminated)
        assertFailsWith<OnnxException> {
            session.runSingle(OnnxTensor.Float32(floatArrayOf(1f), longArrayOf(1L)))
        }
    }

    @Test
    fun propagatesWorkerCrashAndTerminatesOnClose() = runTest {
        val fake = FakeWorkerHandle()
        val session = WasmOnnxSession(fake, OnnxSessionOptions())
        session.initialize(bytes = byteArrayOf(1))

        fake.failNextRunWithWorkerError = "Worker crashed"
        assertFailsWith<OnnxException> {
            session.runSingle(OnnxTensor.Float32(floatArrayOf(1f), longArrayOf(1L)))
        }

        session.close()
        assertTrue(fake.terminated)
        assertFailsWith<OnnxException> {
            session.run(mapOf("x" to OnnxTensor.Float32(floatArrayOf(1f), longArrayOf(1L))))
        }
    }
}

@JsFun(
    """
    () => ({
      inputs: [{ name: "x", elementType: "float32", shape: [-1] }],
      outputs: [{ name: "y", elementType: "float32", shape: [-1] }]
    })
    """,
)
private external fun fakeInitPayload(): JsAny

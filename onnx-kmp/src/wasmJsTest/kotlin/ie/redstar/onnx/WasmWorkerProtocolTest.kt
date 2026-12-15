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
        var closeCount = 0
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
            sourceKind: String,
            modelBytes: JsAny?,
            modelUrl: String?,
            intraOpNumThreads: Int?,
            interOpNumThreads: Int?,
            webOrtAssetBaseUrl: String?,
        ) {
            onMsg(id, fakeInitPayload(), null)
        }

        override fun postRun(
            id: Int,
            inputs: List<Pair<String, FloatTensor>>,
            outputNames: List<String>,
            maxOutputElements: Int,
        ) {
            failNextRunWithWorkerError?.let { err ->
                onErr(err)
                return
            }
            onMsg(id, null, "Synthetic worker error")
        }

        override fun postClose(id: Int) {
            closeCount += 1
            onMsg(id, fakeClosePayload(), null)
        }

        override fun terminate() {
            terminated = true
        }
    }

    @Test
    fun sendsCloseOnceAndTerminatesIdempotentlyWhenHealthy() = runTest {
        val fake = FakeWorkerHandle()
        val session = WasmOnnxSession(fake, OnnxSessionOptions.DEFAULT_MAX_OUTPUT_ELEMENTS)
        session.initialize(
            OnnxModelSource.WebUrl("https://example.com/model.onnx"),
            OnnxSessionOptions(),
        )
        assertEquals("x", session.inputs[0].name)
        assertEquals(-1L, session.inputs[0].shape[0])
        assertEquals(OnnxElementType.FLOAT32, session.outputs[0].elementType)

        assertFailsWith<OnnxInferenceException> {
            session.runSingle(FloatTensor(floatArrayOf(1f), longArrayOf(1L)))
        }

        session.close()
        session.close()
        assertTrue(fake.terminated)
        assertEquals(1, fake.closeCount)
        assertFailsWith<OnnxSessionClosedException> {
            session.runSingle(FloatTensor(floatArrayOf(1f), longArrayOf(1L)))
        }
    }

    @Test
    fun propagatesWorkerCrashAndTerminatesWithoutCloseHandshake() = runTest {
        val fake = FakeWorkerHandle()
        val session = WasmOnnxSession(fake, OnnxSessionOptions.DEFAULT_MAX_OUTPUT_ELEMENTS)
        session.initialize(
            OnnxModelSource.WebUrl("https://example.com/model.onnx"),
            OnnxSessionOptions(),
        )

        fake.failNextRunWithWorkerError = "Worker crashed"
        assertFailsWith<OnnxInferenceException> {
            session.runSingle(FloatTensor(floatArrayOf(1f), longArrayOf(1L)))
        }

        session.close()
        assertTrue(fake.terminated)
        assertEquals(0, fake.closeCount)
        assertFailsWith<OnnxSessionClosedException> {
            session.run(mapOf("x" to FloatTensor(floatArrayOf(1f), longArrayOf(1L))))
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

@JsFun("() => ({ ok: true })")
private external fun fakeClosePayload(): JsAny

@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package ie.redstar.onnx

import kotlin.js.JsAny
import kotlin.js.Promise
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.await
import kotlinx.coroutines.test.runTest

internal actual suspend fun loadFixtureBytes(name: String): ByteArray {
    val jsBytes = fetchBinary("/fixtures/$name").await<JsAny>()
    val length = jsBytesLength(jsBytes)
    return ByteArray(length) { index -> jsByteAt(jsBytes, index).toByte() }
}

internal actual fun fixtureFilePathOrNull(name: String): String? = null

internal actual fun fixtureWebUrlOrNull(name: String): String? = "/fixtures/$name"

class WasmBrowserSessionTest {
    @Test
    fun webOnnxRuntimeIsAvailable() {
        assertTrue(OnnxRuntime.isAvailable)
    }

    @Test
    fun loadsWithExplicitWebOrtAssetBaseUrl() = runTest {
        val session = OnnxRuntime.openSession(
            source = OnnxModelSource.WebUrl("/fixtures/linear_dynamic.onnx"),
            options = OnnxSessionOptions(
                intraOpNumThreads = 1,
                webOrtAssetBaseUrl = "/custom-ort/",
            ),
        )
        try {
            val out = session.runSingle(FloatTensor(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)))
            assertEquals(listOf(1L, 2L), out.shape.toList())
            assertTrue(abs(-1.75f - out.values[0]) <= 1e-4f)
            assertTrue(abs(7.5f - out.values[1]) <= 1e-4f)
        } finally {
            session.close()
        }
    }
}

@JsFun(
    """
    (url) => fetch(url).then((res) => {
      if (!res.ok) throw new Error("Failed to fetch fixture " + url + ": HTTP " + res.status);
      return res.arrayBuffer().then((buf) => new Uint8Array(buf));
    })
    """,
)
private external fun fetchBinary(url: String): Promise<JsAny>

@JsFun("(arr) => arr.length")
private external fun jsBytesLength(arr: JsAny): Int

@JsFun("(arr, i) => arr[i]")
private external fun jsByteAt(arr: JsAny, i: Int): Int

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
    fun loadsWithFromUrlAndFromBytesWithExplicitOrtAssetBaseUrl() = runTest {
        val input = OnnxTensor.Float32(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L))
        OnnxSession.fromUrl(
            url = "/fixtures/linear_dynamic.onnx",
            ortAssetBaseUrl = "/custom-ort/",
        ).use { session ->
            val out = session.runSingle(input) as OnnxTensor.Float32
            assertEquals(listOf(1L, 2L), out.shape.toList())
            assertTrue(abs(-1.75f - out.values[0]) <= 1e-4f)
            assertTrue(abs(7.5f - out.values[1]) <= 1e-4f)
        }

        val bytes = loadFixtureBytes("linear_dynamic.onnx")
        OnnxSession.fromBytes(
            bytes = bytes,
            ortAssetBaseUrl = "/custom-ort/",
        ).use { session ->
            val out = session.runSingle(input) as OnnxTensor.Float32
            assertTrue(abs(-1.75f - out.values[0]) <= 1e-4f)
            assertTrue(abs(7.5f - out.values[1]) <= 1e-4f)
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

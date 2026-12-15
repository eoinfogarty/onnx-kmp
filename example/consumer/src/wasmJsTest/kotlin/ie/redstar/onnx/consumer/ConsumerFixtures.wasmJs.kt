@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package ie.redstar.onnx.consumer

import kotlin.js.JsAny
import kotlin.js.Promise
import kotlinx.coroutines.await

internal actual suspend fun loadConsumerModelBytes(): ByteArray {
    val jsBytes = fetchModel("/linear_dynamic.onnx").await<JsAny>()
    return ByteArray(jsBytesLen(jsBytes)) { i -> jsByteVal(jsBytes, i).toByte() }
}

@JsFun("(u) => fetch(u).then((r) => r.arrayBuffer()).then((b) => new Uint8Array(b))")
private external fun fetchModel(url: String): Promise<JsAny>

@JsFun("(a) => a.length")
private external fun jsBytesLen(a: JsAny): Int

@JsFun("(a, i) => a[i]")
private external fun jsByteVal(a: JsAny, i: Int): Int

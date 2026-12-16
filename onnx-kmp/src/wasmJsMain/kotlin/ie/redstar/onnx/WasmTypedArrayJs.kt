@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package ie.redstar.onnx

import kotlin.js.JsAny

@JsFun("() => typeof wasmExports !== 'undefined' && wasmExports?.memory?.buffer instanceof ArrayBuffer")
internal external fun hasWasmMemory(): Boolean

@JsFun("(length) => new Float32Array(length)")
internal external fun newJsFloat32Array(length: Int): JsAny

@JsFun("(length) => new BigInt64Array(length)")
internal external fun newJsBigInt64Array(length: Int): JsAny

@JsFun("(length) => new Int32Array(length)")
internal external fun newJsInt32Array(length: Int): JsAny

@JsFun("(length) => new Uint8Array(length)")
internal external fun newJsUint8Array(length: Int): JsAny

@JsFun("(arr) => arr.length")
internal external fun jsArrayLikeLength(arr: JsAny): Int

@JsFun("(arr, index, value) => { arr[index] = value; }")
internal external fun jsFloat32Set(arr: JsAny, index: Int, value: Float)

@JsFun("(arr, index) => arr[index]")
internal external fun jsFloat32Get(arr: JsAny, index: Int): Float

@JsFun("(arr, index, lo, hi) => { arr[index] = (BigInt(hi) << 32n) | BigInt(lo >>> 0); }")
internal external fun jsBigInt64SetParts(arr: JsAny, index: Int, lo: Int, hi: Int)

@JsFun("(arr, index) => Number(BigInt.asIntN(32, arr[index]))")
internal external fun jsBigInt64GetLo(arr: JsAny, index: Int): Int

@JsFun("(arr, index) => Number(BigInt.asIntN(32, arr[index] >> 32n))")
internal external fun jsBigInt64GetHi(arr: JsAny, index: Int): Int

@JsFun("(arr, index, value) => { arr[index] = value; }")
internal external fun jsIntSet(arr: JsAny, index: Int, value: Int)

@JsFun("(arr, index) => arr[index]")
internal external fun jsIntGet(arr: JsAny, index: Int): Int

@JsFun(
    """
    (ptr, target, byteOffset, byteCount) => {
      new Uint8Array(target.buffer, target.byteOffset + byteOffset, byteCount)
        .set(new Uint8Array(wasmExports.memory.buffer, ptr, byteCount));
    }
    """,
)
internal external fun copyLinearBytesToJs(ptr: Int, target: JsAny, byteOffset: Double, byteCount: Int)

@JsFun(
    """
    (source, byteOffset, ptr, byteCount) => {
      new Uint8Array(wasmExports.memory.buffer, ptr, byteCount)
        .set(new Uint8Array(source.buffer, source.byteOffset + byteOffset, byteCount));
    }
    """,
)
internal external fun copyJsBytesToLinear(source: JsAny, byteOffset: Double, ptr: Int, byteCount: Int)

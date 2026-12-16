@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)
@file:Suppress("TooManyFunctions")

package ie.redstar.onnx

import kotlin.js.JsAny

@JsFun("() => typeof wasmExports !== 'undefined' && wasmExports?.memory?.buffer instanceof ArrayBuffer")
internal external fun hasWasmMemory(): Boolean

@JsFun("() => new Uint16Array(new Uint8Array([1, 0]).buffer)[0] === 1")
internal external fun isLittleEndian(): Boolean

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
internal external fun jsInt32Set(arr: JsAny, index: Int, value: Int)

@JsFun("(arr, index) => arr[index]")
internal external fun jsInt32Get(arr: JsAny, index: Int): Int

@JsFun("(arr, index, value) => { arr[index] = value; }")
internal external fun jsUint8Set(arr: JsAny, index: Int, value: Int)

@JsFun("(arr, index) => arr[index]")
internal external fun jsUint8Get(arr: JsAny, index: Int): Int

@JsFun(
    """
    (ptr, target, offset, count) => {
      target.set(new Float32Array(wasmExports.memory.buffer, ptr, count), offset);
    }
    """,
)
internal external fun copyLinearToJsFloat32(ptr: Int, target: JsAny, offset: Int, count: Int)

@JsFun(
    """
    (source, offset, ptr, count) => {
      new Float32Array(wasmExports.memory.buffer, ptr, count).set(source.subarray(offset, offset + count));
    }
    """,
)
internal external fun copyJsFloat32ToLinear(source: JsAny, offset: Int, ptr: Int, count: Int)

@JsFun(
    """
    (ptr, target, offset, count) => {
      target.set(new BigInt64Array(wasmExports.memory.buffer, ptr, count), offset);
    }
    """,
)
internal external fun copyLinearToJsBigInt64(ptr: Int, target: JsAny, offset: Int, count: Int)

@JsFun(
    """
    (source, offset, ptr, count) => {
      new BigInt64Array(wasmExports.memory.buffer, ptr, count).set(source.subarray(offset, offset + count));
    }
    """,
)
internal external fun copyJsBigInt64ToLinear(source: JsAny, offset: Int, ptr: Int, count: Int)

@JsFun(
    """
    (ptr, target, offset, count) => {
      target.set(new Int32Array(wasmExports.memory.buffer, ptr, count), offset);
    }
    """,
)
internal external fun copyLinearToJsInt32(ptr: Int, target: JsAny, offset: Int, count: Int)

@JsFun(
    """
    (source, offset, ptr, count) => {
      new Int32Array(wasmExports.memory.buffer, ptr, count).set(source.subarray(offset, offset + count));
    }
    """,
)
internal external fun copyJsInt32ToLinear(source: JsAny, offset: Int, ptr: Int, count: Int)

@JsFun(
    """
    (ptr, target, offset, count) => {
      target.set(new Uint8Array(wasmExports.memory.buffer, ptr, count), offset);
    }
    """,
)
internal external fun copyLinearToJsUint8(ptr: Int, target: JsAny, offset: Int, count: Int)

@JsFun(
    """
    (source, offset, ptr, count) => {
      new Uint8Array(wasmExports.memory.buffer, ptr, count).set(source.subarray(offset, offset + count));
    }
    """,
)
internal external fun copyJsUint8ToLinear(source: JsAny, offset: Int, ptr: Int, count: Int)

@file:OptIn(kotlin.js.ExperimentalWasmJsInterop::class)

package ie.redstar.onnx

import kotlin.js.JsAny

@JsFun("() => []")
internal external fun newJsArray(): JsAny

@JsFun("(arr, v) => { arr.push(v); }")
internal external fun pushJsNumber(arr: JsAny, v: Double)

@JsFun("(arr, v) => { arr.push(v); }")
internal external fun pushJsString(arr: JsAny, v: String)

@JsFun("(obj, key) => obj?.[key] ?? null")
internal external fun jsProp(obj: JsAny, key: String): JsAny?

@JsFun("(arr) => (Array.isArray(arr) ? arr.length : 0)")
internal external fun jsListLength(arr: JsAny?): Int

@JsFun("(arr, i) => arr[i]")
internal external fun jsListGet(arr: JsAny, i: Int): JsAny

@JsFun("(obj, key) => String(obj?.[key] ?? '')")
internal external fun jsStringProp(obj: JsAny, key: String): String

@JsFun("(arr, i) => Number(arr[i])")
internal external fun jsNumberAt(arr: JsAny, i: Int): Double

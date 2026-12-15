package ie.redstar.onnx.consumer

import kotlinx.coroutines.MainScope
import kotlinx.coroutines.launch

/** Minimal browser executable entrypoint so Webpack bundles worker and onnxruntime-web resources end-to-end. */
fun main() {
    val available = ConsumerSmoke.isAvailable()
    val version = ConsumerSmoke.runtimeVersion()
    if (!available || version.isBlank()) {
        MainScope().launch {
            ConsumerSmoke.runLinearSample(byteArrayOf(0))
        }
    }
}

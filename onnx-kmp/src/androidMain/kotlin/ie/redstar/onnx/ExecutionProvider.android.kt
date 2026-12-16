@file:Suppress("MatchingDeclarationName")

package ie.redstar.onnx

import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession

internal actual fun configureAutoExecutionProvider(ortOptions: OrtSession.SessionOptions): Boolean =
    try {
        ortOptions.addXnnpack(emptyMap())
        true
    } catch (_: OrtException) {
        false
    }

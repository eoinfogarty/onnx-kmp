@file:Suppress("MatchingDeclarationName")

package ie.redstar.onnx

import ai.onnxruntime.OrtSession

internal actual fun configureAutoExecutionProvider(ortOptions: OrtSession.SessionOptions): Boolean = false

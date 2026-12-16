package ie.redstar.onnx

/** Opens an [OnnxSession] from a local model file at [path]. */
suspend fun OnnxSession.Companion.fromPath(
    path: String,
    options: OnnxSessionOptions = OnnxSessionOptions(),
): OnnxSession {
    require(path.isNotBlank()) { "Model file path must not be blank" }
    return openSessionFromPath(path, options)
}

internal expect suspend fun openSessionFromPath(
    path: String,
    options: OnnxSessionOptions,
): OnnxSession

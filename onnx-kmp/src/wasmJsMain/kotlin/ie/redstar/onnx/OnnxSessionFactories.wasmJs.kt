@file:Suppress("MatchingDeclarationName")

package ie.redstar.onnx

/** Opens an [OnnxSession] by fetching the ONNX model at [url] inside the browser Web Worker. */
suspend fun OnnxSession.Companion.fromUrl(
    url: String,
    options: OnnxSessionOptions = OnnxSessionOptions(),
    ortAssetBaseUrl: String? = null,
): OnnxSession {
    require(url.isNotBlank()) { "Model URL must not be blank" }
    require(ortAssetBaseUrl == null || ortAssetBaseUrl.isNotBlank()) {
        "ortAssetBaseUrl must not be blank when provided"
    }
    return openWebSessionFromUrl(url, options, ortAssetBaseUrl)
}

/**
 * Opens an [OnnxSession] from in-memory model [bytes] while loading `onnxruntime-web` `.wasm`
 * assets from [ortAssetBaseUrl].
 */
suspend fun OnnxSession.Companion.fromBytes(
    bytes: ByteArray,
    options: OnnxSessionOptions = OnnxSessionOptions(),
    ortAssetBaseUrl: String,
): OnnxSession {
    require(bytes.isNotEmpty()) { "Model byte array must not be empty" }
    require(ortAssetBaseUrl.isNotBlank()) { "ortAssetBaseUrl must not be blank" }
    return openWebSessionFromBytes(bytes, options, ortAssetBaseUrl)
}

package ie.redstar.onnx

internal expect suspend fun loadFixtureBytes(name: String): ByteArray

internal expect fun fixtureFilePathOrNull(name: String): String?

internal expect fun fixtureWebUrlOrNull(name: String): String?

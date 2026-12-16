package ie.redstar.onnx

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertTrue

class JvmAvailabilityTest {
    @Test
    fun desktopOnnxRuntimeIsAvailable() {
        assertTrue(OnnxRuntime.isAvailable)
    }

    @Test
    fun checkedInLinearDynamicFixtureMatchesKotlinBuilder() {
        val path = "ie/redstar/onnx/fixtures/linear_dynamic.onnx"
        val stream = Thread.currentThread().contextClassLoader?.getResourceAsStream(path)
            ?: error("Missing test fixture: $path")
        val fixtureBytes = stream.use { it.readBytes() }
        assertContentEquals(SyntheticOnnxModels.linearDynamic(), fixtureBytes)
    }
}

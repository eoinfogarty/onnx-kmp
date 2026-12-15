package ie.redstar.onnx

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.test.runTest

class OnnxConformanceTest {
    @Test
    fun reportsPinnedRuntimeVersion() {
        assertEquals("1.30.0", OnnxRuntime.runtimeVersion)
    }

    @Test
    fun runsDynamicLinearModelFromBytes() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest
        val session = OnnxRuntime.openSession(
            OnnxModelSource.Bytes(loadFixtureBytes("linear_dynamic.onnx")),
            OnnxSessionOptions(intraOpNumThreads = 1, interOpNumThreads = 1),
        )
        try {
            assertEquals(1, session.inputs.size)
            assertEquals("input", session.inputs[0].name)
            assertEquals(OnnxElementType.FLOAT32, session.inputs[0].elementType)
            assertEquals(listOf(-1L, 3L), session.inputs[0].shape.toList())

            assertEquals(1, session.outputs.size)
            assertEquals("output", session.outputs[0].name)
            assertEquals(OnnxElementType.FLOAT32, session.outputs[0].elementType)
            assertEquals(listOf(-1L, 2L), session.outputs[0].shape.toList())

            val single = session.runSingle(
                FloatTensor(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)),
            )
            assertEquals(listOf(1L, 2L), single.shape.toList())
            assertFloatArrayClose(floatArrayOf(-1.75f, 7.5f), single.values)

            val batch = session.runSingle(
                FloatTensor(
                    floatArrayOf(
                        2f, 3f, 4f,
                        0f, 0f, 0f,
                        -1f, 1.5f, 2f,
                    ),
                    longArrayOf(3L, 3L),
                ),
            )
            assertEquals(listOf(3L, 2L), batch.shape.toList())
            assertFloatArrayClose(
                floatArrayOf(
                    -1.75f, 7.5f,
                    0.25f, -0.5f,
                    -2.75f, 3.5f,
                ),
                batch.values,
            )
        } finally {
            session.close()
        }
    }

    @Test
    fun supportsMultiOutputAndSubsetSelection() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest
        val session = OnnxRuntime.openSession(OnnxModelSource.Bytes(loadFixtureBytes("split_named.onnx")))
        try {
            assertEquals(listOf("output0", "output1"), session.outputs.map { it.name })
            val input = FloatTensor(floatArrayOf(1f, 2f, 3f, 4f), longArrayOf(1L, 4L))

            val allOutputs = session.run(mapOf("images" to input))
            assertEquals(setOf("output0", "output1"), allOutputs.keys)
            assertFloatArrayClose(floatArrayOf(2f, 4f, 6f, 8f), allOutputs.getValue("output0").values)
            assertFloatArrayClose(floatArrayOf(3f, 7f), allOutputs.getValue("output1").values)

            val subset = session.run(mapOf("images" to input), outputNames = listOf("output1"))
            assertEquals(setOf("output1"), subset.keys)
            val projected = subset.getValue("output1")
            assertFloatArrayClose(floatArrayOf(3f, 7f), projected.values)
            projected.values[0] = 0f
            assertFloatArrayClose(floatArrayOf(3f, 7f), allOutputs.getValue("output1").values)
        } finally {
            session.close()
        }
    }

    @Test
    fun supportsMultiInputInference() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest
        val session = OnnxRuntime.openSession(OnnxModelSource.Bytes(loadFixtureBytes("add_two.onnx")))
        try {
            val a = FloatTensor(floatArrayOf(1.5f, -2.0f, 3.25f), longArrayOf(1L, 3L))
            val b = FloatTensor(floatArrayOf(2.5f, 5.0f, -1.25f), longArrayOf(1L, 3L))
            val outputs = session.run(mapOf("a" to a, "b" to b))
            val sum = outputs.getValue("sum")
            assertEquals(listOf(1L, 3L), sum.shape.toList())
            assertFloatArrayClose(floatArrayOf(4.0f, 3.0f, 2.0f), sum.values)
        } finally {
            session.close()
        }
    }

    @Test
    fun validatesPlatformModelSources() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest

        val filePath = fixtureFilePathOrNull("linear_dynamic.onnx")
        if (filePath != null) {
            val session = OnnxRuntime.openSession(OnnxModelSource.FilePath(filePath))
            try {
                val out = session.runSingle(FloatTensor(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)))
                assertFloatArrayClose(floatArrayOf(-1.75f, 7.5f), out.values)
            } finally {
                session.close()
            }
        } else {
            assertFailsWith<OnnxUnavailableException> {
                OnnxRuntime.openSession(OnnxModelSource.FilePath("/nonexistent/linear_dynamic.onnx"))
            }
        }

        val webUrl = fixtureWebUrlOrNull("linear_dynamic.onnx")
        if (webUrl != null) {
            val session = OnnxRuntime.openSession(OnnxModelSource.WebUrl(webUrl))
            try {
                val out = session.runSingle(FloatTensor(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)))
                assertFloatArrayClose(floatArrayOf(-1.75f, 7.5f), out.values)
            } finally {
                session.close()
            }
        } else {
            assertFailsWith<OnnxUnavailableException> {
                OnnxRuntime.openSession(OnnxModelSource.WebUrl("https://example.com/linear_dynamic.onnx"))
            }
        }
    }

    @Test
    fun rejectsOversizedOutputsAndInvalidInputsAndInvalidModels() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest

        assertFailsWith<OnnxInferenceException> {
            OnnxRuntime.openSession(OnnxModelSource.Bytes(byteArrayOf(1, 2, 3, 4)))
        }

        val guarded = OnnxRuntime.openSession(
            OnnxModelSource.Bytes(loadFixtureBytes("linear_dynamic.onnx")),
            OnnxSessionOptions(maxOutputElements = 1),
        )
        try {
            assertFailsWith<OnnxInferenceException> {
                guarded.runSingle(FloatTensor(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)))
            }
        } finally {
            guarded.close()
        }

        val session = OnnxRuntime.openSession(OnnxModelSource.Bytes(loadFixtureBytes("linear_dynamic.onnx")))
        try {
            assertFailsWith<OnnxInferenceException> {
                session.run(
                    inputs = mapOf("wrong" to FloatTensor(floatArrayOf(1f, 2f, 3f), longArrayOf(1L, 3L))),
                )
            }
            assertFailsWith<OnnxInferenceException> {
                session.run(
                    inputs = mapOf("input" to FloatTensor(floatArrayOf(1f, 2f, 3f), longArrayOf(1L, 3L))),
                    outputNames = listOf("missing_output"),
                )
            }
            assertFailsWith<OnnxInferenceException> {
                session.run(
                    inputs = mapOf("input" to FloatTensor(floatArrayOf(1f, 2f, 3f), longArrayOf(1L, 3L))),
                    outputNames = emptyList(),
                )
            }
        } finally {
            session.close()
        }
    }

    @Test
    fun serializesConcurrentCallsAndRejectsPostCloseExecution() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest
        val session = OnnxRuntime.openSession(OnnxModelSource.Bytes(loadFixtureBytes("linear_dynamic.onnx")))
        try {
            val results = coroutineScope {
                (0 until 6).map { idx ->
                    async {
                        val v = idx.toFloat()
                        session.runSingle(FloatTensor(floatArrayOf(v, 1f, 0f), longArrayOf(1L, 3L)))
                    }
                }.awaitAll()
            }
            results.forEachIndexed { idx, tensor ->
                assertFloatArrayClose(floatArrayOf(idx + 0.25f, 1.5f), tensor.values)
            }
        } finally {
            session.close()
            session.close()
        }

        assertFailsWith<OnnxSessionClosedException> {
            session.runSingle(FloatTensor(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)))
        }
        assertFailsWith<OnnxSessionClosedException> {
            session.run(mapOf("input" to FloatTensor(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L))))
        }
    }

    private fun assertFloatArrayClose(expected: FloatArray, actual: FloatArray, tolerance: Float = 1e-4f) {
        assertEquals(expected.size, actual.size, "Output array length mismatch")
        for (i in expected.indices) {
            assertTrue(
                abs(expected[i] - actual[i]) <= tolerance,
                "Index $i: expected ${expected[i]}, got ${actual[i]}",
            )
        }
    }
}

package ie.redstar.onnx

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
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
        val options = OnnxSessionOptions(intraOpNumThreads = 1, interOpNumThreads = 1)
        OnnxSession.fromBytes(SyntheticOnnxModels.linearDynamic(), options).use { session ->
            assertEquals(1, session.inputs.size)
            assertEquals("input", session.inputs[0].name)
            assertEquals(OnnxElementType.FLOAT32, session.inputs[0].elementType)
            assertEquals(listOf(-1L, 3L), session.inputs[0].shape.toList())

            assertEquals(1, session.outputs.size)
            assertEquals("output", session.outputs[0].name)
            assertEquals(OnnxElementType.FLOAT32, session.outputs[0].elementType)
            assertEquals(listOf(-1L, 2L), session.outputs[0].shape.toList())

            val single = session.runSingle(
                OnnxTensor.Float32(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)),
            ) as OnnxTensor.Float32
            assertEquals(listOf(1L, 2L), single.shape.toList())
            assertFloatArrayClose(floatArrayOf(-1.75f, 7.5f), single.values)

            val batch = session.runSingle(
                OnnxTensor.Float32(
                    floatArrayOf(
                        2f, 3f, 4f,
                        0f, 0f, 0f,
                        -1f, 1.5f, 2f,
                    ),
                    longArrayOf(3L, 3L),
                ),
            ) as OnnxTensor.Float32
            assertEquals(listOf(3L, 2L), batch.shape.toList())
            assertFloatArrayClose(
                floatArrayOf(
                    -1.75f, 7.5f,
                    0.25f, -0.5f,
                    -2.75f, 3.5f,
                ),
                batch.values,
            )
        }
    }

    @Test
    fun runsMultiDtypeTensors() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest
        OnnxSession.fromBytes(SyntheticOnnxModels.multiDtype()).use { session ->
            assertEquals(
                listOf(
                    OnnxElementType.INT64,
                    OnnxElementType.INT32,
                    OnnxElementType.UINT8,
                    OnnxElementType.BOOL,
                ),
                session.inputs.map { it.elementType },
            )
            val inputs = mapOf(
                "i64" to OnnxTensor.Int64(longArrayOf(5_000_000_000L, -2L, 0L, 10L), longArrayOf(2L, 2L)),
                "i32" to OnnxTensor.Int32(intArrayOf(32, 10, -5, 7), longArrayOf(2L, 2L)),
                "u8" to OnnxTensor.UInt8(byteArrayOf(200.toByte(), 10, 0, 250.toByte()), longArrayOf(2L, 2L)),
                "flag" to OnnxTensor.Bool(booleanArrayOf(true, false, false, true), longArrayOf(2L, 2L)),
            )
            val outputs = session.run(inputs)
            val outI64 = outputs.getValue("out_i64") as OnnxTensor.Int64
            val outI32 = outputs.getValue("out_i32") as OnnxTensor.Int32
            val outU8 = outputs.getValue("out_u8") as OnnxTensor.UInt8
            val outBool = outputs.getValue("out_bool") as OnnxTensor.Bool

            assertContentEquals(longArrayOf(2L, 2L), outI64.shape)
            assertContentEquals(longArrayOf(1_005_000_000_000L, -7L, 1_000_000_000_000L, 5L), outI64.values)
            assertContentEquals(intArrayOf(42, 7, 5, 4), outI32.values)
            assertContentEquals(byteArrayOf(201.toByte(), 12, 1, 252.toByte()), outU8.values)
            assertContentEquals(booleanArrayOf(false, true, true, false), outBool.values)
        }
    }

    @Test
    fun preservesUnsignedInputAndOutputMetadata() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest
        val expected = listOf(OnnxElementType.UINT16, OnnxElementType.UINT32, OnnxElementType.UINT64)
        OnnxSession.fromBytes(SyntheticOnnxModels.unsignedIdentity()).use { session ->
            assertEquals(expected, session.inputs.map { it.elementType })
            assertEquals(expected, session.outputs.map { it.elementType })
        }
    }

    @Test
    fun rejectsUInt32OutputInsteadOfReturningANegativeInt32() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest
        OnnxSession.fromBytes(SyntheticOnnxModels.castToUInt32()).use { session ->
            val input = OnnxTensor.Float32(floatArrayOf(3_000_000_000f), longArrayOf(1))
            assertFailsWith<OnnxException> { session.runSingle(input) }
        }
    }

    @Test
    fun runsWithAutoExecutionProvider() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest
        val options = OnnxSessionOptions(executionProvider = OnnxExecutionProvider.AUTO)
        OnnxSession.fromBytes(SyntheticOnnxModels.linearDynamic(), options).use { session ->
            val out = session.runSingle(
                OnnxTensor.Float32(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)),
            ) as OnnxTensor.Float32
            assertFloatArrayClose(floatArrayOf(-1.75f, 7.5f), out.values)
        }
        OnnxSession.fromBytes(SyntheticOnnxModels.multiDtype(), options).use { session ->
            val outputs = session.run(
                mapOf(
                    "i64" to OnnxTensor.Int64(longArrayOf(1L, 2L), longArrayOf(1L, 2L)),
                    "i32" to OnnxTensor.Int32(intArrayOf(1, 2), longArrayOf(1L, 2L)),
                    "u8" to OnnxTensor.UInt8(byteArrayOf(10, 20), longArrayOf(1L, 2L)),
                    "flag" to OnnxTensor.Bool(booleanArrayOf(true, false), longArrayOf(1L, 2L)),
                ),
            )
            val outBool = outputs.getValue("out_bool") as OnnxTensor.Bool
            assertContentEquals(booleanArrayOf(false, true), outBool.values)
        }
    }

    @Test
    fun supportsMultiOutputAndSubsetSelection() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest
        OnnxSession.fromBytes(SyntheticOnnxModels.splitNamed()).use { session ->
            assertEquals(listOf("output0", "output1"), session.outputs.map { it.name })
            val input = OnnxTensor.Float32(floatArrayOf(1f, 2f, 3f, 4f), longArrayOf(1L, 4L))

            val allOutputs = session.run(mapOf("images" to input))
            assertEquals(setOf("output0", "output1"), allOutputs.keys)
            assertFloatArrayClose(
                floatArrayOf(2f, 4f, 6f, 8f),
                (allOutputs.getValue("output0") as OnnxTensor.Float32).values,
            )
            assertFloatArrayClose(
                floatArrayOf(3f, 7f),
                (allOutputs.getValue("output1") as OnnxTensor.Float32).values,
            )

            val subset = session.run(mapOf("images" to input), outputNames = listOf("output1"))
            assertEquals(setOf("output1"), subset.keys)
            val projected = subset.getValue("output1") as OnnxTensor.Float32
            assertFloatArrayClose(floatArrayOf(3f, 7f), projected.values)
            projected.values[0] = 0f
            assertFloatArrayClose(
                floatArrayOf(3f, 7f),
                (allOutputs.getValue("output1") as OnnxTensor.Float32).values,
            )
        }
    }

    @Test
    fun supportsMultiInputInference() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest
        OnnxSession.fromBytes(SyntheticOnnxModels.addTwo()).use { session ->
            val a = OnnxTensor.Float32(floatArrayOf(1.5f, -2.0f, 3.25f), longArrayOf(1L, 3L))
            val b = OnnxTensor.Float32(floatArrayOf(2.5f, 5.0f, -1.25f), longArrayOf(1L, 3L))
            val outputs = session.run(mapOf("a" to a, "b" to b))
            val sum = outputs.getValue("sum") as OnnxTensor.Float32
            assertEquals(listOf(1L, 3L), sum.shape.toList())
            assertFloatArrayClose(floatArrayOf(4.0f, 3.0f, 2.0f), sum.values)
        }
    }

    @Test
    fun rejectsInvalidModelsInputsAndOutputs() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest

        assertFailsWith<IllegalArgumentException> {
            OnnxSession.fromBytes(byteArrayOf())
        }
        assertFailsWith<OnnxException> {
            OnnxSession.fromBytes(byteArrayOf(1, 2, 3, 4))
        }

        OnnxSession.fromBytes(SyntheticOnnxModels.linearDynamic()).use { session ->
            assertFailsWith<OnnxException> {
                session.run(
                    inputs = mapOf("wrong" to OnnxTensor.Float32(floatArrayOf(1f, 2f, 3f), longArrayOf(1L, 3L))),
                )
            }
            assertFailsWith<OnnxException> {
                session.run(
                    inputs = mapOf("input" to OnnxTensor.Float32(floatArrayOf(1f, 2f, 3f), longArrayOf(1L, 3L))),
                    outputNames = listOf("missing_output"),
                )
            }
            assertFailsWith<OnnxException> {
                session.run(
                    inputs = mapOf("input" to OnnxTensor.Float32(floatArrayOf(1f, 2f, 3f), longArrayOf(1L, 3L))),
                    outputNames = emptyList(),
                )
            }
        }
    }

    @Test
    fun serializesConcurrentCallsAndRejectsPostCloseExecution() = runTest {
        if (!OnnxRuntime.isAvailable) return@runTest
        val session = OnnxSession.fromBytes(SyntheticOnnxModels.linearDynamic())
        try {
            val results = coroutineScope {
                (0 until 6).map { idx ->
                    async {
                        val v = idx.toFloat()
                        session.runSingle(
                            OnnxTensor.Float32(floatArrayOf(v, 1f, 0f), longArrayOf(1L, 3L)),
                        ) as OnnxTensor.Float32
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

        assertFailsWith<OnnxException> {
            session.runSingle(OnnxTensor.Float32(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L)))
        }
        assertFailsWith<OnnxException> {
            session.run(mapOf("input" to OnnxTensor.Float32(floatArrayOf(2f, 3f, 4f), longArrayOf(1L, 3L))))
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

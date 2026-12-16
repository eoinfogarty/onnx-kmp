package ie.redstar.onnx

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.test.fail
import kotlinx.coroutines.job
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest

class SessionOwnershipTest {
    @Test
    fun closesUndeliveredResourceExactlyOnce() = runTest {
        var closes = 0
        val opening = launch {
            val caller = coroutineContext.job
            openOnIo {
                val resource = AutoCloseable { closes++ }
                // Cancel after allocation, before withContext can deliver the result.
                caller.cancel()
                resource
            }
            fail("Cancelled caller received the resource")
        }
        opening.join()
        assertTrue(opening.isCancelled)
        assertEquals(1, closes)
    }

    @Test
    fun callerOwnsDeliveredResource() = runTest {
        var closes = 0
        openOnIo { AutoCloseable { closes++ } }.use {
            assertEquals(0, closes)
        }
        assertEquals(1, closes)
    }
}

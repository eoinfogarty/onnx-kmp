package ie.redstar.onnx.playground

import androidx.compose.ui.geometry.Offset
import ie.redstar.onnx.OnnxSession
import ie.redstar.onnx.OnnxTensor
import kotlin.math.exp
import kotlin.math.roundToInt
import kotlin.time.TimeSource

private const val MNIST_SIDE = 28
private const val MNIST_CENTER = 13.5f
private val MNIST_INPUT_SHAPE = longArrayOf(1L, 1L, 28L, 28L)

internal typealias Stroke = List<Offset>

internal data class Prediction(val percentages: List<Float>, val milliseconds: Double) {
    val digit: Int = percentages.indices.maxBy { percentages[it] }
}

internal fun OnnxSession.describeInput(): String {
    val input = inputs.firstOrNull() ?: return "28 × 28  ·  float32"
    val dims = input.shape.joinToString(" × ") { dim -> if (dim < 0L) "?" else dim.toString() }
    return "$dims  ·  ${input.elementType.name.lowercase()}"
}

internal suspend fun OnnxSession.predict(pixels: FloatArray): Prediction {
    val input = OnnxTensor.Float32(pixels, MNIST_INPUT_SHAPE)
    val start = TimeSource.Monotonic.markNow()
    val logits = (runSingle(input) as OnnxTensor.Float32).values
    val elapsed = start.elapsedNow().inWholeNanoseconds / 1e6
    return Prediction(softmaxPercentages(logits), elapsed)
}

private fun softmaxPercentages(logits: FloatArray): List<Float> {
    val max = logits.max()
    val weights = logits.map { exp(it - max) }
    val total = weights.sum()
    return weights.map { it * 100f / total }
}

// Fit strokes into a 20-pixel box, then centre the ink by mass as in MNIST.
// Rasterising the same points everywhere keeps screen density out of the model.
internal fun rasterize(strokes: List<Stroke>): FloatArray {
    val pixels = FloatArray(MNIST_SIDE * MNIST_SIDE)
    val points = strokes.flatten()
    if (points.isEmpty()) return pixels

    val origin = Offset(points.minOf { it.x }, points.minOf { it.y })
    val size = Offset(points.maxOf { it.x }, points.maxOf { it.y }) - origin
    val scale = 17.5f / maxOf(size.x, size.y, 0.1f)
    val center = origin + size / 2f
    fun project(point: Offset): Offset = (point - center) * scale + Offset(MNIST_CENTER, MNIST_CENTER)

    for (stroke in strokes) {
        var from = project(stroke.first())
        for (point in stroke) {
            val to = project(point)
            drawSegment(pixels, from, to)
            from = to
        }
    }
    return centerByMass(pixels)
}

private fun drawSegment(pixels: FloatArray, from: Offset, to: Offset) {
    val delta = to - from
    val lengthSquared = delta.getDistanceSquared().coerceAtLeast(0.00001f)
    val yRange = (minOf(from.y, to.y).toInt() - 2)..(maxOf(from.y, to.y).toInt() + 2)
    val xRange = (minOf(from.x, to.x).toInt() - 2)..(maxOf(from.x, to.x).toInt() + 2)

    for (y in yRange) {
        if (y !in 0 until MNIST_SIDE) continue
        for (x in xRange) {
            if (x !in 0 until MNIST_SIDE) continue
            val relative = Offset(x.toFloat(), y.toFloat()) - from
            val t = ((relative.x * delta.x + relative.y * delta.y) / lengthSquared).coerceIn(0f, 1f)
            val distance = (relative - delta * t).getDistance()
            val index = y * MNIST_SIDE + x
            pixels[index] = maxOf(pixels[index], (1.8f - distance).coerceIn(0f, 1f))
        }
    }
}

private fun centerByMass(pixels: FloatArray): FloatArray {
    val mass = pixels.sum()
    if (mass <= 0f) return pixels
    val dx = (MNIST_CENTER - pixels.indices.sumOf { (it % MNIST_SIDE * pixels[it]).toDouble() } / mass).roundToInt()
    val dy = (MNIST_CENTER - pixels.indices.sumOf { (it / MNIST_SIDE * pixels[it]).toDouble() } / mass).roundToInt()
    return FloatArray(MNIST_SIDE * MNIST_SIDE) { index ->
        val x = index % MNIST_SIDE - dx
        val y = index / MNIST_SIDE - dy
        if (x in 0 until MNIST_SIDE && y in 0 until MNIST_SIDE) pixels[y * MNIST_SIDE + x] else 0f
    }
}

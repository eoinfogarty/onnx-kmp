package ie.redstar.onnx.playground

import androidx.compose.ui.geometry.Offset
import ie.redstar.onnx.FloatTensor
import ie.redstar.onnx.OnnxSession
import kotlin.math.exp
import kotlin.math.roundToInt
import kotlin.time.TimeSource

internal typealias Stroke = List<Offset>

internal data class Prediction(val percentages: List<Float>, val milliseconds: Double) {
    val digit = percentages.indices.maxBy { percentages[it] }
}

internal suspend fun OnnxSession.predict(pixels: FloatArray): Prediction {
    val input = FloatTensor(pixels, longArrayOf(1, 1, 28, 28))
    val start = TimeSource.Monotonic.markNow()
    val logits = runSingle(input).values
    val elapsed = start.elapsedNow().inWholeNanoseconds / 1e6
    val max = logits.max()
    val weights = logits.map { exp(it - max) }
    val total = weights.sum()
    return Prediction(weights.map { it * 100f / total }, elapsed)
}

// Fit strokes into a 20-pixel box, then centre the ink by mass as in MNIST.
// Rasterising the same points everywhere keeps screen density out of the model.
internal fun rasterize(strokes: List<Stroke>): FloatArray {
    val pixels = FloatArray(28 * 28)
    val points = strokes.flatten()
    if (points.isEmpty()) return pixels
    val origin = Offset(points.minOf { it.x }, points.minOf { it.y })
    val size = Offset(points.maxOf { it.x }, points.maxOf { it.y }) - origin
    val scale = 17.5f / maxOf(size.x, size.y, 0.1f)
    val center = origin + size / 2f
    fun project(point: Offset) = (point - center) * scale + Offset(13.5f, 13.5f)
    for (stroke in strokes) {
        var from = project(stroke.first())
        for (point in stroke) {
            val to = project(point)
            val delta = to - from
            val lengthSquared = delta.getDistanceSquared().coerceAtLeast(0.00001f)
            for (y in (minOf(from.y, to.y).toInt() - 2)..(maxOf(from.y, to.y).toInt() + 2)) {
                for (x in (minOf(from.x, to.x).toInt() - 2)..(maxOf(from.x, to.x).toInt() + 2)) {
                    val relative = Offset(x.toFloat(), y.toFloat()) - from
                    val t = ((relative.x * delta.x + relative.y * delta.y) / lengthSquared).coerceIn(0f, 1f)
                    val distance = (relative - delta * t).getDistance()
                    val i = y * 28 + x
                    pixels[i] = maxOf(pixels[i], (1.8f - distance).coerceIn(0f, 1f))
                }
            }
            from = to
        }
    }
    val mass = pixels.sum()
    val dx = (13.5 - pixels.indices.sumOf { (it % 28 * pixels[it]).toDouble() } / mass).roundToInt()
    val dy = (13.5 - pixels.indices.sumOf { (it / 28 * pixels[it]).toDouble() } / mass).roundToInt()
    return FloatArray(784) { i ->
        val x = i % 28 - dx
        val y = i / 28 - dy
        if (x in 0..27 && y in 0..27) pixels[y * 28 + x] else 0f
    }
}

// Hand-drawn examples in a 100 × 100 coordinate space.
private fun stroke(vararg xy: Int): Stroke {
    val points = xy.toList().chunked(2).map { (x, y) -> Offset(x / 100f, y / 100f) }
    return buildList {
        add(points.first())
        // Round the sample's corners with short quadratic curves.
        for (i in 1 until points.lastIndex) {
            val control = points[i]
            val start = (points[i - 1] + control) / 2f
            val end = (control + points[i + 1]) / 2f
            for (step in 0..4) {
                val t = step / 4f
                add(start * ((1 - t) * (1 - t)) + control * (2 * t * (1 - t)) + end * (t * t))
            }
        }
        add(points.last())
    }
}

internal val examples = listOf(
    stroke(31, 26, 38, 21, 47, 17, 56, 16, 62, 17, 66, 20, 67, 25, 65, 31, 59, 38,
        51, 44, 44, 48, 52, 46, 60, 46, 66, 48, 70, 52, 71, 58, 69, 65, 64, 72,
        57, 78, 48, 82, 40, 83, 33, 82, 28, 79, 26, 75),
    stroke(25, 23, 39, 20, 56, 19, 74, 20, 66, 31, 56, 46, 48, 60, 41, 74, 38, 84),
    stroke(27, 35, 29, 29, 35, 22, 43, 18, 53, 17, 61, 20, 65, 26, 65, 33, 60, 43,
        52, 52, 39, 65, 27, 76, 24, 80, 39, 78, 56, 76, 74, 77),
    stroke(54, 18, 45, 20, 37, 27, 31, 37, 28, 49, 28, 63, 31, 72, 36, 79, 44, 82,
        52, 81, 60, 76, 66, 66, 70, 54, 71, 42, 69, 30, 65, 22, 60, 18, 54, 17, 48, 20),
)

package ie.redstar.onnx.playground

import androidx.compose.ui.geometry.Offset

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

internal val sampleDigits: List<Stroke> = listOf(
    stroke(
        31, 26, 38, 21, 47, 17, 56, 16, 62, 17, 66, 20, 67, 25, 65, 31, 59, 38,
        51, 44, 44, 48, 52, 46, 60, 46, 66, 48, 70, 52, 71, 58, 69, 65, 64, 72,
        57, 78, 48, 82, 40, 83, 33, 82, 28, 79, 26, 75,
    ),
    stroke(25, 23, 39, 20, 56, 19, 74, 20, 66, 31, 56, 46, 48, 60, 41, 74, 38, 84),
    stroke(
        27, 35, 29, 29, 35, 22, 43, 18, 53, 17, 61, 20, 65, 26, 65, 33, 60, 43,
        52, 52, 39, 65, 27, 76, 24, 80, 39, 78, 56, 76, 74, 77,
    ),
    stroke(
        54, 18, 45, 20, 37, 27, 31, 37, 28, 49, 28, 63, 31, 72, 36, 79, 44, 82,
        52, 81, 60, 76, 66, 66, 70, 54, 71, 42, 69, 30, 65, 22, 60, 18, 54, 17, 48, 20,
    ),
)

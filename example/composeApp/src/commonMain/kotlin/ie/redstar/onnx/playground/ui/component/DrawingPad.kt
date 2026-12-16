package ie.redstar.onnx.playground.ui.component

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import ie.redstar.onnx.playground.Stroke
import ie.redstar.onnx.playground.theme.accent
import ie.redstar.onnx.playground.theme.card
import ie.redstar.onnx.playground.theme.ink
import ie.redstar.onnx.playground.theme.rule

@Composable
internal fun DrawingPad(
    strokes: List<Stroke>,
    showingSample: Boolean,
    onStroke: (Stroke) -> Unit,
    onUndo: () -> Unit,
    onClear: () -> Unit,
    onExample: () -> Unit,
) {
    var active by remember { mutableStateOf<Stroke>(emptyList()) }
    val commit by rememberUpdatedState(onStroke)
    Column {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .aspectRatio(1f)
                .clip(card)
                .background(Color.White)
                .border(1.dp, rule, card),
        ) {
            Canvas(
                modifier = Modifier
                    .fillMaxSize()
                    .semantics { contentDescription = "Drawing area for one digit" }
                    .pointerInput(Unit) {
                        awaitEachGesture {
                            val down = awaitFirstDown()
                            down.consume()
                            active = listOf(down.position / size.width.toFloat())
                            try {
                                while (true) {
                                    val change = awaitPointerEvent().changes.firstOrNull { it.id == down.id }
                                        ?: return@awaitEachGesture
                                    change.consume()
                                    if (!change.pressed) {
                                        commit(active)
                                        break
                                    }
                                    active += change.position / size.width.toFloat()
                                }
                            } finally {
                                active = emptyList()
                            }
                        }
                    },
            ) {
                val side = size.width
                for (x in 1..19) {
                    for (y in 1..19) {
                        drawCircle(
                            color = Color(0xFFDCDEEB),
                            radius = 1.15.dp.toPx(),
                            center = Offset(side * x / 20, side * y / 20),
                        )
                    }
                }
                if (!showingSample || active.isEmpty()) {
                    strokes.forEach { paint(it) }
                }
                paint(active)
            }
            if (showingSample && active.isEmpty()) {
                Text(
                    text = "Example",
                    color = accent,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                    modifier = Modifier
                        .padding(14.dp)
                        .background(Color(0xFFF0EDFF), CircleShape)
                        .padding(horizontal = 12.dp, vertical = 5.dp),
                )
            }
        }
        Spacer(Modifier.height(10.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            TextButton(onClick = onUndo, enabled = strokes.isNotEmpty()) { Text("Undo") }
            TextButton(onClick = onClear, enabled = strokes.isNotEmpty()) { Text("Clear") }
            Spacer(Modifier.weight(1f))
            Button(
                onClick = onExample,
                shape = RoundedCornerShape(12.dp),
            ) {
                Text("Try example")
            }
        }
    }
}

private fun DrawScope.paint(stroke: Stroke) {
    if (stroke.isEmpty()) return
    val side = size.width
    val width = side * 0.064f
    drawCircle(ink, width / 2, stroke.first() * side)
    for (i in 1 until stroke.size) {
        drawLine(ink, stroke[i - 1] * side, stroke[i] * side, width, StrokeCap.Round)
    }
}

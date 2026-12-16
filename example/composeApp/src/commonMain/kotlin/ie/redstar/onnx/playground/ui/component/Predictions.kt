package ie.redstar.onnx.playground.ui.component

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import ie.redstar.onnx.playground.Prediction
import ie.redstar.onnx.playground.theme.accent
import ie.redstar.onnx.playground.theme.card
import ie.redstar.onnx.playground.theme.ink
import ie.redstar.onnx.playground.theme.muted
import ie.redstar.onnx.playground.theme.page
import ie.redstar.onnx.playground.theme.rule
import kotlin.math.roundToInt

@Composable
internal fun Predictions(
    result: Prediction?,
    pixels: FloatArray,
    inputSummary: String,
    status: String,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(Color.White, card)
            .border(1.dp, rule, card)
            .padding(24.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                text = "Prediction",
                fontWeight = FontWeight.SemiBold,
                fontSize = 21.sp,
                color = ink,
            )
            if (result != null) {
                Spacer(Modifier.width(10.dp))
                Box(
                    modifier = Modifier
                        .size(36.dp)
                        .background(accent, RoundedCornerShape(10.dp))
                        .semantics { liveRegion = LiveRegionMode.Polite },
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = result.digit.toString(),
                        fontWeight = FontWeight.Bold,
                        fontSize = 23.sp,
                        color = Color.White,
                    )
                }
            }
            Spacer(Modifier.weight(1f))
            if (result != null) {
                val tenths = (result.milliseconds * 10).roundToInt()
                Text(
                    text = if (tenths < 1) "<0.1 ms" else "${tenths / 10.0} ms",
                    color = muted,
                    fontSize = 13.sp,
                )
            }
        }
        Spacer(Modifier.height(10.dp))
        if (result == null) {
            Text(
                text = status,
                color = muted,
                modifier = Modifier.padding(vertical = 12.dp),
            )
        }
        for (digit in 0..9) {
            val score = result?.percentages?.get(digit) ?: 0f
            val best = result?.digit == digit
            val label = if (result == null) "—" else formatScore(score)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = 30.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = digit.toString(),
                    modifier = Modifier.width(28.dp),
                    fontSize = 16.sp,
                    color = if (best) accent else ink,
                    fontWeight = if (best) FontWeight.Bold else FontWeight.Medium,
                )
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(9.dp)
                        .background(page, CircleShape),
                ) {
                    Box(
                        modifier = Modifier
                            .fillMaxHeight()
                            .fillMaxWidth(score / 100f)
                            .background(if (best) accent else Color(0xFFB5ACEF), CircleShape),
                    )
                }
                Box(
                    modifier = Modifier.width(68.dp),
                    contentAlignment = Alignment.CenterEnd,
                ) {
                    Text(
                        text = label,
                        color = if (best) accent else muted,
                        fontSize = 14.sp,
                        fontWeight = if (best) FontWeight.Bold else FontWeight.Normal,
                    )
                }
            }
        }
        Spacer(Modifier.height(14.dp))
        HorizontalDivider(color = rule)
        Spacer(Modifier.height(16.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            Canvas(
                modifier = Modifier
                    .size(52.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(ink),
            ) {
                val step = size.width / 28
                pixels.forEachIndexed { index, value ->
                    if (value > 0) {
                        drawRect(
                            color = Color.White.copy(alpha = value),
                            topLeft = Offset(index % 28 * step, index / 28 * step),
                            size = Size(step, step),
                        )
                    }
                }
            }
            Spacer(Modifier.width(14.dp))
            Column {
                Text(
                    text = "Model input",
                    fontSize = 14.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = ink,
                )
                Text(
                    text = inputSummary,
                    fontSize = 13.sp,
                    color = muted,
                )
            }
        }
    }
}

private fun formatScore(score: Float): String = when (val tenths = (score * 10).roundToInt()) {
    0 -> "0%"
    1000 -> "100%"
    else -> "${tenths / 10}.${tenths % 10}%"
}

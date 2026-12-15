package ie.redstar.onnx.playground.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import ie.redstar.onnx.OnnxModelSource
import ie.redstar.onnx.OnnxRuntime
import ie.redstar.onnx.playground.Prediction
import ie.redstar.onnx.playground.examples
import ie.redstar.onnx.playground.predict
import ie.redstar.onnx.playground.rasterize
import ie.redstar.onnx.playground.resources.Res
import ie.redstar.onnx.playground.theme.accent
import ie.redstar.onnx.playground.theme.ink
import ie.redstar.onnx.playground.theme.muted
import ie.redstar.onnx.playground.theme.page
import ie.redstar.onnx.playground.ui.component.DrawingPad
import ie.redstar.onnx.playground.ui.component.Predictions
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.conflate

// Both resource loading and native inference can fail. Keep the retry action available for either.
@Suppress("TooGenericExceptionCaught")
@Composable
internal fun DigitScreen() {
    var sample by remember { mutableIntStateOf(0) }
    var showingSample by remember { mutableStateOf(true) }
    var strokes by remember { mutableStateOf(listOf(examples.first())) }
    val pixels = remember(strokes) { rasterize(strokes) }
    var result by remember { mutableStateOf<Prediction?>(null) }
    var status by remember { mutableStateOf("Loading model…") }
    var failed by remember { mutableStateOf(false) }
    var attempt by remember { mutableIntStateOf(0) }
    val currentPixels by rememberUpdatedState(pixels)

    LaunchedEffect(attempt) {
        failed = false
        status = "Loading model…"
        try {
            val model = Res.readBytes("files/mnist-12.onnx")
            val session = OnnxRuntime.openSession(OnnxModelSource.Bytes(model))
            try {
                status = "Running locally"
                snapshotFlow { currentPixels }.conflate().collect { input ->
                    val prediction = if (input.any { it > 0 }) session.predict(input) else null
                    if (input === currentPixels) result = prediction
                }
            } finally {
                session.close()
            }
        } catch (error: CancellationException) {
            throw error
        } catch (error: Exception) {
            result = null
            failed = true
            status = "Model unavailable"
            println("MNIST inference failed: $error")
        }
    }

    BoxWithConstraints(Modifier.fillMaxSize().background(page).safeDrawingPadding()) {
        val wide = maxWidth >= 740.dp
        val pad = if (wide) 32.dp else 16.dp
        Column(
            Modifier.align(Alignment.TopCenter).widthIn(max = 920.dp).fillMaxWidth()
                .verticalScroll(rememberScrollState()).padding(horizontal = pad, vertical = 18.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Logo()
                Spacer(Modifier.width(10.dp))
                Text("onnx-kmp", fontSize = 19.sp, fontWeight = FontWeight.Bold, color = ink)
                Spacer(Modifier.weight(1f))
                if (failed) {
                    TextButton(onClick = { attempt++ }) { Text("Retry loading") }
                } else {
                    val dot = if (status.startsWith("Loading")) muted else Color(0xFF168663)
                    Box(Modifier.size(8.dp).background(dot, CircleShape))
                    Spacer(Modifier.width(8.dp))
                    Text(status, fontSize = 13.sp, color = muted)
                }
            }
            Spacer(Modifier.height(if (wide) 32.dp else 12.dp))
            Text("Draw a digit", fontSize = if (wide) 38.sp else 30.sp, fontWeight = FontWeight.Bold,
                letterSpacing = (-1).sp, color = ink)
            Spacer(Modifier.height(6.dp))
            Text("Write 0–9 in the box. Lift to predict.", color = muted, fontSize = 16.sp)
            Spacer(Modifier.height(22.dp))
            val drawing: @Composable () -> Unit = {
                DrawingPad(
                    strokes, showingSample,
                    onStroke = {
                        strokes = if (showingSample) listOf(it) else strokes + listOf(it)
                        showingSample = false
                    },
                    onUndo = { strokes = strokes.dropLast(1); showingSample = false },
                    onClear = { strokes = emptyList(); showingSample = false; result = null },
                    onExample = {
                        sample = (sample + 1) % examples.size
                        strokes = listOf(examples[sample])
                        showingSample = true
                    },
                )
            }
            val predictions: @Composable () -> Unit = {
                Predictions(result, pixels, if (strokes.isEmpty()) "Waiting for a digit" else status)
            }
            if (wide) {
                Row(horizontalArrangement = Arrangement.spacedBy(24.dp)) {
                    Box(Modifier.weight(1f)) { drawing() }
                    Box(Modifier.weight(1f)) { predictions() }
                }
            } else {
                Box(Modifier.widthIn(max = 408.dp).fillMaxWidth().align(Alignment.CenterHorizontally)) { drawing() }
                Spacer(Modifier.height(16.dp))
                predictions()
            }
            Spacer(Modifier.height(20.dp))
            Text("MNIST  ·  ONNX Runtime ${OnnxRuntime.runtimeVersion}  ·  Compose Multiplatform",
                color = muted, fontSize = 12.sp)
        }
    }
}

@Composable
private fun Logo() {
    Canvas(Modifier.size(34.dp).background(accent, RoundedCornerShape(10.dp))) {
        for (x in 1..3) for (y in 1..3) {
            drawCircle(Color.White.copy(alpha = if (x + y == 4 || x == 2) 1f else 0.45f),
                size.width * 0.064f, Offset(size.width * x / 4, size.height * y / 4))
        }
    }
}

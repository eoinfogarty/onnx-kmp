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
import ie.redstar.onnx.OnnxException
import ie.redstar.onnx.OnnxExecutionProvider
import ie.redstar.onnx.OnnxRuntime
import ie.redstar.onnx.OnnxSession
import ie.redstar.onnx.OnnxSessionOptions
import ie.redstar.onnx.playground.Prediction
import ie.redstar.onnx.playground.describeInput
import ie.redstar.onnx.playground.predict
import ie.redstar.onnx.playground.rasterize
import ie.redstar.onnx.playground.resources.Res
import ie.redstar.onnx.playground.sampleDigits
import ie.redstar.onnx.playground.theme.accent
import ie.redstar.onnx.playground.theme.ink
import ie.redstar.onnx.playground.theme.muted
import ie.redstar.onnx.playground.theme.page
import ie.redstar.onnx.playground.ui.component.DrawingPad
import ie.redstar.onnx.playground.ui.component.Predictions
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.conflate

// Both Compose resource loading and ONNX session execution can fail; keep Retry available for either.
@Suppress("TooGenericExceptionCaught")
@Composable
internal fun DigitScreen() {
    var sampleIndex by remember { mutableIntStateOf(0) }
    var showingSample by remember { mutableStateOf(true) }
    var strokes by remember { mutableStateOf(listOf(sampleDigits.first())) }
    val pixels = remember(strokes) { rasterize(strokes) }
    var result by remember { mutableStateOf<Prediction?>(null) }
    var inputSummary by remember { mutableStateOf("28 × 28  ·  float32") }
    var status by remember { mutableStateOf("Loading model…") }
    var failed by remember { mutableStateOf(false) }
    var attempt by remember { mutableIntStateOf(0) }
    val currentPixels by rememberUpdatedState(pixels)

    LaunchedEffect(attempt) {
        failed = false
        status = "Loading model…"
        try {
            val model = Res.readBytes("files/mnist-12.onnx")
            val options = OnnxSessionOptions(executionProvider = OnnxExecutionProvider.AUTO)
            OnnxSession.fromBytes(model, options).use { session ->
                inputSummary = session.describeInput()
                status = "Running locally"
                snapshotFlow { currentPixels }.conflate().collect { input ->
                    val prediction = if (input.any { it > 0 }) session.predict(input) else null
                    if (input === currentPixels) result = prediction
                }
            }
        } catch (error: CancellationException) {
            throw error
        } catch (error: OnnxException) {
            result = null
            failed = true
            status = "Model unavailable"
            println("ONNX inference failed: $error")
        } catch (error: Exception) {
            result = null
            failed = true
            status = "Model unavailable"
            println("Failed to load model asset: $error")
        }
    }

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .background(page)
            .safeDrawingPadding(),
    ) {
        val wide = maxWidth >= 740.dp
        val horizontalPadding = if (wide) 32.dp else 16.dp
        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .widthIn(max = 920.dp)
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = horizontalPadding, vertical = 18.dp),
        ) {
            PlaygroundHeader(
                status = status,
                failed = failed,
                onRetry = { attempt++ },
            )
            Spacer(Modifier.height(if (wide) 32.dp else 12.dp))
            Text(
                text = "Draw a digit",
                fontSize = if (wide) 38.sp else 30.sp,
                fontWeight = FontWeight.Bold,
                letterSpacing = (-1).sp,
                color = ink,
            )
            Spacer(Modifier.height(6.dp))
            Text(
                text = "Write 0–9 in the box. Lift to predict.",
                color = muted,
                fontSize = 16.sp,
            )
            Spacer(Modifier.height(22.dp))

            val drawing: @Composable () -> Unit = {
                DrawingPad(
                    strokes = strokes,
                    showingSample = showingSample,
                    onStroke = { stroke ->
                        strokes = if (showingSample) listOf(stroke) else strokes + listOf(stroke)
                        showingSample = false
                    },
                    onUndo = {
                        strokes = strokes.dropLast(1)
                        showingSample = false
                    },
                    onClear = {
                        strokes = emptyList()
                        showingSample = false
                        result = null
                    },
                    onExample = {
                        sampleIndex = (sampleIndex + 1) % sampleDigits.size
                        strokes = listOf(sampleDigits[sampleIndex])
                        showingSample = true
                    },
                )
            }
            val predictions: @Composable () -> Unit = {
                Predictions(
                    result = result,
                    pixels = pixels,
                    inputSummary = inputSummary,
                    status = if (strokes.isEmpty()) "Waiting for a digit" else status,
                )
            }

            if (wide) {
                Row(horizontalArrangement = Arrangement.spacedBy(24.dp)) {
                    Box(Modifier.weight(1f)) { drawing() }
                    Box(Modifier.weight(1f)) { predictions() }
                }
            } else {
                Box(
                    modifier = Modifier
                        .widthIn(max = 408.dp)
                        .fillMaxWidth()
                        .align(Alignment.CenterHorizontally),
                ) {
                    drawing()
                }
                Spacer(Modifier.height(16.dp))
                predictions()
            }

            Spacer(Modifier.height(20.dp))
            Text(
                text = "MNIST  ·  ONNX Runtime ${OnnxRuntime.runtimeVersion}  ·  Compose Multiplatform",
                color = muted,
                fontSize = 12.sp,
            )
        }
    }
}

@Composable
private fun PlaygroundHeader(
    status: String,
    failed: Boolean,
    onRetry: () -> Unit,
) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Logo()
        Spacer(Modifier.width(10.dp))
        Text(
            text = "onnx-kmp",
            fontSize = 19.sp,
            fontWeight = FontWeight.Bold,
            color = ink,
        )
        Spacer(Modifier.weight(1f))
        if (failed) {
            TextButton(onClick = onRetry) { Text("Retry loading") }
        } else {
            val dotColor = if (status.startsWith("Loading")) muted else Color(0xFF168663)
            Box(Modifier.size(8.dp).background(dotColor, CircleShape))
            Spacer(Modifier.width(8.dp))
            Text(status, fontSize = 13.sp, color = muted)
        }
    }
}

@Composable
private fun Logo() {
    Canvas(
        modifier = Modifier
            .size(34.dp)
            .background(accent, RoundedCornerShape(10.dp)),
    ) {
        for (x in 1..3) {
            for (y in 1..3) {
                drawCircle(
                    color = Color.White.copy(alpha = if (x + y == 4 || x == 2) 1f else 0.45f),
                    radius = size.width * 0.064f,
                    center = Offset(size.width * x / 4, size.height * y / 4),
                )
            }
        }
    }
}

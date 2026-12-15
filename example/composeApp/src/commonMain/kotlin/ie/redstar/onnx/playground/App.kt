package ie.redstar.onnx.playground

import androidx.compose.runtime.Composable
import ie.redstar.onnx.playground.theme.PlaygroundTheme
import ie.redstar.onnx.playground.ui.DigitScreen

@Composable
fun PlaygroundApp() {
    PlaygroundTheme {
        DigitScreen()
    }
}

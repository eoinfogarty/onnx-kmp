package ie.redstar.onnx.playground.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

internal val ink = Color(0xFF1E233D)
internal val muted = Color(0xFF616880)
internal val accent = Color(0xFF5845CE)
internal val rule = Color(0xFFDEE1ED)
internal val page = Color(0xFFF6F7FB)
internal val card = RoundedCornerShape(22.dp)

@Composable
internal fun PlaygroundTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = lightColorScheme(primary = accent, onSurface = ink, surface = Color.White),
        content = content,
    )
}

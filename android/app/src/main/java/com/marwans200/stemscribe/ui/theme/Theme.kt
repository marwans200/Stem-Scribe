package com.marwans200.stemscribe.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

val ObsidianBlack = Color(0xFF000000)
val CarbonPanel = Color(0xFF000000)
val CarbonInput = Color(0xFF000000)
val GoldYellow = Color(0xFFFFFF5E)
val AmberGold = Color(0xFFFFFF5E)
val WarmBorder = Color(0xFFFFFF5E)
val TextLight = Color(0xFFFFFFFF)
val TextMuted = Color(0xFFFFFF5E)

private val YellowBlackColorScheme = darkColorScheme(
    primary = GoldYellow,
    onPrimary = ObsidianBlack,
    primaryContainer = GoldYellow,
    onPrimaryContainer = ObsidianBlack,
    secondary = GoldYellow,
    onSecondary = ObsidianBlack,
    background = ObsidianBlack,
    onBackground = GoldYellow,
    surface = CarbonPanel,
    onSurface = TextLight,
    surfaceVariant = CarbonInput,
    onSurfaceVariant = GoldYellow,
    outline = WarmBorder,
)

@Composable
fun StemScribeTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = YellowBlackColorScheme,
        content = content,
    )
}

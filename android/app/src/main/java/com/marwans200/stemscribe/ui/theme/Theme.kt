package com.marwans200.stemscribe.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

val ObsidianBlack = Color(0xFF09090B)
val CarbonPanel = Color(0xFF121216)
val CarbonInput = Color(0xFF19191F)
val GoldYellow = Color(0xFFFACC15)
val AmberGold = Color(0xFFEAB308)
val WarmBorder = Color(0xFF352E16)
val TextLight = Color(0xFFF4F4F5)
val TextMuted = Color(0xFFA1A1AA)

private val YellowBlackColorScheme = darkColorScheme(
    primary = GoldYellow,
    onPrimary = ObsidianBlack,
    primaryContainer = WarmBorder,
    onPrimaryContainer = GoldYellow,
    secondary = AmberGold,
    onSecondary = ObsidianBlack,
    background = ObsidianBlack,
    onBackground = TextLight,
    surface = CarbonPanel,
    onSurface = TextLight,
    surfaceVariant = CarbonInput,
    onSurfaceVariant = TextMuted,
    outline = WarmBorder,
)

@Composable
fun StemScribeTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = YellowBlackColorScheme,
        content = content,
    )
}

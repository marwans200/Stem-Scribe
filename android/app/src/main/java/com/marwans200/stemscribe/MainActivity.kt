package com.marwans200.stemscribe

import android.content.Intent
import android.media.MediaPlayer
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import com.marwans200.stemscribe.audio.*
import com.marwans200.stemscribe.ui.theme.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            StemScribeTheme {
                StemScribeScreen()
            }
        }
    }
}

@Composable
fun StemScribeScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var selectedTab by remember { mutableIntStateOf(0) }
    var selectedUri by remember { mutableStateOf<Uri?>(null) }
    var selectedName by remember { mutableStateOf("No song selected") }
    var runMode by remember { mutableStateOf(AndroidRunMode.VOCAL_REMOVER_ONLY) }
    var monophonic by remember { mutableStateOf(false) }
    var suppressHarmonics by remember { mutableStateOf(true) }

    var isRunning by remember { mutableStateOf(false) }
    var progress by remember { mutableFloatStateOf(0f) }
    var status by remember { mutableStateOf("Ready. Outputs save to Documents/StemScribe") }

    var savedProjects by remember { mutableStateOf(StemScribeEngine.scanSavedProjects(context)) }
    var activeProject by remember { mutableStateOf<SavedProject?>(savedProjects.firstOrNull()) }

    // Batch state
    var albumName by remember { mutableStateOf("Album_Batch") }
    val batchUris = remember { mutableStateListOf<Pair<Uri, String>>() }
    val batchStatuses = remember { mutableStateMapOf<Int, String>() }

    // Audio player state
    var playingFile by remember { mutableStateOf<File?>(null) }
    var isPlaying by remember { mutableStateOf(false) }
    val mediaPlayer = remember { MediaPlayer() }
    DisposableEffect(Unit) {
        onDispose { mediaPlayer.release() }
    }

    fun playAudio(file: File) {
        runCatching {
            mediaPlayer.reset()
            mediaPlayer.setDataSource(file.absolutePath)
            mediaPlayer.prepare()
            mediaPlayer.start()
            playingFile = file
            isPlaying = true
            mediaPlayer.setOnCompletionListener { isPlaying = false }
        }
    }

    fun shareFile(file: File, mime: String) {
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = mime
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        context.startActivity(Intent.createChooser(intent, "Share ${file.name}"))
    }

    val pickSingle = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            selectedUri = uri
            selectedName = StemScribeEngine.resolveDisplayName(context, uri)
            status = "Selected: $selectedName"
        }
    }

    val pickBatch = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        uris.forEach { u ->
            if (batchUris.none { it.first == u }) {
                batchUris.add(u to StemScribeEngine.resolveDisplayName(context, u))
            }
        }
    }

    Scaffold(
        containerColor = ObsidianBlack,
        topBar = {
            Column {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 12.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        "StemScribe",
                        style = MaterialTheme.typography.headlineSmall,
                        fontWeight = FontWeight.Bold,
                        color = GoldYellow,
                    )
                    Text("v0.2.0 • Documents/StemScribe", color = TextMuted, style = MaterialTheme.typography.labelMedium)
                }
                TabRow(
                    selectedTabIndex = selectedTab,
                    containerColor = CarbonPanel,
                    contentColor = GoldYellow,
                ) {
                    listOf("Process", "Stems & Player", "Batch / Album").forEachIndexed { idx, title ->
                        Tab(
                            selected = selectedTab == idx,
                            onClick = { selectedTab = idx },
                            text = { Text(title, fontWeight = if (selectedTab == idx) FontWeight.Bold else FontWeight.Normal) },
                        )
                    }
                }
            }
        },
    ) { padding ->
        Box(modifier = Modifier.fillMaxSize().padding(padding).padding(14.dp)) {
            when (selectedTab) {
                0 -> Column(
                    modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Card(
                        colors = CardDefaults.cardColors(containerColor = CarbonPanel),
                        border = BorderStroke(1.dp, WarmBorder),
                    ) {
                        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text("1. Song Selection", color = GoldYellow, fontWeight = FontWeight.SemiBold)
                            Text(selectedName, color = TextLight)
                            Button(onClick = { pickSingle.launch(arrayOf("audio/*")) }) {
                                Text("Choose Audio File")
                            }
                        }
                    }

                    Card(
                        colors = CardDefaults.cardColors(containerColor = CarbonPanel),
                        border = BorderStroke(1.dp, WarmBorder),
                    ) {
                        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text("2. Mode & Distortion Cleanup", color = GoldYellow, fontWeight = FontWeight.SemiBold)
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                RadioButton(
                                    selected = runMode == AndroidRunMode.VOCAL_REMOVER_ONLY,
                                    onClick = { runMode = AndroidRunMode.VOCAL_REMOVER_ONLY },
                                )
                                Text("Vocal Remover Only (Vocals + Instrumental)")
                            }
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                RadioButton(
                                    selected = runMode == AndroidRunMode.VOCALS_AND_TRANSCRIPTION,
                                    onClick = { runMode = AndroidRunMode.VOCALS_AND_TRANSCRIPTION },
                                )
                                Text("Vocal Remover + MIDI & MusicXML (Basic Pitch ONNX)")
                            }
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Checkbox(checked = suppressHarmonics, onCheckedChange = { suppressHarmonics = it })
                                Text("Suppress Distortion Harmonics (+8ve / +5th)")
                            }
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Checkbox(checked = monophonic, onCheckedChange = { monophonic = it })
                                Text("Monophonic Lead Mode (solos / vocals)")
                            }
                        }
                    }

                    Button(
                        enabled = !isRunning && selectedUri != null,
                        modifier = Modifier.fillMaxWidth().height(50.dp),
                        onClick = {
                            val uri = selectedUri ?: return@Button
                            isRunning = true
                            progress = 0f
                            scope.launch {
                                val result = runCatching {
                                    withContext(Dispatchers.Default) {
                                        val title = StemScribeEngine.resolveDisplayName(context, uri).substringBeforeLast('.')
                                        val outDir = File(StemScribeEngine.getDocumentsRoot(context), title)
                                        StemScribeEngine.processTrack(
                                            context = context,
                                            uri = uri,
                                            outputDir = outDir,
                                            mode = runMode,
                                            monophonic = monophonic,
                                            suppressHarmonics = suppressHarmonics,
                                        ) { frac, msg ->
                                            progress = frac
                                            status = msg
                                        }
                                    }
                                }
                                isRunning = false
                                result.onSuccess { proj ->
                                    activeProject = proj
                                    savedProjects = StemScribeEngine.scanSavedProjects(context)
                                    selectedTab = 1
                                }.onFailure { err ->
                                    status = "Error: ${err.message}"
                                }
                            }
                        },
                    ) {
                        Text(
                            if (isRunning) "Processing..." else "Run Separation",
                            fontWeight = FontWeight.Bold,
                        )
                    }

                    LinearProgressIndicator(progress = { progress }, modifier = Modifier.fillMaxWidth())
                    Text(status, color = TextMuted)
                }

                1 -> Column(modifier = Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text("Saved / Already Edited Sounds", color = GoldYellow, fontWeight = FontWeight.Bold)
                        OutlinedButton(onClick = { savedProjects = StemScribeEngine.scanSavedProjects(context) }) {
                            Text("Refresh")
                        }
                    }

                    if (savedProjects.isEmpty()) {
                        Text("No processed songs in Documents/StemScribe yet.", color = TextMuted)
                    } else {
                        LazyColumn(
                            modifier = Modifier.heightIn(max = 150.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            items(savedProjects) { proj ->
                                OutlinedButton(
                                    onClick = { activeProject = proj },
                                    modifier = Modifier.fillMaxWidth(),
                                    border = BorderStroke(
                                        1.dp,
                                        if (activeProject?.folder == proj.folder) GoldYellow else WarmBorder,
                                    ),
                                ) {
                                    Text(proj.name)
                                }
                            }
                        }
                    }

                    activeProject?.let { proj ->
                        Card(
                            colors = CardDefaults.cardColors(containerColor = CarbonPanel),
                            border = BorderStroke(1.dp, WarmBorder),
                            modifier = Modifier.fillMaxWidth().weight(1f),
                        ) {
                            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                                Text(proj.name, color = GoldYellow, fontWeight = FontWeight.Bold)
                                if (playingFile != null) {
                                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                        Text("Playing: ${playingFile!!.name}", color = TextLight, modifier = Modifier.weight(1f))
                                        Button(onClick = {
                                            if (isPlaying) {
                                                mediaPlayer.pause(); isPlaying = false
                                            } else {
                                                mediaPlayer.start(); isPlaying = true
                                            }
                                        }) { Text(if (isPlaying) "Pause" else "Play") }
                                    }
                                }
                                HorizontalDivider(color = WarmBorder)
                                LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                                    items(proj.wavFiles) { wav ->
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                                            verticalAlignment = Alignment.CenterVertically,
                                        ) {
                                            Text(wav.name, modifier = Modifier.weight(1f))
                                            Button(onClick = { playAudio(wav) }) { Text("Play") }
                                            OutlinedButton(onClick = { shareFile(wav, "audio/wav") }) { Text("Share") }
                                        }
                                    }
                                    items(proj.midiFiles) { mid ->
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                                            verticalAlignment = Alignment.CenterVertically,
                                        ) {
                                            Text("MIDI: ${mid.name}", modifier = Modifier.weight(1f), color = TextMuted)
                                            OutlinedButton(onClick = { shareFile(mid, "audio/midi") }) { Text("Share") }
                                        }
                                    }
                                    items(proj.xmlFiles) { xml ->
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                                            verticalAlignment = Alignment.CenterVertically,
                                        ) {
                                            Text("Score: ${xml.name}", modifier = Modifier.weight(1f), color = TextMuted)
                                            OutlinedButton(onClick = { shareFile(xml, "application/xml") }) { Text("Share") }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                2 -> Column(modifier = Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedTextField(
                        value = albumName,
                        onValueChange = { albumName = it },
                        label = { Text("Album / Batch Folder Name") },
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = { pickBatch.launch(arrayOf("audio/*")) }) { Text("Add Album Tracks") }
                        OutlinedButton(enabled = !isRunning, onClick = { batchUris.clear(); batchStatuses.clear() }) { Text("Clear") }
                    }
                    LazyColumn(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        items(batchUris.indices.toList()) { idx ->
                            val (_, name) = batchUris[idx]
                            Card(colors = CardDefaults.cardColors(containerColor = CarbonPanel), border = BorderStroke(1.dp, WarmBorder)) {
                                Row(Modifier.fillMaxWidth().padding(10.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                                    Text(name, modifier = Modifier.weight(1f))
                                    Text(batchStatuses[idx] ?: "Queued", color = GoldYellow)
                                }
                            }
                        }
                    }
                    Button(
                        enabled = !isRunning && batchUris.isNotEmpty(),
                        modifier = Modifier.fillMaxWidth().height(48.dp),
                        onClick = {
                            isRunning = true
                            scope.launch {
                                val root = File(StemScribeEngine.getDocumentsRoot(context), albumName.ifBlank { "Batch" })
                                for (idx in batchUris.indices) {
                                    val (uri, name) = batchUris[idx]
                                    batchStatuses[idx] = "Running..."
                                    val res = runCatching {
                                        withContext(Dispatchers.Default) {
                                            val outDir = File(root, name.substringBeforeLast('.'))
                                            StemScribeEngine.processTrack(
                                                context = context,
                                                uri = uri,
                                                outputDir = outDir,
                                                mode = runMode,
                                                monophonic = monophonic,
                                                suppressHarmonics = suppressHarmonics,
                                            ) { frac, _ ->
                                                batchStatuses[idx] = "${(frac * 100).toInt()}%"
                                            }
                                        }
                                    }
                                    batchStatuses[idx] = if (res.isSuccess) "Done" else "Error"
                                    res.getOrNull()?.let { activeProject = it }
                                }
                                savedProjects = StemScribeEngine.scanSavedProjects(context)
                                isRunning = false
                            }
                        },
                    ) {
                        Text(if (isRunning) "Processing Album..." else "Run Batch Queue", fontWeight = FontWeight.Bold)
                    }
                }
            }
        }
    }
}

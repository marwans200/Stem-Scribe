# StemScribe v0.2.0

**100% local ML instrument separator, vocal remover, and sheet music transcriber** in a **Yellow & Black** theme—featuring a standalone Windows `.exe` desktop app and a companion Kotlin/Compose Android app (`android/`).

## Features
- **Yellow & Black Studio Theme:** High-contrast dark obsidian + gold/yellow interface.
- **3 Processing Modes:**
  - **Full Stems + Sheet Music:** Separates `vocals`, `drums`, `bass`, `guitar`, `piano`, `other` (`htdemucs_6s`, `htdemucs`, or `htdemucs_ft`), transcribes MIDI, MusicXML, and renders multi-page **PDF** sheet music.
  - **Vocal Remover Only:** Extracts `vocals.wav` + `instrumental.wav` (karaoke/no-vocals mix) directly.
  - **All Stems Audio Only:** Extracts isolated `.wav` tracks without sheet music generation.
- **Playback of Already Edited / Saved Sounds:** Browse and play any previously processed song from `Documents\StemScribe` (or any audio file), view its sheet music, or re-transcribe stems with adjusted sliders.
- **Documents Output Location:** Saves outputs cleanly to `Documents\StemScribe\<SongName>\` (never cluttering your music folder).
- **Batch / Album Maker:** Queue multiple songs or an entire album folder and process every track sequentially into `Documents\StemScribe\<AlbumName>\<Track>\`.
- **Distorted Guitar Cleanup:** Merge Guitar + Other, harmonic overtone suppression (`+8ve`/`+5th`), monophonic lead mode, sensitivity/gate sliders, and grid quantization.
- **Android App ([android/](android/)):** Kotlin + Jetpack Compose app with Yellow & Black theme, on-device DSP Vocal Remover, on-device Basic Pitch (`nmp.onnx`) Audio-to-MIDI & MusicXML, saved stem player, and Batch/Album queue.

## Run on Windows
- **Standalone executable:** Download `StemScribe-v0.2.0-win64.zip` from **Releases**, extract, and run `StemScribe.exe`.
- **From source:**
  ```powershell
  .\.venv\Scripts\python.exe download_models.py
  $env:PYTHONPATH = "src"
  .\.venv\Scripts\python.exe -m stemscribe.main
  ```

## Rebuild `.exe` + `.zip`
```powershell
powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
```

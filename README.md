# StemScribe

**100% local ML instrument separator & sheet music transcriber** with a native Windows desktop UI (`PySide6`, non-web) and standalone `.exe` executable.

## Quick Start

### Run the Built Desktop App
Double-click:
- `dist\StemScribe\StemScribe.exe`

*(You can also drag-and-drop an audio file onto `StemScribe.exe`, or launch it from a terminal with `--cli` for headless processing.)*

### Run from Source (`.venv`)
```powershell
.\.venv\Scripts\python.exe -m stemscribe.main
```
Or headless CLI:
```powershell
.\.venv\Scripts\python.exe -m stemscribe.main "path\to\song.mp3" --cli --merge-guitar-other
```

## What It Does
1. **Instrument Separation (Demucs):** Splits `.mp3`, `.wav`, `.flac`, `.m4a`, `.ogg`, etc. into `vocals`, `drums`, `bass`, `guitar`, `piano`, and `other` stems (`htdemucs_6s`, `htdemucs`, or `htdemucs_ft`).
   - *First-run note:* Demucs downloads its neural network weights (~80–200 MB) to `%USERPROFILE%\.cache\torch\hub\checkpoints` the first time you pick a model, then runs completely offline afterward.
2. **Audio-to-MIDI Transcription (Basic Pitch ONNX):** Converts each separated melodic stem into polyphonic MIDI (`.mid`) without TensorFlow bloat.
3. **Distorted Guitar Cleanup Controls:**
   - **Merge Guitar + Other:** Keeps heavy guitar riffs that bleed between `guitar` and `other` intact.
   - **Suppress Distortion Harmonics:** Filters weak octave/fifth (`+12/+19/+24`) ghost overtones caused by distortion.
   - **Monophonic Lead Mode:** Enforces one note at a time for guitar solos or lead vocals.
   - **Re-Transcribe Stems:** Adjust sliders and regenerate MIDI + sheet music in seconds without re-running Demucs.
4. **Sheet Music Engraving (`music21` + `verovio` + Qt PDF):** Generates editable **MusicXML** (`.musicxml`), renders crisp multi-page sheet music inside the app, and exports **PDF** (`.pdf`) directly—no external MuseScore or LilyPond install required.

## Rebuild the `.exe`
```powershell
python download_models.py
powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
```

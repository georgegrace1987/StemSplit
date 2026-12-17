# StemSplit

A Windows desktop app for recording system output, viewing its frequency
spectrum, and separating music into instrument families using the pretrained
Demucs `htdemucs_6s` model. Processing happens locally.

Exported groups and how they map to the instrument taxonomy:

| Group | Source | Taxonomy |
|---|---|---|
| Vocals | vocals | (not an instrument family) |
| String | guitar + bass | String / Plucked |
| Keyboard | piano | Keyboard / Acoustic |
| Percussion | drums | Percussion |
| Other | everything else | Wind, bowed strings, electronic, ... |

No available model isolates bowed vs. plucked vs. struck strings, woodwind vs.
brass, or synthesizers vs. samplers. Instead, after separation the **Other** and
drums stems are scanned with the PANNs AudioSet tagger, which writes an
estimated list of the taxonomy categories heard (also saved as
`instruments.txt`). These are estimates; the first run downloads about 330 MB
of tagger data. If tagging fails, separation still completes.

## Run on Windows

The release is a standalone executable for 64-bit Windows. No Python
installation is required on the computer running the app. Download
`StemSplit.exe` from the release's `dist/` folder and double-click it.

The first separation downloads the Demucs model. Instrument tagging may also
download about 330 MB of data. Both require an internet connection.

To run from a source checkout with dependencies installed, use
`.\.venv\Scripts\python.exe -m stemsplit` from the repository root. Direct
execution of `stemsplit\__main__.py` is also supported.

## Build a Windows release

Build on 64-bit Windows with Python 3.11. From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install pyinstaller
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1
```

The resulting standalone app is `dist\StemSplit.exe`. The build does not bundle
the `demo/` folder or its audio files.

The dependencies include PyTorch and are large. The first separation downloads
the Demucs model from its official model host; an internet connection is needed
for that initial download. CPU separation can take several minutes. The
default PyTorch installation runs on the CPU; a compatible CUDA installation
may be installed separately according to PyTorch's instructions.

## Use

1. Select the Windows output device that is playing audio. Choose **Record
   system audio**, choose a WAV file to save, then **Stop recording**. Capture
   is loopback from the selected output, not the microphone. The app does not
   play the audio or interrupt normal output.
2. Alternatively, use **Open audio file** for WAV, FLAC, OGG, or other formats
   supported by the installed libsndfile. High-resolution PCM files are read
   at their original sample rate. Separation supports mono or stereo input.
3. Select the desired stems and choose **Separate selected stems**. Choose an
   output folder, not an audio file. The source's folder is preselected; click
   **Choose** to use it, or select another folder. A new uniquely named
   subfolder will hold the selected WAVs. The bottom-right progress bar tracks
   Demucs processing; tagging and export may take additional time before completion.
   The main frequency graph shows the source; each stem has its own graph.

The graphs show frequency spectra, not time-frequency spectrograms. The main
graph shows the latest audio during capture and source playback; otherwise it
shows an average. Stem graphs show each loaded stem during stem playback, even
when it is muted, and averages otherwise. Collapse section headers or individual
stem graphs to make room; scroll to reach content that does not fit. Below each
graph, Scale is the dominant pitch class, Chord
is an estimated dominant major or minor triad, and Tempo is an estimated BPM
for the whole recording or stem. These are approximate, not live chord or key
transcriptions; a dash means an estimate is unavailable. Separation occurs after recording, not in real time. The
four names are model output categories, **not verified instrument-presence
detection**: `other` combines everything outside vocals,
bass, and drums. Separation can contain artifacts and bleed; individual
instruments such as guitar and piano cannot be selected separately.

The Light Mode/Dark Mode toggle remembers your choice between launches.

Capture is stereo, 48 kHz, 24-bit WAV. Demucs resamples its input to 44.1 kHz
and exports stereo float32 WAV; it does not preserve the source's high
resolution. Spectra for separated stems reflect those exports. Windows
exclusive-mode or DRM-protected audio may not be capturable. Loopback behavior
depends on the output device and Windows audio settings. Only record material
you have permission to use.
Silent or perfectly phase-cancelled mono mixes cannot be separated by Demucs.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

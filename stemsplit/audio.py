"""Audio capture, frequency analysis, and model execution."""

import ctypes
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable

import numpy as np
import soundcard as sc
import soundfile as sf
from PySide6.QtCore import QThread, Signal

MODEL = "htdemucs_6s"
# Exported groups, mapped onto the instrument taxonomy via the six Demucs stems.
# Wind, bowed strings, electronic instruments and anything else stay in the residual.
FAMILIES = {
    "vocals": ("vocals",),
    "strings": ("guitar", "bass"),
    "keyboard": ("piano",),
    "percussion": ("drums",),
    "residual": ("other",),
}
FAMILY_LABELS = {
    "vocals": "Vocals",
    "strings": "String (plucked: guitar, bass)",
    "keyboard": "Keyboard (acoustic piano)",
    "percussion": "Percussion (drums)",
    "residual": "Wind / bowed / electronic / other",
}
STEMS = tuple(FAMILIES)
STEM_FAMILY = {part: family for family, parts in FAMILIES.items() for part in parts}
TAGGED_STEMS = ("other", "drums")
TAG_THRESHOLD = 0.15
TAG_CATEGORIES = {
    "String / Bowed": ("Bowed string instrument", "Violin, fiddle", "Cello", "Double bass", "String section"),
    "String / Plucked": ("Plucked string instrument", "Guitar", "Electric guitar", "Acoustic guitar", "Banjo",
                         "Mandolin", "Harp", "Sitar", "Ukulele", "Bass guitar"),
    "String / Struck": ("Hammered dulcimer", "Zither"),
    "Wind / Woodwind": ("Wind instrument, woodwind instrument", "Flute", "Saxophone", "Clarinet", "Oboe",
                        "Bassoon", "Harmonica", "Recorder"),
    "Wind / Brass": ("Brass instrument", "Trumpet", "Trombone", "French horn", "Tuba", "Bugle"),
    "Percussion / Membranophones": ("Drum", "Drum kit", "Snare drum", "Bass drum", "Timpani", "Tabla",
                                    "Tom-tom", "Conga", "Bongo"),
    "Percussion / Idiophones": ("Cymbal", "Hi-hat", "Xylophone", "Marimba, xylophone", "Glockenspiel",
                                "Vibraphone", "Tambourine", "Bell", "Gong", "Percussion", "Maraca", "Cowbell"),
    "Keyboard / Acoustic": ("Piano", "Organ", "Harpsichord", "Accordion"),
    "Keyboard / Electronic": ("Electric piano", "Electronic organ", "Hammond organ", "Keyboard (musical)"),
    "Electronic / Synthesizer": ("Synthesizer", "Electronic music", "Techno", "House music"),
    "Electronic / Drum machine": ("Drum machine", "Electronic dance music"),
    "Electronic / Sampler": ("Sampler",),
    "Electronic / Digital": ("Electronica", "Dubstep", "Trance music"),
}
SAMPLE_RATE = 48000
FFT_SIZE = 4096
CAPTURE_FRAMES = 4800
PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def spectrum(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Return one windowed, channel-averaged power spectrum in dBFS."""
    if samples.ndim == 1:
        samples = samples[:, None]
    if len(samples) == 0:
        raise ValueError("Audio contains no samples.")
    window = np.hanning(FFT_SIZE)
    data = np.zeros((FFT_SIZE, samples.shape[1]), dtype=np.float64)
    count = min(len(samples), FFT_SIZE)
    data[:count] = samples[:count]
    transformed = np.fft.rfft(data * window[:, None], axis=0)
    power = np.mean(np.abs(transformed) ** 2, axis=1) / (window.sum() / 2) ** 2
    frequencies = np.fft.rfftfreq(FFT_SIZE, 1 / sample_rate)
    return frequencies[1:], 10 * np.log10(np.maximum(power[1:], 1e-12))


def file_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Average spectral power across the entire file without loading it into memory."""
    total = None
    count = 0
    with sf.SoundFile(str(path)) as audio:
        sample_rate = audio.samplerate
        while True:
            samples = audio.read(FFT_SIZE, dtype="float32", always_2d=True)
            if not len(samples):
                break
            frequencies, db = spectrum(samples, sample_rate)
            power = 10 ** (db / 10)
            total = power if total is None else total + power
            count += 1
    if not count or total is None:
        raise ValueError("Audio file is empty.")
    return frequencies, 10 * np.log10(np.maximum(total / count, 1e-12))


def pitch_class_power(frequencies: np.ndarray, levels: np.ndarray) -> np.ndarray | None:
    valid = (frequencies >= 20) & (frequencies <= 5000)
    if not np.any(valid) or np.max(levels[valid]) < -90:
        return None
    midi = np.rint(69 + 12 * np.log2(frequencies[valid] / 440)).astype(int)
    power = 10 ** (levels[valid] / 10)
    return np.bincount(midi % 12, weights=power, minlength=12)


def estimate_scale(frequencies: np.ndarray, levels: np.ndarray) -> str | None:
    """Return the strongest pitch class in an average spectrum."""
    chroma = pitch_class_power(frequencies, levels)
    if chroma is None:
        return None
    return PITCH_CLASSES[int(np.argmax(chroma))]


def estimate_chord(frequencies: np.ndarray, levels: np.ndarray) -> str | None:
    """Estimate the dominant major or minor triad in an average spectrum."""
    chroma = pitch_class_power(frequencies, levels)
    if chroma is None:
        return None
    best_score = 0.0
    best_chord = None
    for root in range(12):
        for third, suffix in ((4, ""), (3, "m")):
            notes = chroma[[root, (root + third) % 12, (root + 7) % 12]]
            if np.min(notes) < np.max(chroma) * 0.1:
                continue
            score = float(np.sum(notes))
            if score > best_score:
                best_score = score
                best_chord = PITCH_CLASSES[root] + suffix
    return best_chord


def estimate_tempo(samples: np.ndarray, sample_rate: int) -> int | None:
    """Estimate BPM from periodic rises in short-window audio energy."""
    if samples.ndim == 1:
        samples = samples[:, None]
    frames_per_second = 20
    frame_size = max(1, round(sample_rate / frames_per_second))
    frame_count = len(samples) // frame_size
    if frame_count < frames_per_second * 3:
        return None
    frames = samples[:frame_count * frame_size].reshape(frame_count, frame_size, -1)
    energy = np.einsum("ijk,ijk->i", frames, frames) / (frame_size * frames.shape[2])
    return tempo_from_energy(energy, frames_per_second)


def tempo_from_energy(energy: np.ndarray, frames_per_second: int) -> int | None:
    frame_count = len(energy)
    if frame_count < frames_per_second * 3:
        return None
    onset = np.maximum(np.diff(energy, prepend=energy[0]), 0)
    if np.max(onset) <= 1e-12:
        return None
    onset -= onset.mean()
    fft_size = 1 << (2 * frame_count - 1).bit_length()
    transformed = np.fft.rfft(onset, n=fft_size)
    autocorrelation = np.fft.irfft(transformed * transformed.conj(), n=fft_size)[:frame_count]
    autocorrelation /= np.arange(frame_count, 0, -1)
    min_lag = round(frames_per_second * 60 / 240)
    max_lag = round(frames_per_second * 60 / 40)
    if frame_count <= max_lag or autocorrelation[0] <= 0:
        return None
    lag = min_lag + int(np.argmax(autocorrelation[min_lag:max_lag + 1]))
    if autocorrelation[lag] / autocorrelation[0] < 0.1:
        return None
    return round(frames_per_second * 60 / lag)


def file_tempo(path: Path) -> int | None:
    """Estimate tempo without loading a whole source file into memory."""
    frames_per_second = 20
    energies = []
    with sf.SoundFile(str(path)) as audio:
        frame_size = max(1, round(audio.samplerate / frames_per_second))
        while True:
            samples = audio.read(frame_size * 200, dtype="float32", always_2d=True)
            count = len(samples) // frame_size
            if not count:
                break
            frames = samples[:count * frame_size].reshape(count, frame_size, -1)
            energies.append(np.einsum("ijk,ijk->i", frames, frames) / (frame_size * frames.shape[2]))
    if not energies:
        return None
    return tempo_from_energy(np.concatenate(energies), frames_per_second)


class AnalysisWorker(QThread):
    result = Signal(object, object)
    summary = Signal(object)
    error = Signal(str)

    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def run(self) -> None:
        try:
            frequencies, levels = file_spectrum(self.path)
            self.result.emit(frequencies, levels)
            self.summary.emit((estimate_scale(frequencies, levels), estimate_chord(frequencies, levels),
                               file_tempo(self.path)))
        except Exception as exc:
            self.error.emit(f"Could not analyze audio: {exc}")


class StemLoadWorker(QThread):
    """Compute each stem's average spectrum and load its samples for playback."""
    result = Signal(object, object, int, object)
    error = Signal(str)

    def __init__(self, paths: dict[str, Path]):
        super().__init__()
        self.paths = paths

    def run(self) -> None:
        try:
            spectra, audio, summaries, rate = {}, {}, {}, 44100
            for stem, path in self.paths.items():
                spectra[stem] = file_spectrum(path)
                samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
                if samples.shape[1] == 1:
                    samples = np.repeat(samples, 2, axis=1)
                audio[stem] = np.ascontiguousarray(samples[:, :2])
                summaries[stem] = (estimate_scale(*spectra[stem]), estimate_chord(*spectra[stem]),
                                   estimate_tempo(samples, rate))
            self.result.emit(spectra, audio, rate, summaries)
        except Exception as exc:
            self.error.emit(f"Could not load stems: {exc}")


class CaptureWorker(QThread):
    spectrum_ready = Signal(object, object)
    saved = Signal(str)
    error = Signal(str)

    def __init__(self, device_id: str, path: Path):
        super().__init__()
        self.device_id = device_id
        self.path = path
        self.stop_requested = threading.Event()

    def stop(self) -> None:
        self.stop_requested.set()

    def run(self) -> None:
        try:
            result = ctypes.windll.ole32.CoInitializeEx(None, 0)
            if result < 0:
                raise OSError(f"Could not initialize Windows audio thread (HRESULT {result:#x}).")
            try:
                try:
                    microphone = sc.get_microphone(self.device_id, include_loopback=True)
                except Exception:
                    # Bluetooth profile switches replace endpoint ids, so the selected one can go stale.
                    default = sc.default_speaker()
                    if default is None:
                        raise
                    microphone = sc.get_microphone(default.id, include_loopback=True)
                # Reading must never wait on disk or FFT work, otherwise the loopback buffer
                # overruns and the recording contains silent gaps. A writer thread does that work.
                chunks: queue.Queue = queue.Queue()
                failure: list[BaseException] = []

                def write_chunks() -> None:
                    last_update = 0.0
                    try:
                        with sf.SoundFile(str(self.path), mode="w", samplerate=SAMPLE_RATE,
                                          channels=2, subtype="PCM_24") as output:
                            while True:
                                samples = chunks.get()
                                if samples is None:
                                    break
                                output.write(samples)
                                now = time.monotonic()
                                if now - last_update >= 0.1:
                                    last_update = now
                                    self.spectrum_ready.emit(*spectrum(samples[-FFT_SIZE:], SAMPLE_RATE))
                    except BaseException as exc:
                        failure.append(exc)

                writer = threading.Thread(target=write_chunks, daemon=True)
                writer.start()
                try:
                    with microphone.recorder(samplerate=SAMPLE_RATE, channels=2,
                                             blocksize=SAMPLE_RATE // 2) as recorder:
                        while not self.stop_requested.is_set() and not failure:
                            chunks.put(recorder.record(numframes=CAPTURE_FRAMES))
                finally:
                    chunks.put(None)
                    writer.join()
                if failure:
                    raise failure[0]
            finally:
                ctypes.windll.ole32.CoUninitialize()
            self.saved.emit(str(self.path))
        except Exception as exc:
            self.error.emit(f"Recording failed: {exc}")


def prepare_input(source: Path, destination: Path) -> None:
    """Convert libsndfile-supported inputs to a WAV that Demucs can read."""
    with sf.SoundFile(str(source)) as audio:
        if audio.channels not in (1, 2):
            raise ValueError("Only mono and stereo files are supported.")
        if len(audio) < 2:
            raise ValueError("Audio file is too short.")
        minimum = float("inf")
        maximum = float("-inf")
        with sf.SoundFile(str(destination), mode="w", samplerate=audio.samplerate,
                          channels=2, subtype="FLOAT") as output:
            while True:
                samples = audio.read(65536, dtype="float32", always_2d=True)
                if not len(samples):
                    break
                if not np.isfinite(samples).all():
                    raise ValueError("Audio contains non-finite samples.")
                reference = np.mean(samples, axis=1, dtype=np.float64)
                minimum = min(minimum, float(reference.min()))
                maximum = max(maximum, float(reference.max()))
                output.write(np.repeat(samples, 2, axis=1) if audio.channels == 1 else samples)
        if minimum == maximum:
            raise ValueError("The mono mix is constant or silent; Demucs cannot separate it.")


def mix_stems(sources: list[Path], target: Path) -> None:
    """Write the sample-wise sum of several equally long stems."""
    if len(sources) == 1:
        shutil.copyfile(sources[0], target)
        return
    total = None
    rate = None
    for source in sources:
        samples, rate = sf.read(str(source), dtype="float32", always_2d=True)
        total = samples if total is None else total[:len(samples)] + samples[:len(total)]
    sf.write(str(target), total, rate, subtype="FLOAT")


def categories_from_scores(scores: dict[str, float], threshold: float = TAG_THRESHOLD) -> list[tuple[str, float]]:
    """Reduce AudioSet label scores to taxonomy categories, strongest first."""
    found = []
    for category, labels in TAG_CATEGORIES.items():
        best = max((scores.get(label, 0.0) for label in labels), default=0.0)
        if best >= threshold:
            found.append((category, best))
    return sorted(found, key=lambda item: -item[1])


def tag_audio(path: Path) -> list[tuple[str, float]]:
    """Estimate which taxonomy categories are audible, using the PANNs AudioSet tagger."""
    import urllib.request
    data_dir = Path.home() / "panns_data"
    data_dir.mkdir(exist_ok=True)
    downloads = {
        "class_labels_indices.csv": (
            "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/metadata/"
            "class_labels_indices.csv", 0),
        "Cnn14_mAP=0.431.pth": (
            "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1", 3 * 10 ** 8),
    }
    for name, (url, minimum) in downloads.items():
        file = data_dir / name
        if not file.is_file() or file.stat().st_size < max(minimum, 1):
            urllib.request.urlretrieve(url, file)
    from panns_inference import AudioTagging, labels
    import torch
    import torchaudio.functional as taf
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
    samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = taf.resample(torch.from_numpy(samples.mean(axis=1)), rate, 32000).numpy()
    window = 32000 * 10
    clips = [mono[start:start + window] for start in range(0, max(len(mono), 1), window)]
    clips = [clip for clip in clips if len(clip) >= 32000] or [np.pad(mono, (0, max(0, 32000 - len(mono))))]
    tagger = AudioTagging(checkpoint_path=str(data_dir / "Cnn14_mAP=0.431.pth"), device="cpu")
    best: dict[str, float] = {}
    for clip in clips:
        output, _ = tagger.inference(clip[None, :])
        for label, score in zip(labels, output[0]):
            best[label] = max(best.get(label, 0.0), float(score))
    return categories_from_scores(best)


def classification_report(model_output: Path) -> str:
    lines = ["Detected instrument categories (estimates, not guarantees):"]
    try:
        for stem in TAGGED_STEMS:
            found = tag_audio(model_output / f"{stem}.wav")
            names = ", ".join(f"{name} ({score:.0%})" for name, score in found) or "nothing clear"
            lines.append(f"  {FAMILY_LABELS[STEM_FAMILY[stem]]}: {names}")
    except Exception as exc:
        return f"Instrument tagging unavailable: {exc}"
    return "\n".join(lines)


def run_demucs(command: list[str], environment: dict[str, str],
               progress: Callable[[int], None] | None = None) -> None:
    output = ""
    line = ""
    last_progress = -1
    frozen_log = Path(command[2]) if len(command) > 2 and command[1] == "--stemsplit-demucs" else None

    def consume(text: str) -> None:
        nonlocal output, line, last_progress
        for char in text:
            output = (output + char)[-4000:]
            if char in "\r\n":
                line = ""
                continue
            line = (line + char)[-4000:]
            if progress is not None and (line.endswith("seconds/s") or line.endswith("s/seconds")):
                match = re.match(r"\s*(\d{1,3})%\|", line)
                if match:
                    value = min(int(match.group(1)), 99)
                    if value > last_progress:
                        last_progress = value
                        progress(value)

    if frozen_log:
        frozen_log.write_text("", encoding="utf-8")

    with subprocess.Popen(
        command, stdout=subprocess.DEVNULL if frozen_log else subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, errors="replace", env=environment,
        creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
    ) as process:
        if frozen_log:
            with frozen_log.open("rb") as log:
                while process.poll() is None:
                    consume(log.read().decode("utf-8", errors="replace"))
                    time.sleep(0.05)
                consume(log.read().decode("utf-8", errors="replace"))
        else:
            assert process.stdout is not None
            while char := process.stdout.read(1):
                consume(char)
        if process.wait():
            raise RuntimeError(f"Demucs failed:\n{output.strip()}")


def separate(source: Path, output_parent: Path, selected: tuple[str, ...],
             tag: bool = False, progress: Callable[[int], None] | None = None) -> tuple[dict[str, Path], str]:
    if not selected or any(stem not in STEMS for stem in selected):
        raise ValueError("Select at least one valid stem.")
    with tempfile.TemporaryDirectory(prefix="stemsplit-") as temporary:
        temporary_path = Path(temporary)
        input_path = temporary_path / "input.wav"
        prepare_input(source, input_path)
        arguments = [
            "-n", MODEL, "--float32", "-o", str(temporary_path / "separated"), str(input_path),
        ]
        if getattr(sys, "frozen", False):
            command = [sys.executable, "--stemsplit-demucs", str(temporary_path / "demucs.log"), *arguments]
        else:
            command = [sys.executable, "-m", "demucs", *arguments]
        # Leave CPU headroom so the UI stays responsive while Demucs runs.
        threads = str(max(1, (os.cpu_count() or 2) - 2))
        environment = {**os.environ, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
        run_demucs(command, environment, progress)
        model_output = temporary_path / "separated" / MODEL / "input"
        for stem in selected:
            for part in FAMILIES[stem]:
                if not (model_output / f"{part}.wav").is_file():
                    raise RuntimeError(f"Demucs did not produce {part}.wav.")
        report = classification_report(model_output) if tag else ""
        output = Path(tempfile.mkdtemp(prefix="StemSplit-", dir=output_parent))
        paths = {}
        for stem in selected:
            target = output / f"{stem}.wav"
            mix_stems([model_output / f"{part}.wav" for part in FAMILIES[stem]], target)
            paths[stem] = target
        if report:
            (output / "instruments.txt").write_text(report, encoding="utf-8")
        return paths, report


class SeparationWorker(QThread):
    result = Signal(object, str)
    error = Signal(str)
    progress = Signal(int)

    def __init__(self, source: Path, output: Path, selected: tuple[str, ...], tag: bool = True):
        super().__init__()
        self.source = source
        self.output = output
        self.selected = selected
        self.tag = tag

    def run(self) -> None:
        try:
            self.result.emit(*separate(self.source, self.output, self.selected, self.tag, self.progress.emit))
        except Exception as exc:
            self.error.emit(f"Separation failed: {exc}")

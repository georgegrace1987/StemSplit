"""Synchronized multi-stem playback through the default output device."""

import ctypes
import threading
import time

import numpy as np
import soundcard as sc
from soundcard.mediafoundation import _ffi
from PySide6.QtCore import QObject, Signal

CHUNK = 2048
LIMIT_KNEE = 0.8


def soft_limit(samples: np.ndarray) -> np.ndarray:
    """Leave samples below the knee untouched and smoothly compress the rest into [-1, 1].

    Separated stems can sum above full scale; hard clipping that overshoot is audible as crackle.
    """
    magnitude = np.abs(samples)
    over = magnitude > LIMIT_KNEE
    if not over.any():
        return samples
    room = 1.0 - LIMIT_KNEE
    limited = samples.copy()
    limited[over] = np.sign(samples[over]) * (LIMIT_KNEE + room * np.tanh((magnitude[over] - LIMIT_KNEE) / room))
    return limited


def write_exact(output, data: np.ndarray, quit: threading.Event) -> None:
    """Queue data on a soundcard player, releasing exactly the frames that were written.

    soundcard's play() releases every free buffer frame on each pass even when fewer frames remain,
    so the unwritten part of the device buffer replays stale audio (irregular crackle).
    """
    data = np.ascontiguousarray(data, dtype=np.float32)
    while len(data) and not quit.is_set():
        count = min(output._render_available_frames(), len(data))
        if count == 0:
            time.sleep(0.001)
            continue
        buffer = output._render_buffer(count)
        _ffi.memmove(buffer[0], data[:count].tobytes(), count * data.shape[1] * 4)
        output._render_release(count)
        data = data[count:]


class StemPlayer(QObject):
    state_changed = Signal()
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.tracks: dict[str, np.ndarray] = {}
        self.active: set[str] = set()
        self.rate = 44100
        self.frames = 0
        self.frame = 0
        self.playing = False
        self.thread: threading.Thread | None = None
        self.quit = threading.Event()

    @property
    def loaded(self) -> bool:
        return bool(self.tracks)

    def load(self, tracks: dict[str, np.ndarray], rate: int) -> None:
        self.unload()
        self.tracks = tracks
        self.active = set(tracks)
        self.rate = rate
        self.frames = max((len(t) for t in tracks.values()), default=0)
        self.frame = 0

    def unload(self) -> None:
        self.quit.set()
        if self.thread is not None:
            self.thread.join()
        self.thread = None
        self.quit = threading.Event()
        self.tracks = {}
        self.active = set()
        self.frames = self.frame = 0
        self.playing = False
        self.state_changed.emit()

    def set_active(self, names: set[str]) -> None:
        self.active = set(names)

    def position(self) -> float:
        return self.frame / self.rate

    def duration(self) -> float:
        return self.frames / self.rate

    def play(self) -> None:
        if not self.loaded:
            return
        if self.frame >= self.frames:
            self.frame = 0
        self.playing = True
        if self.thread is None or not self.thread.is_alive():
            self.quit = threading.Event()
            self.thread = threading.Thread(target=self._run, args=(self.quit,), daemon=True)
            self.thread.start()
        self.state_changed.emit()

    def pause(self) -> None:
        self.playing = False
        self.state_changed.emit()

    def rewind(self) -> None:
        self.frame = 0

    def _mix(self, start: int, count: int) -> np.ndarray:
        mix = np.zeros((count, 2), dtype=np.float32)
        for name in tuple(self.active):
            chunk = self.tracks[name][start:start + count]
            mix[:len(chunk)] += chunk
        return soft_limit(mix)

    def _run(self, quit: threading.Event) -> None:
        ctypes.windll.ole32.CoInitializeEx(None, 0)
        try:
            with sc.default_speaker().player(samplerate=self.rate, channels=2,
                                             blocksize=self.rate // 8) as output:
                chunk = CHUNK
                while not quit.is_set():
                    if not self.playing:
                        time.sleep(0.02)
                        continue
                    start = self.frame
                    if start >= self.frames:
                        self.playing = False
                        self.frame = 0
                        self.state_changed.emit()
                        continue
                    write_exact(output, self._mix(start, chunk), quit)
                    # A rewind during the blocking write must not be overwritten.
                    if self.frame == start:
                        self.frame = start + min(chunk, self.frames - start)
        except Exception as exc:
            self.playing = False
            self.failed.emit(f"Playback failed: {exc}")
            self.state_changed.emit()
        finally:
            ctypes.windll.ole32.CoUninitialize()

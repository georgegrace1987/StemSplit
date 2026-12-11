import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from stemsplit.audio import (
    FFT_SIZE, AnalysisWorker, StemLoadWorker, categories_from_scores, estimate_chord, estimate_scale, estimate_tempo,
    file_spectrum, file_tempo, prepare_input, run_demucs, separate, spectrum,
)


class AudioTests(unittest.TestCase):
    def test_spectrum_finds_tone_and_averages_channels_without_cancellation(self):
        sample_rate = 40960
        time = np.arange(FFT_SIZE) / sample_rate
        tone = np.sin(2 * np.pi * 1000 * time)
        frequency, levels = spectrum(np.column_stack((tone, -tone)), sample_rate)
        peak = np.argmax(levels)
        self.assertEqual(frequency[peak], 1000)
        self.assertGreater(levels[peak], -1)

    def test_estimates_dominant_pitch_class_and_tempo(self):
        sample_rate = 8000
        time = np.arange(FFT_SIZE) / sample_rate
        frequencies, levels = spectrum(np.sin(2 * np.pi * 440 * time), sample_rate)
        self.assertEqual(estimate_scale(frequencies, levels), "A")

        samples = np.zeros((sample_rate * 8, 2), dtype=np.float32)
        for beat in range(0, len(samples), sample_rate // 2):
            samples[beat:beat + 20] = 1
        self.assertEqual(estimate_tempo(samples, sample_rate), 120)
        self.assertIsNone(estimate_tempo(np.zeros_like(samples), sample_rate))

    def test_estimates_major_and_minor_chords_but_not_silence_or_single_tone(self):
        sample_rate = 8192
        time = np.arange(FFT_SIZE) / sample_rate
        for third, expected in ((329.63, "C"), (311.13, "Cm")):
            samples = sum(np.sin(2 * np.pi * frequency * time) for frequency in (261.63, third, 392.00))
            self.assertEqual(estimate_chord(*spectrum(samples, sample_rate)), expected)
        self.assertIsNone(estimate_chord(*spectrum(np.zeros_like(time), sample_rate)))
        self.assertIsNone(estimate_chord(*spectrum(np.sin(2 * np.pi * 440 * time), sample_rate)))

    def test_source_analysis_emits_summary_and_streaming_tempo(self):
        sample_rate = 8000
        samples = np.zeros(sample_rate * 12 + 123, dtype=np.float32)
        for beat in range(0, len(samples), sample_rate // 2):
            samples[beat:beat + 20] = 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.wav"
            sf.write(path, samples, sample_rate, subtype="FLOAT")
            self.assertEqual(file_tempo(path), estimate_tempo(samples, sample_rate))
            worker = AnalysisWorker(path)
            summaries = []
            errors = []
            worker.summary.connect(summaries.append)
            worker.error.connect(errors.append)
            worker.run()
            self.assertEqual(errors, [])
            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0][2], 120)

    def test_stem_loader_emits_chord_summary(self):
        sample_rate = 8192
        time = np.arange(FFT_SIZE) / sample_rate
        samples = sum(np.sin(2 * np.pi * frequency * time) for frequency in (261.63, 311.13, 392.00)) / 3
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stem.wav"
            sf.write(path, samples, sample_rate, subtype="FLOAT")
            worker = StemLoadWorker({"keyboard": path})
            results = []
            errors = []
            worker.result.connect(lambda *args: results.append(args))
            worker.error.connect(errors.append)
            worker.run()
            self.assertEqual(errors, [])
            self.assertEqual(results[0][3]["keyboard"][1:], ("Cm", None))

    def test_high_resolution_file_is_read_and_prepared_without_downsampling(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.flac"
            target = Path(folder) / "input.wav"
            sample_rate = 96000
            time = np.arange(FFT_SIZE * 2) / sample_rate
            sf.write(source, np.sin(2 * np.pi * 1500 * time), sample_rate, subtype="PCM_24")
            frequencies, levels = file_spectrum(source)
            self.assertAlmostEqual(frequencies[np.argmax(levels)], 1500, delta=25)
            prepare_input(source, target)
            info = sf.info(target)
            self.assertEqual(info.samplerate, sample_rate)
            self.assertEqual(info.subtype, "FLOAT")
            self.assertEqual(info.frames, len(time))

    def test_prepare_rejects_multichannel_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "surround.wav"
            sf.write(source, np.zeros((100, 4)), 48000)
            with self.assertRaisesRegex(ValueError, "mono and stereo"):
                prepare_input(source, Path(folder) / "input.wav")

    def test_prepare_duplicates_mono_to_stereo_for_demucs(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "mono.wav"
            target = Path(folder) / "input.wav"
            samples = np.linspace(-0.5, 0.5, 100, dtype=np.float32)
            sf.write(source, samples, 44100, subtype="FLOAT")
            prepare_input(source, target)
            prepared, rate = sf.read(target, dtype="float32", always_2d=True)
            self.assertEqual(rate, 44100)
            self.assertEqual(prepared.shape, (100, 2))
            np.testing.assert_array_equal(prepared[:, 0], samples)
            np.testing.assert_array_equal(prepared[:, 1], samples)

    def test_prepare_rejects_silence_and_antiphase_stereo(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "silent.wav"
            target = Path(folder) / "input.wav"
            for samples in (np.zeros((100, 2)),
                            np.column_stack((np.linspace(-0.5, 0.5, 100),
                                             -np.linspace(-0.5, 0.5, 100)))):
                sf.write(source, samples, 44100, subtype="FLOAT")
                with self.assertRaisesRegex(ValueError, "constant or silent"):
                    prepare_input(source, target)

    def test_separation_exports_only_selected_stems(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "song.wav"
            sf.write(source, np.linspace(-0.5, 0.5, 100), 44100)

            def fake_run(command, _environment, _progress):
                output = Path(command[command.index("-o") + 1]) / "htdemucs_6s" / "input"
                output.mkdir(parents=True)
                for index, stem in enumerate(("vocals", "drums", "bass", "guitar", "piano", "other")):
                    sf.write(output / f"{stem}.wav", np.full((10, 2), 0.1 * (index + 1)), 44100, subtype="FLOAT")
            with patch("stemsplit.audio.run_demucs", side_effect=fake_run):
                result, report = separate(source, root, ("vocals", "strings"))
            self.assertEqual(set(result), {"vocals", "strings"})
            self.assertEqual(report, "")
            # strings = bass (0.3) + guitar (0.4)
            self.assertAlmostEqual(float(sf.read(result["strings"])[0][0, 0]), 0.7, places=5)
            self.assertEqual({path.name for path in result["vocals"].parent.iterdir()},
                             {"vocals.wav", "strings.wav"})

    def test_frozen_separation_invokes_demucs_helper_in_same_executable(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "song.wav"
            sf.write(source, np.linspace(-0.5, 0.5, 100), 44100)
            commands = []

            def fake_run(command, _environment, _progress):
                commands.append(command)
                output = Path(command[command.index("-o") + 1]) / "htdemucs_6s" / "input"
                output.mkdir(parents=True)
                sf.write(output / "vocals.wav", np.ones((10, 2), dtype=np.float32), 44100)

            with patch.object(sys, "frozen", True, create=True), \
                    patch("stemsplit.audio.run_demucs", side_effect=fake_run):
                result, _report = separate(source, root, ("vocals",))

            self.assertEqual(set(result), {"vocals"})
            self.assertEqual(commands[0][1], "--stemsplit-demucs")
            self.assertTrue(Path(commands[0][2]).name == "demucs.log")

    def test_tag_scores_map_to_taxonomy_categories(self):
        found = dict(categories_from_scores({"Trumpet": 0.6, "Flute": 0.3, "Violin, fiddle": 0.05}))
        self.assertEqual(set(found), {"Wind / Brass", "Wind / Woodwind"})

    def test_failed_model_does_not_create_export_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "song.wav"
            sf.write(source, np.linspace(-0.5, 0.5, 100), 44100)
            with patch("stemsplit.audio.run_demucs", side_effect=RuntimeError("Demucs failed: model error")):
                with self.assertRaisesRegex(RuntimeError, "model error"):
                    separate(source, root, ("vocals",))
            self.assertEqual([path.name for path in root.iterdir()], ["song.wav"])

    def test_demucs_progress_streams_before_exit_and_ignores_download_progress(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / "finished"
            acknowledged = Path(folder) / "acknowledged"
            script = (
                "import pathlib, sys, time; "
                "sys.stderr.write('80%|download| 8/10 [00:01, 2MB/s]\\r'); "
                "sys.stderr.write(' 10%|bar| 1/10 [00:01, 2seconds/s]\\r'); "
                "sys.stderr.flush(); "
                "deadline = time.monotonic() + 5\n"
                "while not pathlib.Path(sys.argv[2]).exists() and time.monotonic() < deadline:\n"
                "    time.sleep(0.01)\n"
                "pathlib.Path(sys.argv[1]).touch(); "
                "sys.stderr.write('100%|bar| 10/10 [00:02, 2s/seconds]\\n'); sys.stderr.flush()"
            )
            observed = []

            def on_progress(value):
                observed.append((value, marker.exists()))
                if value == 10:
                    acknowledged.touch()

            run_demucs([sys.executable, "-u", "-c", script, str(marker), str(acknowledged)],
                       dict(os.environ), on_progress)
            self.assertEqual(observed, [(10, False), (99, True)])

    def test_demucs_stream_preserves_failure_details(self):
        script = "import sys; sys.stderr.write('model error\\n'); sys.exit(1)"
        with self.assertRaisesRegex(RuntimeError, "model error"):
            run_demucs([sys.executable, "-u", "-c", script], dict(os.environ))

    def test_frozen_demucs_helper_captures_output_for_parent_process(self):
        from stemsplit._demucs_helper import run

        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "demucs.log"
            with patch("demucs.separate.main", side_effect=lambda arguments: print("Demucs", arguments)):
                run(log, ["--example"])
            self.assertEqual(log.read_text(encoding="utf-8"), "Demucs ['--example']\n")


if __name__ == "__main__":
    unittest.main()

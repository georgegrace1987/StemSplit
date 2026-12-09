import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from stemsplit.audio import FFT_SIZE, categories_from_scores, file_spectrum, prepare_input, separate, spectrum


class AudioTests(unittest.TestCase):
    def test_spectrum_finds_tone_and_averages_channels_without_cancellation(self):
        sample_rate = 40960
        time = np.arange(FFT_SIZE) / sample_rate
        tone = np.sin(2 * np.pi * 1000 * time)
        frequency, levels = spectrum(np.column_stack((tone, -tone)), sample_rate)
        peak = np.argmax(levels)
        self.assertEqual(frequency[peak], 1000)
        self.assertGreater(levels[peak], -1)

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

            def fake_run(command, **_kwargs):
                output = Path(command[command.index("-o") + 1]) / "htdemucs_6s" / "input"
                output.mkdir(parents=True)
                for index, stem in enumerate(("vocals", "drums", "bass", "guitar", "piano", "other")):
                    sf.write(output / f"{stem}.wav", np.full((10, 2), 0.1 * (index + 1)), 44100, subtype="FLOAT")
                return unittest.mock.Mock(returncode=0)

            with patch("stemsplit.audio.subprocess.run", side_effect=fake_run):
                result, report = separate(source, root, ("vocals", "strings"))
            self.assertEqual(set(result), {"vocals", "strings"})
            self.assertEqual(report, "")
            # strings = bass (0.3) + guitar (0.4)
            self.assertAlmostEqual(float(sf.read(result["strings"])[0][0, 0]), 0.7, places=5)
            self.assertEqual({path.name for path in result["vocals"].parent.iterdir()},
                             {"vocals.wav", "strings.wav"})

    def test_tag_scores_map_to_taxonomy_categories(self):
        found = dict(categories_from_scores({"Trumpet": 0.6, "Flute": 0.3, "Violin, fiddle": 0.05}))
        self.assertEqual(set(found), {"Wind / Brass", "Wind / Woodwind"})

    def test_failed_model_does_not_create_export_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "song.wav"
            sf.write(source, np.linspace(-0.5, 0.5, 100), 44100)
            failure = unittest.mock.Mock(returncode=1, stderr="model error", stdout="")
            with patch("stemsplit.audio.subprocess.run", return_value=failure):
                with self.assertRaisesRegex(RuntimeError, "model error"):
                    separate(source, root, ("vocals",))
            self.assertEqual([path.name for path in root.iterdir()], ["song.wav"])


if __name__ == "__main__":
    unittest.main()

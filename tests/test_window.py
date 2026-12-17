import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QObject, QSettings, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QFileDialog, QLabel, QPushButton, QScrollArea

from stemsplit.audio import FFT_SIZE, SeparationWorker, spectrum
from stemsplit.window import THEMES, MainWindow


class StemGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        with patch.object(MainWindow, "refresh_devices"):
            self.window = MainWindow()

    def tearDown(self):
        self.window.close()

    def test_logo_appears_next_to_title_in_both_themes(self):
        self.window.show()
        for width, height in ((420, 360), (1020, 800)):
            self.window.resize(width, height)
            light_geometry = None
            for dark, filename in ((False, "logo.png"), (True, "logo_dark.png")):
                self.window.set_dark_mode(dark)
                self.window.apply_scale()
                self.app.processEvents()
                logo = self.window.logo_label
                title = self.window.findChild(QLabel, "title")
                with self.subTest(dark=dark, size=(width, height)):
                    self.assertFalse(logo.pixmap().isNull())
                    original = QPixmap(str(Path(__file__).resolve().parents[1] / "stemsplit" / filename))
                    expected = original.scaled(
                        round(105 * self.window.scale), round(42 * self.window.scale),
                        Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
                    )
                    self.assertEqual(logo.pixmap().toImage(), expected.toImage())
                    if light_geometry is None:
                        light_geometry = logo.geometry()
                    else:
                        self.assertEqual(logo.geometry(), light_geometry)
                    self.assertTrue(logo.isVisible())
                    self.assertLess(logo.geometry().right(), title.geometry().left())
                    self.assertLess(title.geometry().right(), self.window.theme_label.geometry().left())
                    self.assertLessEqual(
                        abs(logo.geometry().center().y() - title.geometry().center().y()), 1
                    )

    def test_dark_logo_background_is_transparent(self):
        self.window.resize(1020, 800)
        self.window.set_dark_mode(True)
        self.window.show()
        self.app.processEvents()
        logo = self.window.logo_label
        image = logo.parentWidget().grab(logo.geometry()).toImage()
        background = QColor(THEMES["dark"]["bg"])
        self.assertEqual(image.pixelColor(2, 2), background)
        self.assertEqual(image.pixelColor(50, 20), background)
        self.assertNotEqual(image.pixelColor(44, 18), background)

    def test_components_can_be_minimized_individually(self):
        self.assertFalse(hasattr(self.window, "graph_source"))
        toggle_texts = [
            button.text()
            for button in self.window.findChildren(QPushButton)
            if button.objectName() == "section_toggle"
        ]
        self.assertIn("▼  1 · Source", toggle_texts)
        self.assertIn("▼  2 · Spectrum", toggle_texts)
        self.assertIn("▼  3 · Stems", toggle_texts)
        for button in self.window.findChildren(QPushButton):
            if button.objectName() == "section_toggle":
                button.click()
                self.assertTrue(button.text().startswith("▶"))
                button.click()
                self.assertTrue(button.text().startswith("▼"))

    def test_collapsed_components_release_space_and_scroll_on_overflow(self):
        self.window.resize(420, 360)
        self.window.show()
        self.app.processEvents()
        scroll = self.window.findChild(QScrollArea)

        expanded_height = self.window.source_card.height()
        self.window.source_card.collapse_toggle.click()
        self.app.processEvents()
        collapsed_height = self.window.source_card.height()
        self.assertFalse(self.window.source_card_body.isVisible())
        self.assertLess(collapsed_height, expanded_height)

        stem = "vocals"
        stem_toggle = next(
            button for button in self.window.findChildren(QPushButton)
            if button.objectName() == "collapse_toggle"
        )
        stem_frame = self.window.stem_frames[stem]
        expanded_stem_height = stem_frame.height()
        stem_toggle.click()
        self.app.processEvents()
        collapsed_stem_height = stem_frame.height()
        self.assertFalse(self.window.stem_card_bodies[stem].isVisible())
        self.assertLess(collapsed_stem_height, expanded_stem_height)
        stem_toggle.click()
        self.app.processEvents()
        self.assertTrue(self.window.stem_card_bodies[stem].isVisible())
        self.assertGreaterEqual(stem_frame.height(), collapsed_stem_height)

        self.window.resize(420, 360)
        self.app.processEvents()
        self.assertGreater(scroll.verticalScrollBar().maximum(), 0)

    def test_collapsed_sections_remain_compact_and_expanded_section_grows(self):
        self.window.resize(1020, 800)
        self.window.show()
        self.app.processEvents()
        graph = self.window.graph_card
        stems = self.window.split_card
        graph_height = graph.height()
        stems.collapse_toggle.click()
        self.app.processEvents()
        self.assertLessEqual(stems.height(), stems.sizeHint().height() + 2)
        self.assertGreater(graph.height(), graph_height)

        graph.collapse_toggle.click()
        self.app.processEvents()
        for card in (graph, stems):
            self.assertLessEqual(card.height(), card.sizeHint().height() + 2)
        self.assertEqual(self.window.findChild(QScrollArea).verticalScrollBar().maximum(), 0)
        self.window.resize(1400, 1000)
        self.app.processEvents()
        for card in (graph, stems):
            self.assertLessEqual(card.height(), card.sizeHint().height() + 2)

        stems.collapse_toggle.click()
        self.app.processEvents()
        self.assertLessEqual(graph.height(), graph.sizeHint().height() + 2)
        self.assertTrue(self.window.split_card_body.isVisible())
        self.assertGreater(stems.height(), stems.collapse_toggle.height() * 3)
        stems.collapse_toggle.click()
        graph.collapse_toggle.click()
        self.app.processEvents()
        self.assertTrue(self.window.graph_card_body.isVisible())
        self.assertLessEqual(stems.height(), stems.sizeHint().height() + 2)
        graph.collapse_toggle.click()
        self.window.source_card.collapse_toggle.click()
        self.app.processEvents()
        for card in (self.window.source_card, graph, stems):
            self.assertLessEqual(card.height(), card.sizeHint().height() + 2)
        self.assertEqual(self.window.findChild(QScrollArea).verticalScrollBar().maximum(), 0)

    def test_collapsed_stem_releases_width_for_other_stems(self):
        self.window.resize(1400, 1000)
        self.window.show()
        self.app.processEvents()
        frame = self.window.stem_frames["vocals"]
        neighbor = self.window.stem_frames["strings"]
        toggle = frame.findChild(QPushButton, "collapse_toggle")
        previous_width = neighbor.width()
        toggle.click()
        self.app.processEvents()
        self.assertLessEqual(frame.width(), frame.sizeHint().width() + 2)
        self.assertLessEqual(frame.height(), frame.sizeHint().height() + 2)
        self.assertGreater(neighbor.width(), previous_width)
        collapsed_width = frame.width()
        toggle.click()
        self.app.processEvents()
        self.assertTrue(self.window.stem_card_bodies["vocals"].isVisible())
        self.assertGreater(frame.width(), collapsed_width)

    def test_stem_graphs_follow_playback_and_restore_average_on_pause(self):
        rate = 8192
        t = np.arange(FFT_SIZE) / rate
        first = np.sin(2 * np.pi * 128 * t)
        second = np.sin(2 * np.pi * 1024 * t)
        samples = np.repeat(np.concatenate((first, second))[:, None], 2, axis=1)
        short = np.repeat(first[:, None], 2, axis=1)
        audio = {"vocals": samples, "strings": short}
        averages = {stem: spectrum(track, rate) for stem, track in audio.items()}
        self.window.show_stems(averages, audio, rate)
        self.window.play_checks["strings"].setChecked(False)
        curve = self.window.stem_curves["vocals"]
        average = curve.getData()[1].copy()

        self.window.player.playing = True
        self.window.player.frame = FFT_SIZE
        self.window.update_live_spectrum()
        first_levels = curve.getData()[1].copy()
        self.assertGreater(np.max(self.window.stem_curves["strings"].getData()[1]), -100)
        self.window.player.frame = 2 * FFT_SIZE
        self.window.update_live_spectrum()
        second_levels = curve.getData()[1].copy()
        self.assertFalse(np.allclose(first_levels, second_levels))
        self.assertLess(np.max(self.window.stem_curves["strings"].getData()[1]), -100)

        self.window.player.frame = FFT_SIZE
        self.window.update_live_spectrum()
        np.testing.assert_allclose(curve.getData()[1], first_levels)

        self.window.player.playing = False
        self.window.update_live_spectrum()
        np.testing.assert_allclose(curve.getData()[1], average)

    def test_larger_stem_plots_remain_accessible_at_small_window_sizes(self):
        self.window.resize(1020, 800)
        self.window.show()
        self.window.apply_scale()
        self.app.processEvents()
        self.assertGreaterEqual(self.window.plot.minimumHeight(), 160)
        scroll = self.window.findChild(QScrollArea)
        self.assertIsNotNone(scroll)
        plot = self.window.stem_plots["vocals"]
        normal_height = plot.height()
        self.window.resize(1400, 1000)
        self.window.apply_scale()
        self.app.processEvents()
        self.assertGreater(plot.height(), normal_height)
        self.window.resize(420, 360)
        self.window.apply_scale()
        self.app.processEvents()
        self.assertGreater(scroll.verticalScrollBar().maximum(), 0)
        self.assertGreater(scroll.horizontalScrollBar().maximum(), 0)
        for plot in self.window.stem_plots.values():
            self.assertGreaterEqual(plot.minimumHeight(), 120)
            self.assertGreaterEqual(plot.getAxis("left").style["tickFont"].pixelSize(), 10)

    def test_graph_summary_labels_are_centered_below_each_plot(self):
        rate = 8192
        t = np.arange(FFT_SIZE) / rate
        tone = np.sin(2 * np.pi * 440 * t)
        samples = np.repeat(tone[:, None], 2, axis=1)
        self.window.show_stems(
            {"vocals": spectrum(samples, rate)},
            {"vocals": samples},
            rate,
            {"vocals": ("A", "Am", 120)},
        )
        self.window.show_graph_summary(("C#", "F#m", 240))
        self.window.show()
        self.app.processEvents()
        for width, height in ((1020, 800), (420, 360)):
            self.window.resize(width, height)
            self.window.apply_scale()
            self.app.processEvents()
            row = self.window.graph_info_row
            plot = self.window.plot_container
            labels = self.window.graph_info_labels
            self.assertGreaterEqual(row.geometry().top(), plot.geometry().bottom())
            self.assertEqual(row.geometry().center().x(), plot.geometry().center().x())
            self.assertEqual(len({label.geometry().center().y() for label in labels}), 1)
            self.assertTrue(all(not label.wordWrap() for label in labels))
            self.assertTrue(all(label.width() >= label.fontMetrics().horizontalAdvance(label.text())
                                for label in labels))
            self.assertTrue(all(left.geometry().right() < right.geometry().left()
                                for left, right in zip(labels, labels[1:])))
            self.assertAlmostEqual(labels[0].geometry().left(),
                                   row.width() - 1 - labels[-1].geometry().right(), delta=2)
            for plot, label in [(self.window.stem_plot_containers[stem], label)
                                for stem, label in self.window.stem_info_labels.items()]:
                self.assertEqual(label.alignment(), Qt.AlignmentFlag.AlignCenter)
                self.assertGreaterEqual(label.geometry().top(), plot.geometry().bottom())
                self.assertEqual(label.geometry().center().x(), plot.geometry().center().x())
        self.assertEqual([label.text() for label in self.window.graph_info_labels],
                         ["Scale: C#", "Chord: F#m", "Tempo: 240 BPM"])
        self.assertEqual(self.window.stem_info_labels["vocals"].text(), "Scale: A\nChord: Am\nTempo: 120 BPM")
        self.window.clear_stems()
        self.assertEqual(self.window.stem_info_labels["vocals"].text(), "Scale: —\nChord: —\nTempo: —")

    def test_main_summary_is_cleared_when_analyzing_another_graph(self):
        self.window.show_graph_summary(("C", "Cm", 100))
        with patch.object(self.window, "start_worker"):
            self.window.analyze(Path("another.wav"))
        self.assertEqual([label.text() for label in self.window.graph_info_labels],
                         ["Scale: —", "Chord: —", "Tempo: —"])
        self.window.worker = None

    def test_theme_selection_persists_between_windows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "settings.ini")
            with patch("stemsplit.window.QSettings",
                       side_effect=lambda *_args: QSettings(path, QSettings.Format.IniFormat)), \
                    patch.object(MainWindow, "refresh_devices"):
                first = MainWindow()
                self.assertEqual(first.theme, "light")
                light_logo = first.logo_label.pixmap().toImage()
                first.theme_switch.setChecked(True)
                self.assertEqual(first.theme_label.text(), "Dark Mode")
                dark_logo = first.logo_label.pixmap().toImage()
                self.assertNotEqual(light_logo, dark_logo)
                self.assertIn("theme=dark", Path(path).read_text(encoding="utf-8"))
                first.close()
                second = MainWindow()
                self.assertTrue(second.theme_switch.isChecked())
                self.assertEqual(second.theme, "dark")
                self.assertEqual(second.theme_label.text(), "Dark Mode")
                self.assertEqual(second.logo_label.pixmap().toImage(), dark_logo)
                second.theme_switch.setChecked(False)
                second.close()
                third = MainWindow()
                self.assertFalse(third.theme_switch.isChecked())
                self.assertEqual(third.theme, "light")
                third.close()

    def test_instrument_tagging_unavailable_line_is_not_shown_in_ui(self):
        self.window.separation_finished(
            {"vocals": Path("vocals.wav")},
            "Instrument tagging unavailable: optional tagger is missing",
        )
        self.assertNotIn("Instrument tagging", self.window.output_label.text())


class SeparationDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_worker_forwards_live_progress(self):
        worker = SeparationWorker(Path("song.wav"), Path("."), ("vocals",))
        observed = []
        worker.progress.connect(observed.append)

        def fake_separate(_source, _output, _selected, _tag, progress):
            progress(37)
            return {"vocals": Path("vocals.wav")}, ""

        with patch("stemsplit.audio.separate", side_effect=fake_separate):
            worker.start()
            self.assertTrue(worker.wait(5000))
            self.app.processEvents()
        self.assertEqual(observed, [37])

    def test_source_folder_is_preselected_and_can_be_chosen(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "song.wav"
            with patch.object(MainWindow, "refresh_devices"), \
                    patch.object(MainWindow, "start_worker"), \
                    patch("stemsplit.window.SeparationWorker") as worker:
                window = MainWindow()
                window.source = source
                observed = {}

                def choose_folder():
                    dialog = self.app.activeModalWidget()
                    if not isinstance(dialog, QFileDialog):
                        observed["error"] = "Output folder dialog was not opened"
                        return
                    button = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Open)
                    observed["enabled"] = button.isEnabled()
                    observed["selection"] = dialog.selectedFiles()
                    button.click()
                    if not dialog.result():
                        dialog.reject()

                QTimer.singleShot(300, choose_folder)
                window.start_separation()
                self.assertNotIn("error", observed)
                self.assertTrue(observed["enabled"])
                self.assertEqual(Path(observed["selection"][0]), Path(folder))
                worker.assert_called_once_with(source, Path(folder), tuple(window.checkboxes))
                window.worker = None
                window.close()

    def test_progress_bar_tracks_separation_and_resets_after_error(self):
        class FakeWorker(QObject):
            progress = Signal(int)
            result = Signal(object, str)
            error = Signal(str)
            finished = Signal()

            def __init__(self, *_args):
                super().__init__()

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(MainWindow, "refresh_devices"), \
                patch.object(MainWindow, "start_worker"), \
                patch("stemsplit.window.SeparationWorker", FakeWorker), \
                patch("stemsplit.window.QMessageBox.critical"):
            window = MainWindow()
            window.resize(420, 360)
            window.show()
            self.app.processEvents()
            self.assertEqual(window.separation_progress.value(), 0)
            self.assertGreater(window.separation_progress.mapTo(window, window.separation_progress.rect().center()).y(),
                               window.height() - 50)
            window.source = Path(folder) / "song.wav"
            window.separation_progress.setValue(100)

            def choose_folder():
                dialog = self.app.activeModalWidget()
                dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Open).click()

            QTimer.singleShot(100, choose_folder)
            window.start_separation()
            self.assertEqual(window.separation_progress.value(), 0)
            window.worker.progress.emit(42)
            self.assertEqual(window.separation_progress.value(), 42)
            window.worker.result.emit({"vocals": Path(folder) / "vocals.wav"}, "")
            self.assertEqual(window.separation_progress.value(), 100)
            window.show_error("Separation failed: model error")
            self.assertEqual(window.separation_progress.value(), 0)
            window.worker = None
            window.close()


if __name__ == "__main__":
    unittest.main()

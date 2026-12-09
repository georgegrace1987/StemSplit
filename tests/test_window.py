import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QFileDialog

from stemsplit.window import MainWindow


class SeparationDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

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


if __name__ == "__main__":
    unittest.main()

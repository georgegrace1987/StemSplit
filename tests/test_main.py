import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class EntryPointTests(unittest.TestCase):
    def test_direct_and_module_launch(self):
        stub = """
import sys
import types

widgets = types.ModuleType("PySide6.QtWidgets")
class QApplication:
    def __init__(self, args): pass
    def setApplicationName(self, name): pass
    def exec(self): return 0
widgets.QApplication = QApplication
sys.modules["PySide6.QtWidgets"] = widgets

window = types.ModuleType("stemsplit.window")
class MainWindow:
    def show(self): print("window shown")
window.MainWindow = MainWindow
sys.modules["stemsplit.window"] = window
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "sitecustomize.py").write_text(stub, encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONPATH"] = temp_dir
            for args, cwd in (
                ([str(ROOT / "stemsplit" / "__main__.py")], temp_dir),
                (["-m", "stemsplit"], str(ROOT)),
            ):
                with self.subTest(args=args):
                    result = subprocess.run(
                        [sys.executable, *args], cwd=cwd, env=env,
                        capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("window shown", result.stdout)


if __name__ == "__main__":
    unittest.main()

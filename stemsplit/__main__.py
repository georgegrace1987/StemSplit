import sys
from pathlib import Path


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "stemsplit"


def main() -> None:
    if getattr(sys, "frozen", False) and len(sys.argv) > 1 and sys.argv[1] == "--stemsplit-demucs":
        from ._demucs_helper import run

        run(Path(sys.argv[2]), sys.argv[3:])
        return

    from PySide6.QtWidgets import QApplication

    from .window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("StemSplit")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

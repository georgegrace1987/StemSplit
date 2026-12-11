"""Frozen-app subprocess entry point for Demucs."""

import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


def run(log_path: Path, arguments: list[str]) -> None:
    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            with redirect_stdout(log), redirect_stderr(log):
                from demucs.separate import main

                main(arguments)
    except SystemExit:
        raise
    except BaseException:
        with log_path.open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        raise

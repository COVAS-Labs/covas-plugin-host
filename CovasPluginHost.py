"""Standalone desktop UI & PyInstaller entry point for COVAS Plugin Host."""

from __future__ import annotations

import multiprocessing

from app.ui import main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())

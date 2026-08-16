#!/usr/bin/env python3
"""Compatibility entry point for the root evidence verifier."""

from __future__ import annotations

from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    runpy.run_path(str(ROOT / "verify_final.py"), run_name="__main__")


if __name__ == "__main__":
    main()

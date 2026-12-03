"""Render every placeholder-free script to voice/scripts/<name>.wav. Run once with the key exported:

    python3 -m voice.render_scripts [--force]
"""
from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

from voice.prerecorded import FIXED_SCRIPTS, SCRIPTS_DIR
from voice.tts import openrouter_tts


def render(speak: Callable[[str], bytes], directory: Path = SCRIPTS_DIR,
           scripts: Mapping[str, str] = FIXED_SCRIPTS, force: bool = False) -> list[Path]:
    """Write one WAV per script; existing files are kept unless `force`. Returns the files written."""
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in scripts.items():
        path = directory / f"{name}.wav"
        if path.exists() and not force:
            continue
        path.write_bytes(speak(text))
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY is not set; export it to render the scripts.")
        return 2
    for path in render(openrouter_tts(timeout=30.0), force="--force" in argv):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

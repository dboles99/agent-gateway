"""Copy examples/governed_agent/ into demo/space/samples/ so the Space is self-contained.

Run from the repository root after changing the sample tasks:

    python demo/space/sync_samples.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "examples" / "governed_agent"
TARGET = Path(__file__).resolve().parent / "samples"
IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", ".venv", ".git")


def sync() -> list[str]:
    """Mirror the sample tasks and repos into demo/space/samples/."""
    if not SOURCE.is_dir():
        raise SystemExit(f"sample source not found: {SOURCE}")
    if TARGET.exists():
        shutil.rmtree(TARGET)
    copied: list[str] = []
    for item in sorted(SOURCE.iterdir()):
        destination = TARGET / item.name
        if item.is_dir():
            shutil.copytree(item, destination, ignore=IGNORE)
        else:
            shutil.copy2(item, destination)
        copied.append(item.name)
    return copied


if __name__ == "__main__":
    for name in sync():
        print(name)

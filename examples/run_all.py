#!/usr/bin/env python3
"""Run AIEcosystem Python capability tests (--quick or --all)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent

QUICK_SCRIPTS = [
    "01_models_status.py",
    "02_primary_chat.py",
    "03_vision_chat.py",
    "06_embeddings.py",
    "09_segment_and_features.py",
    "10_profile_import_export.py",
    "11_upscale_8k.py",
]

ALL_SCRIPTS = [
    "01_models_status.py",
    "02_primary_chat.py",
    "03_vision_chat.py",
    "04_deep_thinking.py",
    "05_heavy_coding.py",
    "06_embeddings.py",
    "07_ocr.py",
    "08_image_generate.py",
    "09_segment_and_features.py",
    "10_profile_import_export.py",
    "11_upscale_8k.py",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AIEcosystem capability examples")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Run fast capability suite (default)")
    mode.add_argument("--all", action="store_true", help="Run full suite including 8B, 14B, OCR, FLUX")
    args = parser.parse_args()

    scripts = ALL_SCRIPTS if args.all else QUICK_SCRIPTS
    results: list[tuple[str, bool, float]] = []

    for name in scripts:
        path = EXAMPLES_DIR / name
        print(f"\n>>> Running {name}")
        t0 = time.monotonic()
        proc = subprocess.run([sys.executable, str(path)], check=False)
        elapsed = time.monotonic() - t0
        ok = proc.returncode == 0
        results.append((name, ok, elapsed))
        print(f"<<< {name}: {'PASS' if ok else 'FAIL'} ({elapsed:.1f}s)")

    print("\n=== Summary ===")
    failed = 0
    for name, ok, elapsed in results:
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"  [{status}] {name} ({elapsed:.1f}s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

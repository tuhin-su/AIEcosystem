#!/usr/bin/env python3
"""Test ModelProfile export, import, and primary switching via aieco CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

AIECO_BIN = shutil.which("aieco") or "/opt/aiecosystem/target/release/aieco"
HOME_DIR = Path("/opt/aiecosystem") if Path("/opt/aiecosystem/models/manifest.toml").is_file() else Path(__file__).resolve().parent.parent


def _run(args: list[str]) -> str:
    proc = subprocess.run([AIECO_BIN, *args], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(args)}\n{proc.stderr}\n{proc.stdout}")
    return proc.stdout.strip()


def main() -> int:
    print("=== ModelProfile Export / Import / Set-Primary ===")
    with tempfile.TemporaryDirectory(prefix="aieco_profile_test_") as tmp:
        tmp_dir = Path(tmp)
        profile_path = tmp_dir / "qwen3_vl_4b.profile.json"
        temp_cfg = tmp_dir / "config.json"

        out1 = _run([
            "--home", str(HOME_DIR),
            "export-model", "qwen3_vl_4b_primary",
            "--output", str(profile_path),
            "--set-primary",
        ])
        print(out1)
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        print(f"Profile keys: {sorted(profile.keys())}")

        out2 = _run([
            "--home", str(HOME_DIR),
            "--config", str(temp_cfg),
            "import-model", str(profile_path),
            "--id", "custom_primary_demo",
            "--primary",
        ])
        print(out2)

        out3 = _run([
            "--home", str(HOME_DIR),
            "--config", str(temp_cfg),
            "set-primary", "custom_primary_demo",
        ])
        print(out3)

        saved = json.loads(temp_cfg.read_text(encoding="utf-8"))
        assert saved["primary_model"] == "custom_primary_demo"
        assert "custom_primary_demo" in saved["models"]
        print("Verified config.json round-trip cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

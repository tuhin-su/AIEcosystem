#!/usr/bin/env python3
"""Test .xz model bundle export, import, and primary switching via aiecosystem SDK."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from aiecosystem import Brain


def main() -> int:
    print("=== .xz Model Bundle Export / Import / Set-Primary ===")
    with tempfile.TemporaryDirectory(prefix="aieco_xz_test_") as tmp:
        tmp_dir = Path(tmp)
        bundle_path = tmp_dir / "qwen3_vl_4b.aieco.tar.xz"
        temp_cfg = tmp_dir / "config.json"

        brain = Brain(home=REPO_ROOT, config_path=temp_cfg)
        exported = brain.models.export_xz("qwen3_vl_4b_primary", bundle_path, set_primary=True)
        print(f"Exported .xz bundle: {exported}")
        assert exported.is_file()

        out_import = brain.models.import_xz(exported, model_id="custom_primary_demo", primary=True)
        print(out_import)

        brain.models.set_primary("custom_primary_demo")
        saved = json.loads(temp_cfg.read_text(encoding="utf-8"))
        assert saved["primary_model"] == "custom_primary_demo"
        assert "custom_primary_demo" in saved["models"]
        print("Verified .xz bundle round-trip and config.json cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Check live Brain models and topology via Unix IPC against AIEcosystem."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import MODEL_CATALOG, get_brain


def main() -> int:
    brain = get_brain()
    ps = brain.ps()
    print("=== Brain Live Status (brain.sock) ===")
    print(f"Primary model : {ps.get('primary_model')}")
    print(f"Active model  : {ps.get('active_model')}")
    for item in brain.models.list():
        files = ", ".join(MODEL_CATALOG.get(item.id, {}).get("files", ["(custom)"]))
        print(
            f"- {item.id}: primary={item.is_primary} "
            f"caps={list(item.capabilities)} files=[{files}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

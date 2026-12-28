#!/usr/bin/env python3
"""Test embeddings + cosine similarity (nomic_embed) via Brain Unix IPC."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import get_brain, print_model_header

MODEL_ID = "nomic_embed"


def main() -> int:
    print_model_header(MODEL_ID, "Text Embeddings")
    brain = get_brain()

    texts = [
        "Reverse engineering an ELF binary with Ghidra and gdb",
        "Disassembling Linux binaries for CTF pwn challenges",
        "Baking sourdough bread at home",
    ]

    emb = brain.embed(texts, model=MODEL_ID)
    print(f"Embed dims      : {emb.dimensions} ({len(emb.vectors)} vectors)")
    assert len(emb.vectors) == 3 and emb.dimensions == 768

    sim_related = emb.cosine(0, 1)
    sim_unrelated = emb.cosine(0, 2)
    print(f"Sim(rev, pwn)   : {sim_related:.4f}")
    print(f"Sim(rev, bread) : {sim_unrelated:.4f}")
    assert sim_related > sim_unrelated
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

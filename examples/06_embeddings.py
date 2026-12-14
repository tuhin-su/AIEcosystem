#!/usr/bin/env python3
"""Test embeddings + cosine similarity (nomic_embed) via /api/embed and /v1/embeddings."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import cosine_similarity, post_json, print_model_header

MODEL_ID = "nomic_embed"


def main() -> int:
    print_model_header(MODEL_ID, "Text Embeddings")

    texts = [
        "Reverse engineering an ELF binary with Ghidra and gdb",
        "Disassembling Linux binaries for CTF pwn challenges",
        "Baking sourdough bread at home",
    ]

    ollama_res = post_json("/api/embed", {"model": MODEL_ID, "input": texts})
    vecs = ollama_res["embeddings"]
    print(f"/api/embed dims : {ollama_res['dimensions']} ({len(vecs)} vectors)")
    assert len(vecs) == 3 and ollama_res["dimensions"] == 768

    sim_related = cosine_similarity(vecs[0], vecs[1])
    sim_unrelated = cosine_similarity(vecs[0], vecs[2])
    print(f"Sim(rev, pwn)   : {sim_related:.4f}")
    print(f"Sim(rev, bread) : {sim_unrelated:.4f}")
    assert sim_related > sim_unrelated

    openai_res = post_json("/v1/embeddings", {"model": MODEL_ID, "input": "Local AI brain check"})
    dim = len(openai_res["data"][0]["embedding"])
    print(f"/v1/embeddings  : model={openai_res['model']} dim={dim}")
    assert dim == 768
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

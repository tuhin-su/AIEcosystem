#!/usr/bin/env python3
"""Direct non-API Brain usage over data/brain.sock (zero HTTP/API)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from aiecosystem import Brain, ChatModel, EmbeddingModel, OnnxModel


def main() -> int:
    # Auto-connects to data/brain.sock (starts aieco-brain automatically if auto_start=True)
    with Brain(auto_start=True) as brain:
        print("Registered/enabled models:", [m.id for m in brain.models.list()])
        print("Live PS:", brain.ps())

        # 1. Single model with pin-point sampling + hardware parameter controls
        thinker = ChatModel(
            brain,
            "qwen3_vl_8b_thinking",
            temperature=0.2,
            top_p=0.9,
            max_tokens=512,
            disable_thinking=False,
        )
        res = thinker.ask("Summarize why local multi-model routing saves VRAM.")
        print("Thinking reply:", res.text[:200])

        # 2. Multi-model composition + scoped internal brain delegation
        group = brain.use(["qwen3_vl_4b_primary", "qwen3_vl_8b_thinking", "nomic_embed"])
        coupled = group.chat_coupled(
            "Briefly analyze 2+2 and note which models collaborated.",
            primary="qwen3_vl_4b_primary",
            max_hops=2,
            concise=True,
        )
        print("Coupled reply:", coupled.text)
        print("Delegation chain:", coupled.delegation_chain)

        # 3. Direct RAM embedding component
        emb = EmbeddingModel(brain).embed(["hello world", "local brain"])
        print("Embedding dims:", emb.dimensions, "cosine:", round(emb.cosine(0, 1), 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

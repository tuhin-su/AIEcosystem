"""Example 14: Register External Providers (NVIDIA, OpenRouter, Anthropic, Google) as Brain Components.

No HTTP API server required — runs directly through `Brain` over `data/brain.sock`.
"""

import os
from aiecosystem import Brain


def main() -> None:
    with Brain(auto_start=True) as brain:
        # 1. Inspect available built-in external provider presets
        print("Presets:", list(brain.models.external_presets().keys()))

        # 2. Register external providers (uses env vars if already exported, or secrets.json via api_key=...)
        brain.models.register_external(
            provider="nvidia",
            remote_model="nvidia/llama-3.1-nemotron-70b-instruct",
            model_id="nvidia_nemotron",
            api_key=os.environ.get("NVIDIA_API_KEY"),
            capabilities=["chat"],
            purpose="NVIDIA NIM hosted large reasoning specialist",
        )
        brain.models.register_external(
            provider="anthropic",
            remote_model="claude-3-7-sonnet-latest",
            model_id="claude_sonnet",
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
            capabilities=["chat", "vision"],
            recommended_ctx=200000,
            purpose="Anthropic Claude hybrid vision & reasoning specialist",
        )
        brain.models.reload() if hasattr(brain, "reload") else brain.reload_config()

        # 3. Call an external component directly like any local model
        if os.environ.get("NVIDIA_API_KEY"):
            res = brain.model("nvidia_nemotron").ask("Give one sentence on zero-copy IPC.")
            print("Direct NVIDIA reply:", res.text)

        # 4. Air-gap kill switch: instantly disable or enable all external providers
        brain.config.disable("brain.external", reload_live=True)
        print("External enabled?", brain.config.get_flag("brain.external"))
        brain.config.enable("brain.external", reload_live=True)


if __name__ == "__main__":
    main()

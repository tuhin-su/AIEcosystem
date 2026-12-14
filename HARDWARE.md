# Local Model Runtime Hardware

The background brain probes CPU, RAM, and GPU hardware into `config/hardware_profile.toml`. `models/manifest.toml` and the probe result determine model layer placement and context sizing.

The configured primary model is Qwen3-VL-4B, with Qwen3-VL-8B Thinking and Qwen3-14B as optional MCP-selected reasoning models. The supervisor monitors free VRAM and active gaming processes; when available GPU memory is low, it can retry inference with CPU/RAM offload.

Use `aieco --hardware-update status` to refresh the local hardware profile and display model fit warnings. `aieco status` shows the current configured models and listener address.

Hardware records and benchmark values in older project notes may describe earlier configurations; the current runtime settings are the ones in `models/manifest.toml` and `config/hardware_profile.toml`.

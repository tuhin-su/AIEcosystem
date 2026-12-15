# AIEcosystem Brain Structure

This document illustrates the modular class layout, configuration gates, zero-copy in-memory delegation loop, and three-slot hardware placement manager.

```mermaid
flowchart TD
    Main["aieco serve (src/main.rs)"] --> Cfg["EngineConfig (src/config/engine/)"]
    Main --> Hw["HardwareProfile (src/hardware/)"]
    Cfg --> BrainCfg["BrainModulesConfig"]
    Cfg --> ApiCfg["ApiConfig (enabled, openai_enabled, ollama_enabled)"]

    ApiCfg -- "api.enabled = true" --> Api["ApiServer :7878 (src/communicator/server/)"]
    Api --> State["ApiState (Arc ModelSupervisor, Bearer Token)"]

    Main -- "brain.enabled = true" --> Sup["Arc ModelSupervisor (src/runtime/mod.rs)"]
    State --> Sup
    BrainCfg --> Sup
    Hw --> Sup

    subgraph BrainCore["Hard-Coupled Internal Brain (Zero-Copy In-Memory)"]
        Sup --> GateMod["is_module_enabled_for (chat, vision, ocr, embed, img, upscale, onnx, soul)"]
        GateMod --> SoulBlock["build_soul_prompt_block (SOUL.md + SELF_STATE + EPISODIC_MEMORY)"]
        SoulBlock --> ChatLoop["openai_chat_completions (std::mem::take + Cow)"]
        ChatLoop --> Prompt["build_internal_brain_prompt (AIECO_INTERNAL_BRAIN)"]
        ChatLoop --> SingleHop["run_single_chat_completion (strips aieco_memory to soul_memory.json)"]
        SingleHop --> Parser["parse_internal_delegations (aieco_delegate)"]
        Parser -- "Delegation requested" --> Exec["execute_internal_delegation (up to 4 hops)"]
        Exec -- "AIECO_DELEGATION_RESULT" --> ChatLoop
    end

    subgraph Placement["Intelligent Hardware Manager (plan_model_placement_with_vram)"]
        Exec --> Planner{"PlacementTarget"}
        SingleHop --> Planner
        Planner -- "Primary or Free GPU" --> GPU1["PrimaryGpu (gpu_proc :18081, operation_gate)"]
        Planner -- "Free VRAM - 512 >= 1024 MiB" --> GPU2["SecondaryGpu (secondary_gpu_proc :18083, scaled -ngl)"]
        Planner -- "CPU / Embeddings / Offload" --> RAM["FastRamSlot (cpu_proc :18082, cpu_gate, -dev none -ngl 0)"]
        Exec -- "image_generation / upscale" --> SD["stable-diffusion.cpp (sd-cli)"]
        Exec -- "segmentation / visual_features" --> ONNX["ONNX Runtime (src/onnx.rs, spawn_blocking)"]
    end

    Watchdog["poll_lifecycle_tick (3s)"] --> Sup
```

## Module Map

| Layer | Folder | Purpose |
| --- | --- | --- |
| Config | `src/config/engine/`, `src/config/models/` | `EngineConfig`, `ApiConfig`, `BrainModulesConfig`, `ModelConfigOverride`, `ModelProfile` |
| Hardware | `src/hardware/enums/`, `models/`, `telemetry/` | `HardwareProfile`, `GpuVendor`, `AllocationMode`, `GpuDevice`, `ModelFitAssessment`, `LiveGpuTelemetry`, `GamingStatus` |
| Brain & Runtime | `src/runtime/brain/`, `enums/`, `manifest/`, `lifecycle/`, `media/`, `telemetry/` | `ModelSupervisor`, `InternalDelegationRequest`, `soul` (`SOUL.md`, `soul_memory.json`), `FlowTrace`, `PlacementTarget`, `OpenAiChatResponse`, `ManifestFile`, `ManifestModel`, leases, media & telemetry |
| Logging | `src/logging.rs`, `src/config/engine/log_config.rs` | Conditional 5-level logger (`AiecoLogger`, `LogLevel`, lazy `LogSink`, `AiecoTracingLayer`, `FlowTrace` — not loaded when `log.enabled = false`) |
| API Server | `src/communicator/server/` | `ApiServer`, `ApiState`, OpenAI (`/v1/*`) & Ollama (`/api/*`) endpoints |

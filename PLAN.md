# AIEcosystem Master Plan (Finalized from `QS.md`)

This document defines the finalized Rust architecture for **AIEcosystem**: a universal, hardware-adaptive, self-active local AI engine with a configurable **Engine Communicator** (`unix:path` + optional HTTP/WS API), **100-year human-style RAG & relational memory**, **`.aieco` PC-to-PC export/import**, and a **Universal Tool & Agent-Builder Hub** (MCP, AGY, Claude Code / Codex tools, Podman/Docker sandbox, and runtime skill/toolkit installation).

Related docs:
- [README.md](file:///home/master/Projects/AIEcosystem/README.md) — Overview, quickstart & CLI usage
- [HARDWARE.md](file:///home/master/Projects/AIEcosystem/HARDWARE.md) — Reference benchmarks on this machine (`RTX 3050 6GB` + `42 GiB` RAM)
- [MODEL.md](file:///home/master/Projects/AIEcosystem/MODEL.md) — Complete model & runtime catalog
- [QS.md](file:///home/master/Projects/AIEcosystem/QS.md) — Design decisions & user answers
- [models/manifest.toml](file:///home/master/Projects/AIEcosystem/models/manifest.toml) — Model registry

---

## 1. Confirmed Requirements (`QS.md` Analysis)

1. **Engine Communicator (`config.json` -> `users.json`):**
   - **Disabled by default (`communicator.enabled = false`):** External coding agents cannot connect until enabled in config; the engine runs itself locally with its own CLI and internal tools.
   - **When enabled:** Exposes a local **Unix domain socket** (`unix:path`, `0600` permissions) and optional **loopback HTTP + WebSocket/SSE API** (`/v1/chat/completions`, `/v1/embeddings`, `/v1/events`, `/mcp`, JSON-RPC).
   - **Multi-User Single Non-Expiring Token Auth:** `config.json` references `users.json` (`{ userdata: { id, name, profile, role, workspace, memory_namespace, token } }`). Each user authenticates with a non-expiring bearer token and gets isolated memory/profile scope.

2. **Universal Hardware Auto-Detection ("For Any PC"):**
   - **First-Boot Probe (`hardware_profile.toml`):** Automatically detects OS/arch, CPU physical cores vs SMT threads, total/available RAM, GPU count, per-GPU VRAM (`nvidia-smi` / CUDA, `rocm-smi`, Vulkan, Metal, or CPU-only), and power/thermal sensors. Reuses the cached profile on every restart until the user runs `--hardware-update`.
   - **Multi-GPU & Adaptive Memory:**
     - If `>= 2` GPUs exist with enough VRAM, distributes layers/slots across GPUs automatically.
     - If `<= 8 GiB` VRAM (like a 6 GB laptop GPU), enforces 1 exclusive GPU slot + RAM utilities (`-dev none -ngl 0 -t <phys_cores> -fit off -lm none`) and Gaming Mode auto-unload (`0 MiB` VRAM).
     - **Model Fit Warning / Single-Model Fallback:** Never crashes trying to force a heavy consolidation/escalation model onto insufficient hardware; warns the user if a model exceeds capacity and supports **single-model mode** cleanly.

3. **100-Year Human-Style RAG & Temporal Knowledge Graph:**
   - **Embedded Single-File SQLite (`rusqlite` bundled, per user namespace):**
     - **Working / Hot Tier:** Active context + recent episodes.
     - **Warm / Semantic Tier:** `FTS5` BM25 full-text + `768`-dim `nomic-embed` cosine similarity + **Temporal Knowledge Graph** (`entities`, `relations(subject, predicate, object, confidence, valid_from, valid_to, source_episode_id)`).
     - **Cold Archive Tier:** Never hard-deletes by default—distills old episodes into semantic facts + graph edges and compresses raw historical logs with Zstd (searchable on demand; explicit `/forget` supported).

4. **PC-to-PC `.aieco` Export & Import:**
   - Exports `self_state`, drives, self-reward scores, RAG + Knowledge Graph + cold archives, learned skills/experience, and `manifest.toml` model IDs/hashes into a `.aieco` (`tar + zstd`) bundle.
   - Excludes heavy `.gguf` weights by default (`--include-models` optional) so the target PC matches its own hardware.
   - Supports optional **passphrase encryption (`ChaCha20-Poly1305`)** and **`--mode replace` | `--mode merge`** (UUIDv7 deduplication + temporal edge resolution).

5. **Universal Tool, Container & Agent-Builder Hub:**
   - **MCP (Client + Server):** Connect any external stdio/HTTP MCP server at runtime, AND expose AIEcosystem's memory & tools over `/mcp` when communicator is enabled.
   - **AGY / Claude Code / Codex Compatible Tools:** Unified `ToolSpec` supporting `read_file`, `write_file`, `edit_file`, `glob_files`, `grep_search`, `execute_command` (scoped host OR **Podman/Docker** container sandbox), `update_steps`, `define_subagent` / `invoke_subagent` / `send_message`, `schedule`, and `web_fetch`.
   - **Runtime Skill / Toolkit Installer & Agent Builder:** Dynamically install/hot-load `skill.toml` toolkits (`cli`, `script`, `container`, `mcp`, `agent_template`) at runtime, author new reusable scripts/agents, and track tool reliability via self-reward.
   - **Tiered Self-Active Safety (Option A):** Background self-active ticks may run `read-only` tools + memory consolidation automatically, while writes, shell/container commands, or runtime skill installs during autonomous ticks queue a user **approval proposal**.

---

## 2. Rust Module Layout (`src/`)

- `src/main.rs` — CLI entrypoint (`serve`, `chat`, `--hardware-update`, `export`, `import`, `user`, `skill`, `status`, `gaming`)
- `src/config.rs` — `config.json` & `users.json` loader/manager (communicator disabled by default, multi-user non-expiring token lookup)
- `src/hardware.rs` — Universal hardware probe, `hardware_profile.toml` cache (`--hardware-update`), multi-GPU/VRAM planner, Gaming Mode watcher
- `src/memory/mod.rs` — 100-year SQLite memory engine (`FTS5` + `768`-dim vectors + Temporal Knowledge Graph + Hot/Warm/Cold Zstd archive + `self_state` / drives / self-reward)
- `src/bundle.rs` — `.aieco` Zstd + optional `ChaCha20-Poly1305` export/import (`replace` & `merge`)
- `src/tools/mod.rs` — Universal Tool Hub (MCP client/server, AGY/Claude/Codex file/search/subagent/schedule tools, Podman/Docker + host command executor, runtime `skill.toml` & agent-builder installer, Tiered Permission Gate)
- `src/runtime/mod.rs` — Model supervisor (`llama-server` Primary/Escalation + CPU `nomic-embed` + Gaming Mode unload/reload + single-model fallback warnings)
- `src/communicator/mod.rs` — `unix:path` & optional `axum` HTTP/WS/SSE/MCP server gated by `config.json` + `users.json` bearer auth
- `src/agent/mod.rs` — Self-active cognitive loop (homeostatic drives, Initiative Gate, user preemption, proposal queue, self-reward)
- `src/self_update.rs` — Transactional self-modification (`SelfUpdateManager`): Zstd source+binary checkpoints, panic hook (`last_panic.json`), runtime/compiler diagnostics (`cargo check --message-format=short`), boot health watchdog, and automatic rollback on verification failure or crash
- `src/inspect.rs` — Binary-only passive seeking window (`aieco inspect`): one-way `data/inspect_feed.jsonl` stream + `SQLITE_OPEN_READ_ONLY` snapshot + passive GPU telemetry (**no HTTP/Unix API endpoint**; AI has zero knowledge of observers)
# Historical design notes

This document describes an earlier, broader assistant design. It is not the current product contract. The executable now runs a local model engine with one OpenClaw MCP inference tool; see [README.md](README.md).


# AIEcosystem Architecture Questions (`QS.md`)

Please write your answers on the **`Answer:`** lines below (a short phrase, option number, or `"default"` is enough). Once you reply, I will finalize the full plan and build the Rust Engine Communicator & dependencies.

---

## 1. Engine Communicator (`unix:path` & API)

**Q1.1 — Default transports & endpoints:**
- Option A *(Recommended)*: Always start a local **Unix domain socket** (`unix:/run/user/<uid>/aiecosystem.sock`, or Windows named pipe on Windows) **plus** an optional loopback **HTTP + WebSocket/SSE API** (`127.0.0.1:7878`, OpenAI-compatible `/v1/chat/completions`, `/v1/embeddings` + `/v1/events` for live self-active notifications), toggled via config/CLI flag (`--enable-http`).
- Option B: Unix socket only (no TCP/HTTP port at all).
- Option C: HTTP/WebSocket always on + Unix socket.
**Answer:** 
it basse on config if communicater disable by defualt that mean no extarnal coding angent use that but it runnig it self with own tools 

**Q1.2 — API authentication & client access:**
- Option A *(Recommended)*: Unix socket relies on OS file permissions (`0600`, user-only); loopback HTTP has optional bearer token, and binding to LAN/non-localhost **requires** an auto-generated bearer token.
- Option B: No token even on localhost/LAN.
- Option C: Always require bearer token on both Unix socket and HTTP.
**Answer:** 
it multi user code base on singel token no expare it hold config.json -> users.json {userdata:{name, profile,etc, token}}
---

## 2. Universal Hardware Auto-Detection (Any PC, Not Just This Laptop)

**Q2.1 — How should the Engine detect and adapt to unknown hardware on first boot?**
- Option A *(Recommended)*: Run a **hardware probe + micro-benchmark** on first startup (detect OS/arch, CPU physical cores vs SMT, RAM total/free/channels, GPU backend—NVIDIA CUDA / AMD ROCm / Vulkan / Apple Metal / CPU-only, multi-GPU VRAM) -> generate a local `hardware_profile.toml` -> dynamically pick `llama-server` flags (`-ngl`, `-c`, `-ctk/-ctv`, `-nkvo`, `-t`, `-fit off`) and concurrency policy (e.g., 1 GPU slot on `<= 8 GiB` VRAM, multiple co-resident models on `>= 16–24 GiB` VRAM, CPU-only fallback if no GPU).
- Option B: Static preset tiers (`low_vram`, `mid_vram`, `high_vram`, `cpu_only`) chosen automatically by VRAM size without running a micro-benchmark.
**Answer:** 
yes it first boot detect vram ram card count etc and create profile untell user run agen --hardware-update

**Q2.2 — Multi-GPU / Cross-Platform Runtime Management:**
- Option A *(Recommended)*: Support multi-GPU splitting/assignment when `>= 2` GPUs exist, and auto-download/verify the matching runtime binary (`CUDA`, `Vulkan`, `ROCm`, `Metal`, `CPU`) for the host OS (`Linux`, `Windows`, `macOS`).
- Option B: Linux-first (`CUDA` / `Vulkan` / `CPU`) for v1, keep Windows/macOS as trait stubs until tested.
**Answer:** 
yes if have multi GUPU and enug it ajest 
---

## 3. 100-Year Human-Style RAG & Relational Memory

**Q3.1 — Storage engine for 100-year memory + entity relations:**
- Option A *(Recommended)*: **Embedded single-file Rust SQLite (`rusqlite` bundled)** combining:
  - Episodic & semantic chunks (`FTS5` BM25 + `768`-dim vector similarity index)
  - **Temporal Knowledge Graph** (`entities`, `relations(subject, predicate, object, confidence, valid_from, valid_to, source_episode_id)`)
  - **Hot / Warm / Cold tiers** (recent raw episodes -> consolidated monthly/yearly summaries -> compressed cold archive so retrieval stays `< 20 ms` even after 100 years of logs).
- Option B: External vector/graph server (e.g., Qdrant / Neo4j) instead of single-file embedded SQLite.
**Answer:** 
As Ai choose best one with your exprianse 

**Q3.2 — What happens to old / low-value memories over decades?**
- Option A *(Recommended)*: **Never hard-delete by default**—summarize and compress old episodes into semantic facts + graph relations while moving raw logs to a cold compressed SQLite/Zstd archive (searchable on demand). User can explicitly `/forget` anything.
- Option B: Permanently prune low-salience trivial chatter after N days.
**Answer:** 
Tolt it not abel run it model too hing or tell if you want run singel model 

---

## 4. Export & Import Across PCs (Memory + Experience)

**Q4.1 — What should be inside an `.aieco` export bundle?**
- Option A *(Recommended)*: Full identity (`self_state`, drives, self-reward weights), all RAG + Knowledge Graph + cold archives, learned **experience** (skills, tool recipes, user preferences), and `manifest.toml` model IDs/hashes—**excluding** multi-GB `.gguf` weights by default (with an optional `--include-models` flag) so the target PC adapts to its own hardware.
- Option B: Always bundle the `.gguf` models too by default.
**Answer:** 
 Option A 

**Q4.2 — Security & conflict handling on import to another PC:**
- Option A *(Recommended)*: Support **Zstd compression + optional passphrase encryption (`age` / `ChaCha20-Poly1305`)**, and support both `--mode replace` (fresh PC migration) and `--mode merge` (UUIDv7 deduplication + temporal conflict resolution so two PCs can merge experiences).
- Option B: Unencrypted archive + replace-only import.
**Answer:** 
Option A
---

## 5. Runtime Cross-Coding Tool & Skill Installer (Codex / OpenClaw Style, "Similar But Different")

**Q5.1 — How should "similar but different" from Codex / OpenClaw work?**
Please tell me your priority on what makes yours distinct, and which capabilities you want in v1:
- Option A *(Recommended)*: Build a **native Rust Tool & Skill Runtime** inside the Engine Communicator with:
  1. **Built-in Coding & OS Tools:** file read/edit/patch, scoped shell runner, git/build/test, web/doc fetch, MCP client (connect any external MCP server at runtime).
  2. **Runtime Skill / Tool Installer (`skill install`):** assistant or user can install/hot-load tools at runtime via declarative `skill.toml` packages (wrapping native CLI binaries, WASM modules compiled from Rust/C++, Docker images, or MCP servers); any executable code authored by the engine must be written in Rust or C++.
  3. **What makes it different:** Deeply wired into the **100-year Knowledge Graph** (remembers past fixes, repo patterns, and tool reliability scores via self-reward) + **hardware/gaming-aware scheduler** + **shared Engine Communicator** (any IDE, CLI, or agent client shares one brain & memory).
- What extra Codex/OpenClaw features matter most to you (e.g., browser automation, multi-agent sub-workers, Telegram/Discord bridge, IDE plugin, Docker sandbox)?
**Answer:** 
All all it run command in execute and also use docker/po

**Q5.2 — Safety & Approval Policy when Self-Active (Autonomous vs User-Prompted):**
- Option A *(Recommended)*: **Tiered permissions**—in autonomous/self-active ticks, only `read-only` tools + memory consolidation run automatically; any file write, shell command, or runtime tool/package install during self-active mode queues a proposal for your approval (while interactive user-prompted coding can run with workspace auto-approve or per-command confirm).
- Option B: Full autonomous write/install inside the active workspace without asking.
- Option C: Always ask before every write, shell command, and tool install.
**Answer:** 
Option A 
---

## 6. Dependencies & Build Environment

**Q6.1 — Network & system package installs:**
- Are you okay with `cargo` fetching crates (`tokio`, `axum`, `rusqlite`, `serde`, `toml`, `sysinfo`, `reqwest`, `zstd`, `chacha20poly1305`, `uuid`, etc.) and installing any needed OS build tools (e.g., `pkg-config` / `clang` if a crate needs them), keeping everything self-contained inside this repo?
**Answer:** 
yes
# Historical design Q&A

This file records earlier design decisions and does not describe the current runtime. The current product is the local model engine plus OpenClaw MCP inference tool described in [README.md](README.md).


from __future__ import annotations

import base64
import json
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from aiecosystem import (
    AIEcosystemError,
    Brain,
    BrainConfigManager,
    ChatModel,
    EmbeddingModel,
    ImageGenModel,
    ImageResult,
    ModelSet,
    OcrModel,
    OnnxModel,
    UpscaleModel,
    UpscaleResult,
)


def _make_fake_home(root: Path) -> None:
    (root / "models").mkdir(parents=True, exist_ok=True)
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "models/primary.gguf").write_bytes(b"gguf")
    (root / "models/manifest.toml").write_text(
        """
[lifecycle]
primary_model = "primary_chat"

[[models]]
id = "primary_chat"
backend = "llama"
path = "models/primary.gguf"
capabilities = ["chat", "vision"]
recommended_ctx = 16384
gpu_layers = -1

[[models]]
id = "nomic_embed"
backend = "llama"
path = "models/primary.gguf"
capabilities = ["embeddings"]
recommended_ctx = 4096
gpu_layers = 0

[[models]]
id = "cpsam_segmentation"
backend = "onnx"
path = "models/primary.gguf"
capabilities = ["segmentation"]

[[models]]
id = "dinov2_features"
backend = "onnx"
path = "models/primary.gguf"
capabilities = ["visual_features"]

[[models]]
id = "qwen_image_edit"
backend = "stable_diffusion"
architecture = "qwen_image_edit"
path = "models/primary.gguf"
capabilities = ["image_generation", "nsfw"]

[[models]]
id = "ultrasharp_upscale"
backend = "stable_diffusion"
path = "models/primary.gguf"
capabilities = ["upscale"]

[[models]]
id = "unlimited_ocr_2"
backend = "llama_ocr2"
path = "models/primary.gguf"
capabilities = ["ocr"]
""",
        encoding="utf-8",
    )
    (root / "config/config.json").write_text(
        json.dumps(
            {
                "brain": {"enabled": True, "internal_brain": True},
                "api": {"enabled": False, "http_bind": "127.0.0.1:7878", "token_file": "data/api-token"},
                "data_dir": "data",
                "manifest_path": "models/manifest.toml",
            }
        ),
        encoding="utf-8",
    )


class _UnixMockServer:
    def __init__(self, sock_path: Path) -> None:
        self.sock_path = sock_path
        self.requests: list[dict] = []
        self.soul_md = "# Test Soul\nUnified test identity."
        self.soul_memories: list[dict[str, str]] = []
        self.log_enabled = True
        self.log_level = "info"
        self.log_lines = [
            "2026-12-15 16:10:01.102 [INFO ] flow       | REQ#0001 request -> primary_chat",
            "2026-12-15 16:10:02.310 [INFO ] route      | REQ#0001 primary_chat -> qwen_image_edit (pass: prompt)",
            "2026-12-15 16:10:04.115 [INFO ] flow       | REQ#0001 DONE request -> primary_chat -> qwen_image_edit -> response (3.01s)",
        ]
        self._stop = False
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(str(sock_path))
        self._srv.listen(8)
        self._srv.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop:
            try:
                conn, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                data = b""
                while not data.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                if not data:
                    continue
                req = json.loads(data.decode("utf-8"))
                self.requests.append(req)
                action = req.get("action")
                if action == "ps":
                    resp = {"ok": True, "ps": {"primary_model": "primary_chat"}}
                elif action == "topology":
                    resp = {"ok": True, "topology": {"coupled_brain": True}}
                elif action == "loras":
                    resp = {
                        "ok": True,
                        "loras": [
                            {
                                "name": "qwen-edit-skin",
                                "model": "qwen_image_edit",
                                "compatible_models": ["qwen_image_edit", "qwen_image_edit_alt"],
                                "compatible_architectures": ["qwen_image_edit", "qwen_image"],
                                "shared": True,
                                "usable": True,
                                "size_mib": 281.0,
                                "default_loaded": False,
                            },
                            {
                                "name": "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16",
                                "model": "qwen_image_edit",
                                "compatible_models": ["qwen_image_edit"],
                                "compatible_architectures": ["qwen_image_edit", "qwen_image"],
                                "shared": True,
                                "usable": True,
                                "size_mib": 810.0,
                                "default_loaded": False,
                            },
                        ],
                    }
                elif action == "reload":
                    resp = {"ok": True, "brain": {"enabled": True}}
                elif action == "minmap":
                    resp = {
                        "ok": True,
                        "minmap": {
                            "minmap_path": str(self.sock_path.parent.parent / "models/hf_minmap.toml"),
                            "count": 2,
                            "installed_count": 1,
                            "entries": [
                                {"id": "qwen3_0_6b", "kind": "model", "hf_repo": "unsloth/Qwen3-0.6B-GGUF", "installed": False},
                                {"id": "qwen-edit-skin", "kind": "lora", "hf_repo": "tlennon-ie/qwen-edit-skin", "installed": True},
                            ],
                        },
                    }
                elif action in ("pull", "download"):
                    target = req.get("target")
                    resp = {
                        "ok": True,
                        "result": {
                            "id": req.get("id") or str(target).split("/")[-1],
                            "kind": req.get("kind") or "model",
                            "hf_repo": target,
                            "file": req.get("file") or "model-Q4_K_M.gguf",
                            "local_path": "models/imported/mock/model-Q4_K_M.gguf",
                            "size_bytes": 1024,
                            "size_mib": 0.001,
                            "already_present": False,
                            "registered_in_config": True,
                            "capabilities": req.get("capabilities") or ["chat"],
                        },
                    }
                elif action == "soul_get":
                    resp = {
                        "ok": True,
                        "soul": {
                            "enabled": True,
                            "soul_path": str(self.sock_path.parent.parent / "config/SOUL.md"),
                            "memory_path": str(self.sock_path.parent / "soul_memory.json"),
                            "soul_md": self.soul_md,
                            "self_state": "- Active Voice: primary_chat",
                            "memories": list(self.soul_memories),
                        },
                    }
                elif action == "soul_set":
                    self.soul_md = req.get("soul_md", "")
                    resp = {
                        "ok": True,
                        "soul": {
                            "enabled": True,
                            "soul_path": str(self.sock_path.parent.parent / "config/SOUL.md"),
                            "memory_path": str(self.sock_path.parent / "soul_memory.json"),
                            "soul_md": self.soul_md,
                            "self_state": "- Active Voice: primary_chat",
                            "memories": list(self.soul_memories),
                        },
                    }
                elif action == "soul_remember":
                    entry = {
                        "ts": "2026-12-15T00:00:00Z",
                        "kind": req.get("kind", "reflection"),
                        "model": req.get("model", "primary_chat"),
                        "note": req.get("note", ""),
                    }
                    self.soul_memories.append(entry)
                    resp = {
                        "ok": True,
                        "added": True,
                        "entry": entry,
                        "memories": list(self.soul_memories),
                    }
                elif action == "soul_clear":
                    self.soul_memories.clear()
                    resp = {"ok": True, "cleared": True, "memories": []}
                elif action == "logs_get":
                    lvl_map = {"error": 1, "warn": 2, "info": 3, "debug": 4, "trace": 5}
                    resp = {
                        "ok": True,
                        "logs": {
                            "enabled": self.log_enabled,
                            "loaded": self.log_enabled,
                            "level": self.log_level,
                            "level_num": lvl_map.get(self.log_level, 3),
                            "console": True,
                            "dir": str(self.sock_path.parent / "logs"),
                            "file": str(self.sock_path.parent / "logs/aieco.log"),
                            "exists": self.log_enabled,
                            "size_bytes": 128 if self.log_enabled else 0,
                            "lines": list(self.log_lines) if self.log_enabled else [],
                        },
                    }
                elif action == "logs_config":
                    if "enabled" in req:
                        self.log_enabled = bool(req["enabled"])
                    if "level" in req:
                        self.log_level = str(req["level"])
                    lvl_map = {"error": 1, "warn": 2, "info": 3, "debug": 4, "trace": 5}
                    resp = {
                        "ok": True,
                        "logs": {
                            "enabled": self.log_enabled,
                            "loaded": self.log_enabled,
                            "level": self.log_level,
                            "level_num": lvl_map.get(self.log_level, 3),
                            "console": True,
                            "dir": str(self.sock_path.parent / "logs"),
                            "file": str(self.sock_path.parent / "logs/aieco.log"),
                            "exists": self.log_enabled,
                            "size_bytes": 128 if self.log_enabled else 0,
                            "lines": list(self.log_lines) if self.log_enabled else [],
                        },
                    }
                elif action == "logs_clear":
                    self.log_lines.clear()
                    resp = {"ok": True, "cleared": True}
                elif action == "ocr":
                    imgs = req.get("images") or ([req["image"]] if req.get("image") else [])
                    resp = {
                        "ok": True,
                        "response": {
                            "model": req.get("model", "unlimited_ocr_2"),
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": f"[ocr:{len(imgs)}] {req.get('prompt', '')}",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"completion_tokens": 4},
                        },
                    }
                elif action == "chat":
                    p = req.get("payload") or {}
                    model = p.get("model") or req.get("model") or "primary_chat"
                    raw_content = (p.get("messages") or [{}])[-1].get("content", "")
                    if isinstance(raw_content, list):
                        prompt_txt = " ".join(
                            part.get("text", "") if part.get("type") == "text" else "[image]"
                            for part in raw_content
                        ).strip()
                    else:
                        prompt_txt = raw_content
                    if req.get("stream") or p.get("stream"):
                        c1 = json.dumps({"ok": True, "event": "chunk", "data": {"choices": [{"delta": {"content": f"[{model}] "}}]}})
                        c2 = json.dumps({"ok": True, "event": "chunk", "data": {"choices": [{"delta": {"content": prompt_txt}}]}})
                        c3 = json.dumps({"ok": True, "event": "done"})
                        conn.sendall((c1 + "\n" + c2 + "\n" + c3 + "\n").encode("utf-8"))
                        continue
                    resp = {
                        "ok": True,
                        "response": {
                            "model": model,
                            "aieco_delegation_chain": p.get("allowed_models") or [],
                            "aieco_soul_memories_added": (
                                []
                                if p.get("soul") is False
                                else [{"ts": "2026-12-15T00:00:00Z", "kind": "reflection", "model": model, "note": "Remembered via turn"}]
                            ),
                            "choices": [
                                {
                                    "message": {"role": "assistant", "content": f"[{model}] {prompt_txt}"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"completion_tokens": 5},
                        },
                    }
                elif action == "embed":
                    resp = {
                        "ok": True,
                        "response": {
                            "model": req.get("model", "nomic_embed"),
                            "dimensions": req.get("dimensions", 2),
                            "task_type": req.get("task_type"),
                            "embeddings": [[1.0, 0.0], [0.0, 1.0]],
                        },
                    }
                elif action == "generate_image":
                    refs = req.get("ref_images") or []
                    payload_bytes = b"GEN_PNG_BYTES" if not refs else f"EDITED:{len(refs)}:{refs[0]}".encode("ascii")
                    if "ram_only" in (req.get("prompt") or ""):
                        resp = {
                            "ok": True,
                            "output_path": None,
                            "b64_json": base64.b64encode(payload_bytes).decode("ascii"),
                            "stored_in": "ram",
                            "persisted_to_disk": False,
                            "model_chain": [req.get("model", "qwen_image_edit")],
                        }
                    else:
                        out_file = self.sock_path.parent / "generated.png"
                        out_file.write_bytes(payload_bytes)
                        resp = {
                            "ok": True,
                            "output_path": str(out_file),
                            "model_chain": [req.get("model", "qwen_image_edit")],
                        }
                elif action == "upscale":
                    payload_bytes = b"UP_PNG_BYTES:" + req.get("image", "").encode("ascii")
                    if req.get("tile_size") == 192:
                        resp = {
                            "ok": True,
                            "output_path": None,
                            "b64_json": base64.b64encode(payload_bytes).decode("ascii"),
                            "stored_in": "ram",
                            "persisted_to_disk": False,
                            "input_size": [512, 512],
                            "output_size": [2048, 2048],
                        }
                    else:
                        out_file = self.sock_path.parent / "upscaled.png"
                        out_file.write_bytes(payload_bytes)
                        resp = {
                            "ok": True,
                            "output_path": str(out_file),
                            "input_size": [512, 512],
                            "output_size": [2048, 2048],
                        }
                elif action == "segment":
                    resp = {
                        "ok": True,
                        "response": {
                            "mask_area": 42,
                            "image_b64": req.get("image"),
                            "mask_png_base64": base64.b64encode(b"MASK_PNG").decode("ascii"),
                            "instance_mask_png_base64": base64.b64encode(b"INST_PNG").decode("ascii"),
                            "instance_count": 2,
                            "instances": [{"id": 1, "area_px": 100}, {"id": 2, "area_px": 80}],
                            "embedding": [0.5, 0.5],
                            "cellprob_threshold": req.get("cellprob_threshold"),
                            "flow_threshold": req.get("flow_threshold"),
                            "include_flows": req.get("include_flows", False),
                        },
                    }
                elif action == "features":
                    resp = {
                        "ok": True,
                        "response": {
                            "dim": 768,
                            "image_b64": req.get("image"),
                            "features": [1.0, 0.0],
                            "patch_grid": [16, 16],
                            "patches": [[1.0, 0.0]] if req.get("include_patches") else [],
                            "image_size": req.get("image_size"),
                        },
                    }
                else:
                    resp = {"ok": False, "error": f"unexpected {action}"}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))

    def close(self) -> None:
        self._stop = True
        self._srv.close()
        self._thread.join(timeout=2)


class TestPythonSdk(unittest.TestCase):
    def test_brain_non_api_unix_ipc_and_pinpoint_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            sock_path = home / "data/brain.sock"
            srv = _UnixMockServer(sock_path)
            try:
                brain = Brain(home=home)
                # Verify APIClient was never imported when using Brain
                self.assertNotIn("aiecosystem.api_client", sys.modules)

                self.assertTrue(brain.is_running())
                self.assertEqual(brain.ps()["primary_model"], "primary_chat")

                # Register a new custom model dynamically & configure its hardware params
                custom_gguf = home / "models/my_custom_coder.gguf"
                custom_gguf.write_bytes(b"gguf")
                reg_info = brain.models.register_model(
                    custom_gguf,
                    model_id="my_coder",
                    capabilities=["chat", "coding"],
                    ctx=32768,
                    gpu_layers=14,
                )
                self.assertEqual(reg_info.id, "my_coder")
                self.assertEqual(reg_info.recommended_ctx, 32768)

                # Pin-point per-model hardware parameter control
                handle = brain.model("my_coder", temperature=0.15, top_k=20)
                handle.configure(kv_in_ram=True, kv_cache_type="q8_0")
                updated = brain.models.get("my_coder")
                assert updated is not None
                self.assertTrue(updated.kv_in_ram)
                self.assertEqual(updated.kv_cache_type, "q8_0")

                # Single-model pin-point call with allowed_models + max_hops + sampling
                res = handle.with_params(seed=42, disable_thinking=True).ask(
                    "write rust",
                    top_p=0.9,
                    min_p=0.05,
                    repeat_penalty=1.1,
                    internal_brain=True,
                    allowed_models=["primary_chat"],
                    max_hops=2,
                )
                self.assertIn("[my_coder]", res.text)
                self.assertEqual(res.delegation_chain, ["primary_chat"])
                sent_payload = srv.requests[-1]["payload"]
                self.assertEqual(sent_payload["temperature"], 0.15)
                self.assertEqual(sent_payload["top_k"], 20)
                self.assertEqual(sent_payload["seed"], 42)
                self.assertEqual(sent_payload["max_hops"], 2)
                self.assertEqual(sent_payload["allowed_models"], ["primary_chat"])

                # Multi-model composition (ModelSet): ask_all, chat_coupled, pipeline
                group = brain.use(["primary_chat", "my_coder"])
                all_res = group.ask_all("hello")
                self.assertEqual(set(all_res.keys()), {"primary_chat", "my_coder"})

                coupled = group.chat_coupled("reason", primary="primary_chat", max_hops=3)
                self.assertEqual(coupled.delegation_chain, ["my_coder"])

                pipe_out = group.pipeline(
                    [
                        {"model": "primary_chat", "prompt": "step1"},
                        {"model": "my_coder", "prompt": "step2: {prev}"},
                    ]
                )
                self.assertEqual(len(pipe_out), 2)
                self.assertIn("step1", pipe_out[1].text)

                # Specialized components (Embeddings + ONNX) over Unix IPC
                emb = EmbeddingModel(brain).embed(["a", "b"])
                self.assertEqual(emb.dimensions, 2)
                self.assertAlmostEqual(emb.cosine(0, 1), 0.0)
                seg = OnnxModel(brain, "cpsam_segmentation").segment(b"pngbytes", point=(10, 20))
                self.assertEqual(seg["mask_area"], 42)

                # Config toggle persistence
                brain.config.disable("brain.ocr")
                self.assertFalse(brain.config.get_flag("brain.ocr"))
                brain.config.enable("brain.ocr")
                self.assertTrue(brain.config.get_flag("brain.ocr"))
            finally:
                srv.close()

    def test_explicit_api_client_http_and_sse(self) -> None:
        from aiecosystem import APIClient

        seen_auth: list[str | None] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                return

            def do_GET(self) -> None:
                seen_auth.append(self.headers.get("Authorization"))
                if self.path == "/v1/models/minmap":
                    body = json.dumps(
                        {
                            "minmap_path": "models/hf_minmap.toml",
                            "count": 1,
                            "installed_count": 0,
                            "entries": [{"id": "qwen3_0_6b", "kind": "model", "installed": False}],
                        }
                    ).encode("utf-8")
                else:
                    body = json.dumps({"primary_model": "primary_chat"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                seen_auth.append(self.headers.get("Authorization"))
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/v1/chat/completions" and req.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(
                        b'data: {"choices":[{"delta":{"content":"hi "}}]}\n\n'
                        b'data: {"choices":[{"delta":{"content":"there"}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return
                if self.path == "/v1/chat/completions":
                    body = json.dumps(
                        {
                            "model": req.get("model", "primary_chat"),
                            "aieco_delegation_chain": ["nomic_embed"],
                            "choices": [{"message": {"content": "api_ok"}, "finish_reason": "stop"}],
                        }
                    ).encode("utf-8")
                elif self.path in ("/v1/models/pull", "/v1/models/download"):
                    body = json.dumps(
                        {
                            "ok": True,
                            "result": {
                                "id": req.get("id") or "qwen3_0_6b",
                                "kind": req.get("kind") or "model",
                                "hf_repo": req.get("target"),
                                "file": req.get("file") or "Qwen3-0.6B-Q4_K_M.gguf",
                                "already_present": False,
                                "registered_in_config": True,
                                "capabilities": req.get("capabilities") or ["chat"],
                            },
                        }
                    ).encode("utf-8")
                elif self.path == "/v1/config/reload":
                    body = json.dumps({"reloaded": True}).encode("utf-8")
                else:
                    body = json.dumps({}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            httpd = HTTPServer(("127.0.0.1", 0), Handler)
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                port = httpd.server_address[1]
                client = APIClient(base_url=f"http://127.0.0.1:{port}", token="tok123", home=home)
                self.assertEqual(client.ps()["primary_model"], "primary_chat")
                mm = client.minmap()
                self.assertEqual(mm["entries"][0]["id"], "qwen3_0_6b")
                pulled = client.pull("unsloth/Qwen3-0.6B-GGUF", quant="Q4_K_M")
                self.assertEqual(pulled["hf_repo"], "unsloth/Qwen3-0.6B-GGUF")
                self.assertEqual(client.download("qwen3_0_6b")["id"], "qwen3_0_6b")
                res = client.chat("hi", model="primary_chat", temperature=0.3)
                self.assertEqual(res.text, "api_ok")
                self.assertEqual(res.delegation_chain, ["nomic_embed"])
                streamed = "".join(client.stream("hi"))
                self.assertEqual(streamed, "hi there")
                self.assertTrue(all(a == "Bearer tok123" for a in seen_auth))
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_external_provider_registration_and_secret_isolation(self) -> None:
        from aiecosystem import Brain

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            with Brain(home=home) as brain:
                presets = brain.models.external_presets()
                self.assertIn("nvidia", presets)
                self.assertIn("openrouter", presets)
                self.assertIn("anthropic", presets)
                self.assertIn("google", presets)

                info = brain.models.register_external(
                    "anthropic",
                    "claude-3-7-sonnet-latest",
                    model_id="claude_sonnet",
                    api_key="ant-test-key-xyz",
                    capabilities=["chat", "vision"],
                    recommended_ctx=200000,
                )
                self.assertEqual(info.backend, "external")
                self.assertEqual(info.provider, "anthropic")
                self.assertEqual(info.remote_model, "claude-3-7-sonnet-latest")

                cfg_text = (home / "config/config.json").read_text(encoding="utf-8")
                self.assertNotIn("ant-test-key-xyz", cfg_text)

                secrets_path = home / "config/secrets.json"
                self.assertTrue(secrets_path.is_file())
                self.assertEqual(secrets_path.stat().st_mode & 0o777, 0o600)
                secrets_data = json.loads(secrets_path.read_text(encoding="utf-8"))
                self.assertEqual(secrets_data["secrets"]["provider:anthropic"], "ant-test-key-xyz")

                ext_list = brain.models.list_external()
                self.assertEqual([m.id for m in ext_list], ["claude_sonnet"])

                brain.config.disable("brain.external")
                self.assertFalse(brain.config.get_flag("brain.external"))
                brain.config.enable("brain.external")
                self.assertTrue(brain.config.get_flag("brain.external"))

                brain.models.remove_external("claude_sonnet")
                self.assertEqual(brain.models.list_external(), [])

                # Custom arbitrary external provider (e.g. xAI / Fireworks / vLLM / LiteLLM)
                custom_info = brain.models.register_external(
                    "xai",
                    "grok-3",
                    model_id="xai_grok",
                    base_url="https://api.x.ai/v1",
                    api_key="xai-key-123",
                )
                self.assertEqual(custom_info.provider, "xai")
                self.assertEqual(custom_info.base_url, "https://api.x.ai/v1")

    def test_image_result_passed_directly_between_models_without_save(self) -> None:
        import base64
        from aiecosystem import APIClient

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            sock_path = home / "data/brain.sock"
            srv = _UnixMockServer(sock_path)
            try:
                brain = Brain(home=home)
                image = ImageGenModel(brain, "qwen_image_edit").generate("neon city")
                self.assertIsInstance(image, ImageResult)
                self.assertEqual(bytes(image), b"GEN_PNG_BYTES")

                # Simulate an in-memory-only ImageResult (no file on disk at all)
                mem_only = ImageResult(model="qwen_image_edit", bytes_data=b"MEM_ONLY_PNG")

                upscaled = UpscaleModel(brain).upscale(mem_only)
                self.assertIsInstance(upscaled, UpscaleResult)
                expected_b64 = base64.b64encode(b"MEM_ONLY_PNG").decode("ascii")
                self.assertIn(expected_b64.encode("ascii"), bytes(upscaled))

                ocr_res = OcrModel(brain).read(upscaled, prompt="Extract text")
                self.assertEqual(ocr_res.text, "[unlimited_ocr_2] Extract text [image]")

                chat_res = ChatModel(brain, "primary_chat").ask("Describe this", images=[mem_only])
                self.assertEqual(chat_res.text, "[primary_chat] Describe this [image]")

                seg_res = OnnxModel(brain, "cpsam_segmentation").segment(mem_only)
                self.assertEqual(seg_res["image_b64"], expected_b64)

                feat_res = OnnxModel(brain, "dinov2_features").features(mem_only)
                self.assertEqual(feat_res["image_b64"], expected_b64)

                # ModelSet.pipeline passes ImageResult / UpscaleResult directly across steps
                pool = brain.use(["qwen_image_edit", "ultrasharp_upscale", "unlimited_ocr_2", "primary_chat"])
                pipe = pool.pipeline([
                    {"model": "qwen_image_edit", "prompt": "cyberpunk skyline"},
                    {"model": "ultrasharp_upscale"},
                    {"model": "unlimited_ocr_2", "prompt": "Read signs"},
                    {"model": "primary_chat", "prompt": "Summarize: {prev}"},
                ])
                self.assertIsInstance(pipe[0], ImageResult)
                self.assertIsInstance(pipe[1], UpscaleResult)
                self.assertEqual(pipe[2].text, "[unlimited_ocr_2] Read signs [image]")
                self.assertIn("[unlimited_ocr_2] Read signs [image]", pipe[3].text)

                # ImageGenModel.edit / ref_images passes ImageResult directly for ref image2image
                gen_model = ImageGenModel(brain, "qwen_image_edit")
                edited = gen_model.edit(mem_only, "make it rainy midnight neon")
                self.assertEqual(bytes(edited), f"EDITED:1:{expected_b64}".encode("ascii"))

                init_edited = gen_model.generate(
                    "cyberpunk sunset",
                    init_image=mem_only,
                    strength=0.6,
                )
                self.assertEqual(srv.requests[-1]["init_image"], expected_b64)
                self.assertAlmostEqual(srv.requests[-1]["strength"], 0.6)
                self.assertEqual(bytes(init_edited), b"GEN_PNG_BYTES")

                # Pipeline chaining ImageResult -> ImageGenModel (ref_images=[prev])
                pipe_edit = pool.pipeline([
                    {"model": "qwen_image_edit", "prompt": "daylight city"},
                    {"model": "qwen_image_edit", "prompt": "turn into rainy night"},
                ])
                self.assertTrue(bytes(pipe_edit[1]).startswith(b"EDITED:1:"))

                # Pipeline feeding an ImageResult directly into a vision chat model
                pipe_vision = pool.pipeline([
                    {"model": "qwen_image_edit", "prompt": "mountain"},
                    {"model": "primary_chat", "prompt": "What is in this picture?"},
                ])
                self.assertEqual(pipe_vision[1].text, "[primary_chat] What is in this picture? [image]")
            finally:
                srv.close()

        # Also verify APIClient accepts ImageResult directly without saving to disk
        seen_paths: list[str] = []

        class ApiHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                return

            def do_POST(self) -> None:
                seen_paths.append(self.path)
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/v1/images/generations":
                    refs = req.get("ref_images") or []
                    out_bytes = b"HTTP_GEN_PNG" if not refs else f"HTTP_EDITED:{refs[0]['data']}".encode("ascii")
                    body = json.dumps({
                        "model": "qwen_image_edit",
                        "data": [{"b64_json": base64.b64encode(out_bytes).decode("ascii")}],
                    }).encode("utf-8")
                elif self.path == "/v1/images/upscale":
                    raw_b64 = req["image"]["data"]
                    body = json.dumps({
                        "model": "ultrasharp_upscale",
                        "data": [{"b64_json": raw_b64}],
                        "input_width": 512,
                        "input_height": 512,
                        "output_width": 2048,
                        "output_height": 2048,
                    }).encode("utf-8")
                else:
                    body = json.dumps({
                        "model": "primary_chat",
                        "choices": [{"message": {"content": "http_vision_ok"}, "finish_reason": "stop"}],
                    }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            httpd = HTTPServer(("127.0.0.1", 0), ApiHandler)
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                port = httpd.server_address[1]
                client = APIClient(base_url=f"http://127.0.0.1:{port}", token="tok", home=home)
                img = ImageGenModel(client, "qwen_image_edit").generate("city")
                self.assertIsNone(img.output_path)
                edited_http = ImageGenModel(client, "qwen_image_edit").edit(img, "turn into rainy night")
                expected_http_b64 = base64.b64encode(b"HTTP_GEN_PNG").decode("ascii")
                self.assertEqual(bytes(edited_http), f"HTTP_EDITED:{expected_http_b64}".encode("ascii"))
                up = UpscaleModel(client).upscale(img)
                self.assertEqual(bytes(up), b"HTTP_GEN_PNG")
                vis = ChatModel(client, "primary_chat").ask("Describe", images=[up])
                self.assertEqual(vis.text, "http_vision_ok")
                self.assertEqual(
                    seen_paths,
                    [
                        "/v1/images/generations",
                        "/v1/images/generations",
                        "/v1/images/upscale",
                        "/v1/chat/completions",
                    ],
                )
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_full_model_capabilities_exposed_in_sdk(self) -> None:
        from aiecosystem import FeaturesResult, SegmentResult

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            sock_path = home / "data/brain.sock"
            srv = _UnixMockServer(sock_path)
            try:
                brain = Brain(home=home)
                # 1. Chat: tools, ask_json, reasoning_effort
                chat = ChatModel(brain, "primary_chat")
                jres = chat.ask_json("return json", schema={"name": "out", "schema": {"type": "object"}})
                self.assertEqual(srv.requests[-1]["payload"]["response_format"]["type"], "json_schema")
                self.assertIn("[primary_chat]", jres.text)

                tres = chat.ask(
                    "call tool",
                    tools=[{"type": "function", "function": {"name": "ping"}}],
                    tool_choice="auto",
                    reasoning_effort="low",
                )
                self.assertEqual(srv.requests[-1]["payload"]["tool_choice"], "auto")
                self.assertEqual(srv.requests[-1]["payload"]["reasoning_effort"], "low")
                self.assertEqual(tres.tool_calls, [])

                # 2. OCR: multi-page list of images
                ocr_res = OcrModel(brain).read([b"page1", b"page2"], prompt=None)
                content_parts = srv.requests[-1]["payload"]["messages"][-1]["content"]
                self.assertEqual(sum(1 for p in content_parts if p["type"] == "image_url"), 2)
                self.assertIn("[unlimited_ocr_2]", ocr_res.text)

                # 3. Embeddings: task_type + Matryoshka dimensions
                emb_m = EmbeddingModel(brain)
                q_emb = emb_m.embed_query("search term", dimensions=256)
                self.assertEqual(srv.requests[-1]["task_type"], "search_query")
                self.assertEqual(q_emb.dimensions, 256)
                emb_m.embed_documents(["doc one", "doc two"], dimensions=128)
                self.assertEqual(srv.requests[-1]["task_type"], "search_document")

                # 4. Image generation: default loads zero LoRAs, on-demand loras=[...] loads specified adapters
                gen = ImageGenModel(brain, "qwen_image_edit")
                avail_loras = gen.loras()
                self.assertEqual([row["name"] for row in avail_loras][:1], ["qwen-edit-skin"])
                self.assertFalse(avail_loras[0]["default_loaded"])
                img = gen.generate(
                    "neon bridge",
                    steps=24,
                    cfg_scale=2.5,
                    guidance=4.0,
                    sampling_method="dpm++2m",
                    seed=777,
                    negative_prompt="blurry",
                )
                gen_req = srv.requests[-1]
                self.assertEqual(gen_req["steps"], 24)
                self.assertEqual(gen_req["cfg_scale"], 2.5)
                self.assertEqual(gen_req["guidance"], 4.0)
                self.assertEqual(gen_req["sampling_method"], "dpm++2m")
                self.assertEqual(gen_req["seed"], 777)
                self.assertEqual(gen_req["negative_prompt"], "blurry")
                self.assertNotIn("loras", gen_req)

                edited_lora = gen.edit(
                    img,
                    "enhance skin realism",
                    loras={"qwen-edit-skin": 1.0, "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16": 1.0},
                )
                self.assertIsInstance(edited_lora, ImageResult)
                self.assertEqual(
                    srv.requests[-1]["loras"],
                    ["qwen-edit-skin:1.0", "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16:1.0"],
                )

                inpainted = gen.inpaint(img, b"mask_png", "replace sky", strength=0.85)
                self.assertIn("mask_image", srv.requests[-1])
                self.assertIn("init_image", srv.requests[-1])
                self.assertAlmostEqual(srv.requests[-1]["strength"], 0.85)
                self.assertIsInstance(inpainted, ImageResult)

                # 5. ONNX CPSAM + DINOv2 rich outputs (dict-compatible + typed helpers)
                seg = OnnxModel(brain, "cpsam_segmentation").segment(
                    img,
                    cellprob_threshold=0.6,
                    min_size=25,
                    include_flows=True,
                )
                self.assertIsInstance(seg, SegmentResult)
                self.assertEqual(seg.instance_count, 2)
                self.assertEqual(seg.embedding, [0.5, 0.5])
                self.assertEqual(srv.requests[-1]["cellprob_threshold"], 0.6)
                self.assertTrue(srv.requests[-1]["include_flows"])

                feats = OnnxModel(brain, "dinov2_features").features(
                    img,
                    include_patches=True,
                    image_size=224,
                )
                self.assertIsInstance(feats, FeaturesResult)
                self.assertEqual(feats.patch_grid, (16, 16))
                self.assertEqual(len(feats.patches), 1)
                self.assertAlmostEqual(feats.cosine([1.0, 0.0]), 1.0)
                self.assertEqual(srv.requests[-1]["image_size"], 224)

                # 6. Omitted or empty model_id auto-selects the default model per capability
                default_gen = ImageGenModel(brain)
                self.assertEqual(default_gen.model_id, "qwen_image_edit")
                self.assertEqual(bytes(default_gen.generate("default gen")), b"GEN_PNG_BYTES")

                empty_gen = ImageGenModel(brain, model_id="")
                self.assertEqual(empty_gen.model_id, "qwen_image_edit")
                self.assertEqual(bytes(empty_gen.generate("empty gen")), b"GEN_PNG_BYTES")

                self.assertEqual(OcrModel(brain).model_id, "unlimited_ocr_2")
                self.assertEqual(EmbeddingModel(brain).model_id, "nomic_embed")
                self.assertEqual(ChatModel(brain).model_id, "primary")

                # OnnxModel(brain) with no model_id auto-routes segment vs features
                onnx_default = OnnxModel(brain)
                self.assertEqual(onnx_default.model_id, "")
                self.assertEqual(onnx_default.segment(img).instance_count, 2)
                self.assertEqual(srv.requests[-1].get("model"), None)
                self.assertEqual(onnx_default.features(img).patch_grid, (16, 16))
                self.assertEqual(srv.requests[-1].get("model"), None)
            finally:
                srv.close()

    def test_soul_persona_and_memory_management(self) -> None:
        from aiecosystem import APIClient, SoulMemoryEntry, SoulSnapshot

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            sock_path = home / "data/brain.sock"
            srv = _UnixMockServer(sock_path)
            try:
                brain = Brain(home=home)
                snap = brain.soul.get()
                self.assertIsInstance(snap, SoulSnapshot)
                self.assertTrue(snap.enabled)
                self.assertIn("Unified test identity.", brain.soul.read())

                updated = brain.soul.write("# Custom Soul\nSpeak with calm precision.")
                self.assertIn("calm precision", updated.soul_md)

                entries = brain.soul.remember("Prefer concise Python examples", kind="preference")
                self.assertEqual(len(entries), 1)
                self.assertIsInstance(entries[0], SoulMemoryEntry)
                self.assertEqual(entries[0].kind, "preference")

                res_soul = brain.chat("Hello")
                self.assertEqual(len(res_soul.soul_memories_added), 1)
                self.assertEqual(res_soul.soul_memories_added[0]["note"], "Remembered via turn")

                res_no_soul = brain.chat("Hello quietly", soul=False)
                self.assertFalse(srv.requests[-1]["payload"]["soul"])
                self.assertEqual(res_no_soul.soul_memories_added, [])

                brain.soul.forget_all()
                self.assertEqual(brain.soul.memories(), [])
            finally:
                srv.close()

        soul_state = {"soul_md": "# HTTP Soul", "memories": []}

        class SoulApiHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                return

            def _send(self, payload: dict) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/v1/brain/soul":
                    self._send({
                        "enabled": True,
                        "soul_path": "config/SOUL.md",
                        "memory_path": "data/soul_memory.json",
                        "soul_md": soul_state["soul_md"],
                        "self_state": "- Active Voice: primary_chat",
                        "memories": list(soul_state["memories"]),
                    })

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/v1/brain/soul":
                    soul_state["soul_md"] = req["soul_md"]
                    self._send({
                        "enabled": True,
                        "soul_path": "config/SOUL.md",
                        "memory_path": "data/soul_memory.json",
                        "soul_md": soul_state["soul_md"],
                        "self_state": "- Active Voice: primary_chat",
                        "memories": list(soul_state["memories"]),
                    })
                elif self.path == "/v1/brain/soul/remember":
                    entry = {
                        "ts": "2026-12-15T00:00:00Z",
                        "kind": req.get("kind", "reflection"),
                        "model": req.get("model", "primary_chat"),
                        "note": req["note"],
                    }
                    soul_state["memories"].append(entry)
                    self._send({"added": True, "entry": entry, "memories": list(soul_state["memories"])})

            def do_DELETE(self) -> None:
                if self.path == "/v1/brain/soul/memory":
                    soul_state["memories"].clear()
                    self._send({"cleared": True, "memories": []})

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            httpd = HTTPServer(("127.0.0.1", 0), SoulApiHandler)
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                port = httpd.server_address[1]
                client = APIClient(base_url=f"http://127.0.0.1:{port}", token="tok", home=home)
                self.assertEqual(client.soul.read(), "# HTTP Soul")
                client.soul.write("# HTTP Updated Soul")
                self.assertEqual(client.soul.read(), "# HTTP Updated Soul")
                mems = client.soul.remember("Remember over HTTP", kind="fact")
                self.assertEqual(len(mems), 1)
                self.assertEqual(mems[0].kind, "fact")
                client.soul.forget_all()
                self.assertEqual(client.soul.memories(), [])
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_five_level_log_system_and_readable_flow_logs(self) -> None:
        from aiecosystem import APIClient, LogSnapshot

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            sock_path = home / "data/brain.sock"
            srv = _UnixMockServer(sock_path)
            try:
                brain = Brain(home=home)
                snap = brain.logs.get()
                self.assertIsInstance(snap, LogSnapshot)
                self.assertTrue(snap.enabled)
                self.assertTrue(snap.loaded)
                self.assertEqual(snap.level_num, 3)
                self.assertTrue(any("primary_chat -> qwen_image_edit" in l for l in brain.logs.tail()))

                lvl5 = brain.logs.set_level(5)
                self.assertEqual(lvl5.level, "trace")
                self.assertEqual(lvl5.level_num, 5)

                disabled = brain.logs.disable()
                self.assertFalse(disabled.enabled)
                self.assertFalse(disabled.loaded)
                self.assertEqual(disabled.lines, [])

                reenabled = brain.logs.enable(level="debug")
                self.assertTrue(reenabled.enabled)
                self.assertEqual(reenabled.level, "debug")
                self.assertEqual(reenabled.level_num, 4)

                brain.logs.clear()
                self.assertEqual(brain.logs.tail(), [])

                # Config flag helpers also handle log.enabled
                brain.config.disable("log.enabled")
                self.assertFalse(brain.config.get_flag("log.enabled"))
                brain.config.enable("log.enabled")
                self.assertTrue(brain.config.get_flag("log.enabled"))
            finally:
                srv.close()

        log_state = {"enabled": True, "level": "info", "lines": ["2026-12-15 [INFO ] flow | REQ#0001 request -> primary"]}

        class LogApiHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                return

            def _send(self, payload: dict) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.startswith("/v1/logs"):
                    lvl_map = {"error": 1, "warn": 2, "info": 3, "debug": 4, "trace": 5}
                    self._send({
                        "enabled": log_state["enabled"],
                        "loaded": log_state["enabled"],
                        "level": log_state["level"],
                        "level_num": lvl_map.get(log_state["level"], 3),
                        "console": True,
                        "dir": "data/logs",
                        "file": "data/logs/aieco.log",
                        "exists": True,
                        "size_bytes": 64,
                        "lines": list(log_state["lines"]) if log_state["enabled"] else [],
                    })

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/v1/logs/config":
                    if "enabled" in req:
                        log_state["enabled"] = bool(req["enabled"])
                    if "level" in req:
                        log_state["level"] = str(req["level"])
                    lvl_map = {"error": 1, "warn": 2, "info": 3, "debug": 4, "trace": 5}
                    self._send({
                        "enabled": log_state["enabled"],
                        "loaded": log_state["enabled"],
                        "level": log_state["level"],
                        "level_num": lvl_map.get(log_state["level"], 3),
                        "console": True,
                        "dir": "data/logs",
                        "file": "data/logs/aieco.log",
                        "exists": True,
                        "size_bytes": 64,
                        "lines": list(log_state["lines"]) if log_state["enabled"] else [],
                    })

            def do_DELETE(self) -> None:
                if self.path == "/v1/logs":
                    log_state["lines"].clear()
                    self._send({"cleared": True})

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            httpd = HTTPServer(("127.0.0.1", 0), LogApiHandler)
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                port = httpd.server_address[1]
                client = APIClient(base_url=f"http://127.0.0.1:{port}", token="tok", home=home)
                snap = client.logs.set_level(4)
                self.assertEqual(snap.level, "debug")
                self.assertEqual(snap.level_num, 4)
                self.assertFalse(client.logs.disable().loaded)
                client.logs.clear()
                self.assertEqual(client.logs.tail(), [])
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_hermes_fullbrain_plugin_uses_unix_ipc_without_api(self) -> None:
        integrations_root = Path(__file__).resolve().parents[2] / "integrations" / "hermes-fullbrain"
        sys.path.insert(0, str(integrations_root))
        try:
            import client as fb_client  # type: ignore[import-not-found]
        finally:
            sys.path.pop(0)

        self.assertEqual(fb_client.normalize_fullbrain_model("fullbrain/qwen3_vl_4b_primary"), "qwen3_vl_4b_primary")
        self.assertEqual(fb_client.normalize_fullbrain_model("FullBrain"), "primary")

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            sock_path = home / "data/brain.sock"
            srv = _UnixMockServer(sock_path)
            try:
                client = fb_client.FullBrainClient(home=home)
                self.assertEqual(client.base_url, "unix://aieco-brain")
                self.assertTrue(client.HERMES_SKIP_TRANSPORT_WRAP)

                models = fb_client.list_local_brain_models(home)
                self.assertIn("primary_chat", models)

                comp = client.chat.completions.create(
                    model="fullbrain/primary_chat",
                    messages=[
                        {"role": "system", "content": "Be brief"},
                        {"role": "user", "content": "ping fullbrain", "timestamp": 123},
                    ],
                    max_completion_tokens=64,
                )
                self.assertEqual(comp.choices[0].message.content, "[primary_chat] ping fullbrain")
                self.assertEqual(srv.requests[-1]["action"], "chat")
                self.assertEqual(srv.requests[-1]["payload"]["max_tokens"], 64)
                self.assertNotIn("timestamp", srv.requests[-1]["payload"]["messages"][-1])

                with client.chat.completions.create(
                    model="primary_chat",
                    messages=[{"role": "user", "content": "stream test"}],
                    stream=True,
                ) as stream_resp:
                    chunks = list(stream_resp)
                self.assertEqual(chunks[0].choices[0].delta.content, "[primary_chat] stream test")
                self.assertEqual(chunks[-1].choices[0].finish_reason, "stop")
            finally:
                srv.close()

    def test_ram_only_media_returns_bytes_without_disk_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            srv = _UnixMockServer(home / "data/brain.sock")
            try:
                brain = Brain(home=home)
                self.assertFalse(brain.config.get_flag("storage.save_media_to_disk"))

                gen = brain.generate_image("ram_only cyberpunk")
                self.assertIsNone(gen.output_path)
                self.assertEqual(gen.to_bytes(), b"GEN_PNG_BYTES")
                self.assertFalse((home / "data/generated").exists())

                up = brain.upscale(gen, tile_size=192)
                self.assertIsNone(up.output_path)
                self.assertTrue(up.to_bytes().startswith(b"UP_PNG_BYTES:"))
                self.assertFalse((home / "data/upscaled").exists())

                # Toggle config flag explicitly when user opts into disk persistence.
                brain.config.enable("storage.save_media_to_disk")
                self.assertTrue(brain.config.get_flag("storage.save_media_to_disk"))
            finally:
                srv.close()

    def test_tight_cross_model_ram_handoffs_streaming_and_companion_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            # Add companion qwen25_vl_7b_encoder + unlimited_ocr_2 to manifest for full-ecosystem coverage check.
            manifest_path = home / "models/manifest.toml"
            manifest_path.write_text(
                manifest_path.read_text(encoding="utf-8")
                + """
[[models]]
id = "qwen25_vl_7b_encoder"
backend = "stable_diffusion"
path = "models/t5xxl.safetensors"
capabilities = ["text_encoder"]

[[models]]
id = "ocr_reader"
backend = "llama_ocr2"
path = "models/ocr.gguf"
capabilities = ["ocr", "vision"]
""",
                encoding="utf-8",
            )
            (home / "models/t5xxl.safetensors").write_bytes(b"T5")
            (home / "models/ocr.gguf").write_bytes(b"OCR")

            srv = _UnixMockServer(home / "data/brain.sock")
            try:
                brain = Brain(home=home)

                # Native Unix IPC streaming matches APIClient.stream
                chunks = list(brain.stream("hello stream", model="primary_chat"))
                self.assertEqual("".join(chunks), "[primary_chat] hello stream")

                # Companion text_encoder gives an explicit actionable error if run directly
                with self.assertRaises(AIEcosystemError):
                    brain.model("qwen25_vl_7b_encoder").run("test")

                # Dedicated IPC 'ocr' action + Brain.ocr() chat route + Embedding cosine matrix
                img = brain.generate_image("ram_only portrait", scheduler="karras", vae_tiling=True)
                ocr_res = brain.ocr(img, model="ocr_reader")
                self.assertEqual(ocr_res.text, "[ocr_reader] Extract all text accurately as markdown. [image]")
                direct_ocr = brain.transport.request("ocr", {"image": "AA==", "model": "ocr_reader", "prompt": "read"})
                self.assertEqual(direct_ocr["response"]["choices"][0]["message"]["content"], "[ocr:1] read")

                emb = brain.model("nomic_embed").embed(["a", "b"])
                self.assertEqual(len(emb.cosine_matrix()), 2)

                # Tight SegmentResult -> FLUX.1-Kontext-dev inpaint + control handoff purely in RAM
                seg = brain.segment(img, point=(0.5, 0.5), flow_threshold=0.4)
                mask_img = seg.mask_image()
                self.assertGreater(len(mask_img.to_bytes()), 0)
                inpainted = ImageGenModel(backend=brain, model_id="qwen_image_edit").inpaint(img, seg, "replace background")
                self.assertEqual(inpainted.to_bytes(), b"GEN_PNG_BYTES")
                ctrl = ImageGenModel(backend=brain, model_id="qwen_image_edit").control(seg, "edge guided", control_type="canny")
                self.assertEqual(ctrl.to_bytes(), b"GEN_PNG_BYTES")

                # Full ModelSet multi-model pipeline: ImageGen -> Segment -> Inpaint(RAM mask + init)
                mset = brain.use(["qwen_image_edit", "cpsam_segmentation"])
                chain_out = mset.pipeline(
                    [
                        {"model": "qwen_image_edit", "prompt": "ram_only base scene"},
                        {"model": "cpsam_segmentation"},
                        {"model": "qwen_image_edit", "prompt": "ram_only filled region"},
                    ]
                )
                self.assertEqual(len(chain_out), 3)
                self.assertTrue(any("mask_image" in r and "init_image" in r for r in srv.requests if r.get("action") == "generate_image"))

                # Minimal HF map + runtime pull/download on Brain IPC + HF owner/repo LoRA forwarding
                mm = brain.minmap()
                self.assertEqual(mm["count"], 2)
                pulled_alias = brain.pull("qwen3_0_6b")
                self.assertEqual(pulled_alias["id"], "qwen3_0_6b")
                pulled_custom = brain.download("owner/custom-gguf", id="custom_gguf", quant="Q4_K_M")
                self.assertEqual(pulled_custom["id"], "custom_gguf")
                hf_lora_gen = ImageGenModel(backend=brain, model_id="qwen_image_edit").edit(
                    img,
                    "subtle lighting boost",
                    loras=["tlennon-ie/qwen-edit-skin:0.8"],
                )
                self.assertTrue(hf_lora_gen.to_bytes().startswith(b"EDITED:1:"))
                self.assertEqual(srv.requests[-1]["loras"], ["tlennon-ie/qwen-edit-skin:0.8"])
            finally:
                srv.close()

    def test_typed_catalog_and_dynamic_suggestions(self) -> None:
        from aiecosystem import (
            APIClient,
            Brain,
            Capabilities,
            LogLevels,
            LoRAs,
            Minmap,
            Models,
            Providers,
            Schedulers,
            SoulKinds,
            TaskTypes,
            discover_catalog,
        )

        # Static StrEnum autocomplete constants equal raw strings and pass JSON serialization
        self.assertEqual(Models.QWEN3_VL_4B_PRIMARY, "qwen3_vl_4b_primary")
        self.assertEqual(str(Models.QWEN_IMAGE_EDIT), "qwen_image_edit")
        self.assertTrue(isinstance(Models.QWEN3_VL_4B_PRIMARY, str))
        self.assertEqual(LoRAs.QWEN_EDIT_SKIN.with_weight(0.8), "qwen-edit-skin:0.8")
        self.assertEqual(Minmap.QWEN3_0_6B, "qwen3_0_6b")
        self.assertEqual(Capabilities.IMAGE_GENERATION, "image_generation")
        self.assertEqual(Providers.NVIDIA, "nvidia")
        self.assertEqual(LogLevels.DEBUG, "debug")
        self.assertEqual(TaskTypes.SEARCH_QUERY, "search_query")
        self.assertEqual(Schedulers.KARRAS, "karras")
        self.assertEqual(SoulKinds.PREFERENCE, "preference")
        self.assertIn("qwen-edit-skin", LoRAs.suggest("skin"))

        # Dynamic live catalog merges built-in constants + newly imported models/LoRAs/providers
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _make_fake_home(home)
            lora_dir = home / "models/utils/image_gen/loras"
            lora_dir.mkdir(parents=True, exist_ok=True)
            (lora_dir / "custom_imported_lora.safetensors").write_bytes(b"LORA")
            custom_gguf = home / "models/custom_pull.gguf"
            custom_gguf.write_bytes(b"GGUF")
            cfg = json.loads((home / "config/config.json").read_text(encoding="utf-8"))
            cfg["models"] = {
                "my_pulled_model": {
                    "enabled": True,
                    "backend": "llama",
                    "path": "models/custom_pull.gguf",
                    "capabilities": ["chat", "custom_cap"],
                    "lora_dir": "models/utils/image_gen/loras",
                }
            }
            cfg["external_providers"] = {"my_custom_hub": {"kind": "custom_openai"}}
            (home / "config/config.json").write_text(json.dumps(cfg), encoding="utf-8")

            cat = discover_catalog(home)
            self.assertEqual(cat.models.MY_PULLED_MODEL, "my_pulled_model")
            self.assertIn("MY_PULLED_MODEL", dir(cat.models))
            self.assertIn("custom_imported_lora", cat.loras)
            self.assertEqual(cat.loras.CUSTOM_IMPORTED_LORA, "custom_imported_lora")
            self.assertIn("custom_cap", cat.capabilities)
            self.assertIn("my_custom_hub", cat.providers)
            self.assertEqual(cat.suggest("models", "my_pulled"), {"models": ["my_pulled_model"]})

            brain = Brain(home=home)
            self.assertIn("my_pulled_model", brain.models.suggest("my_pulled"))
            self.assertIn("custom_imported_lora", brain.suggest("loras", "custom")["loras"])
            client = APIClient(home=home, token="tok")
            self.assertIn("my_pulled_model", client.suggest("models", "my_pulled")["models"])

            # Verify LoRA safetensors architecture filtering & sharing in Python suggestions
            import struct
            qwen_lora = lora_dir / "real_qwen_lora.safetensors"
            qwen_hdr = json.dumps({
                "diffusion_model.transformer_blocks.0.attn.add_k_proj.lora_A.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 8]}
            }).encode("utf-8")
            qwen_lora.write_bytes(struct.pack("<Q", len(qwen_hdr)) + qwen_hdr + b"\x00" * 16)

            flux_lora = lora_dir / "incompatible_flux_lora.safetensors"
            flux_hdr = json.dumps({
                "lora_unet_double_blocks_0_img_attn.lora_down.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [0, 8]}
            }).encode("utf-8")
            flux_lora.write_bytes(struct.pack("<Q", len(flux_hdr)) + flux_hdr + b"\x00" * 16)

            cfg2 = json.loads((home / "config/config.json").read_text(encoding="utf-8"))
            cfg2["models"]["qwen_image_edit_alt"] = {
                "enabled": True,
                "backend": "stable_diffusion",
                "architecture": "qwen_image",
                "path": "models/custom_pull.gguf",
                "capabilities": ["image_generation"],
            }
            (home / "config/config.json").write_text(json.dumps(cfg2), encoding="utf-8")

            cat2 = discover_catalog(home)
            qwen_usable = cat2.loras_for("qwen_image_edit").values()
            alt_usable = cat2.loras_for("qwen_image_edit_alt").values()
            self.assertIn("real_qwen_lora", qwen_usable)
            self.assertIn("real_qwen_lora", alt_usable)
            self.assertNotIn("incompatible_flux_lora", qwen_usable)
            self.assertIn("real_qwen_lora", cat2.shared_loras().values())
            self.assertIn("real_qwen_lora", Brain(home=home).suggest("loras", model="qwen_image_edit")["loras"])
            self.assertNotIn("incompatible_flux_lora", Brain(home=home).suggest("loras", model="qwen_image_edit")["loras"])


if __name__ == "__main__":
    unittest.main()

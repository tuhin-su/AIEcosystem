from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from aiecosystem import (
    Brain,
    BrainConfigManager,
    ChatModel,
    EmbeddingModel,
    ModelSet,
    OnnxModel,
    UpscaleModel,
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
                elif action == "reload":
                    resp = {"ok": True, "brain": {"enabled": True}}
                elif action == "chat":
                    p = req.get("payload") or {}
                    model = p.get("model") or req.get("model") or "primary_chat"
                    prompt_txt = (p.get("messages") or [{}])[-1].get("content", "")
                    resp = {
                        "ok": True,
                        "response": {
                            "model": model,
                            "aieco_delegation_chain": p.get("allowed_models") or [],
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
                            "dimensions": 2,
                            "embeddings": [[1.0, 0.0], [0.0, 1.0]],
                        },
                    }
                elif action == "segment":
                    resp = {"ok": True, "response": {"mask_area": 42}}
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


if __name__ == "__main__":
    unittest.main()

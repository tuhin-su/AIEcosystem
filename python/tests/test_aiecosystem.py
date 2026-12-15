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
id = "flux_3_klein"
backend = "stable_diffusion"
path = "models/primary.gguf"
capabilities = ["image_generation"]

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
                    raw_content = (p.get("messages") or [{}])[-1].get("content", "")
                    if isinstance(raw_content, list):
                        prompt_txt = " ".join(
                            part.get("text", "") if part.get("type") == "text" else "[image]"
                            for part in raw_content
                        ).strip()
                    else:
                        prompt_txt = raw_content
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
                elif action == "generate_image":
                    out_file = self.sock_path.parent / "generated.png"
                    refs = req.get("ref_images") or []
                    payload_bytes = b"GEN_PNG_BYTES" if not refs else f"EDITED:{len(refs)}:{refs[0]}".encode("ascii")
                    out_file.write_bytes(payload_bytes)
                    resp = {
                        "ok": True,
                        "output_path": str(out_file),
                        "model_chain": [req.get("model", "flux_3_klein")],
                    }
                elif action == "upscale":
                    out_file = self.sock_path.parent / "upscaled.png"
                    out_file.write_bytes(b"UP_PNG_BYTES:" + req.get("image", "").encode("ascii"))
                    resp = {
                        "ok": True,
                        "output_path": str(out_file),
                        "input_size": [512, 512],
                        "output_size": [2048, 2048],
                    }
                elif action == "segment":
                    resp = {"ok": True, "response": {"mask_area": 42, "image_b64": req.get("image")}}
                elif action == "features":
                    resp = {"ok": True, "response": {"dim": 768, "image_b64": req.get("image")}}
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
                image = ImageGenModel(brain, "flux_3_klein").generate("neon city")
                self.assertIsInstance(image, ImageResult)
                self.assertEqual(bytes(image), b"GEN_PNG_BYTES")

                # Simulate an in-memory-only ImageResult (no file on disk at all)
                mem_only = ImageResult(model="flux_3_klein", bytes_data=b"MEM_ONLY_PNG")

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
                pool = brain.use(["flux_3_klein", "ultrasharp_upscale", "unlimited_ocr_2", "primary_chat"])
                pipe = pool.pipeline([
                    {"model": "flux_3_klein", "prompt": "cyberpunk skyline"},
                    {"model": "ultrasharp_upscale"},
                    {"model": "unlimited_ocr_2", "prompt": "Read signs"},
                    {"model": "primary_chat", "prompt": "Summarize: {prev}"},
                ])
                self.assertIsInstance(pipe[0], ImageResult)
                self.assertIsInstance(pipe[1], UpscaleResult)
                self.assertEqual(pipe[2].text, "[unlimited_ocr_2] Read signs [image]")
                self.assertIn("[unlimited_ocr_2] Read signs [image]", pipe[3].text)

                # ImageGenModel.edit / ref_images passes ImageResult directly for ref image2image
                gen_model = ImageGenModel(brain, "flux_3_klein")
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
                    {"model": "flux_3_klein", "prompt": "daylight city"},
                    {"model": "flux_3_klein", "prompt": "turn into rainy night"},
                ])
                self.assertTrue(bytes(pipe_edit[1]).startswith(b"EDITED:1:"))

                # Pipeline feeding an ImageResult directly into a vision chat model
                pipe_vision = pool.pipeline([
                    {"model": "flux_3_klein", "prompt": "mountain"},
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
                        "model": "flux_3_klein",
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
                img = ImageGenModel(client, "flux_3_klein").generate("city")
                self.assertIsNone(img.output_path)
                edited_http = ImageGenModel(client, "flux_3_klein").edit(img, "turn into rainy night")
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


if __name__ == "__main__":
    unittest.main()

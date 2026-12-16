"""Direct non-API Unix domain socket (data/brain.sock) transport for aieco-brain."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Iterator

from .types import AIEcosystemError, DebugEvent


def resolve_engine_home(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env_home = os.environ.get("AIECO_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    cwd = Path.cwd()
    if (cwd / "models/manifest.toml").is_file():
        return cwd
    pkg_repo = Path(__file__).resolve().parent.parent.parent
    if (pkg_repo / "models/manifest.toml").is_file():
        return pkg_repo
    opt = Path("/opt/aiecosystem")
    if (opt / "models/manifest.toml").is_file():
        return opt
    return cwd


class UnixBrainTransport:
    """Pure local AF_UNIX IPC client talking directly to aieco-brain (zero HTTP/API)."""

    def __init__(
        self,
        home: str | Path | None = None,
        config_path: str | Path | None = None,
        sock_path: str | Path | None = None,
        auto_start: bool = False,
        timeout: float = 600.0,
    ) -> None:
        self.home = resolve_engine_home(home)
        if config_path is not None:
            cp = Path(config_path)
            self.config_path = cp if cp.is_absolute() else (self.home / cp)
        else:
            self.config_path = self.home / "config/config.json"
        if sock_path is not None:
            sp = Path(sock_path)
            self.sock_path = sp if sp.is_absolute() else (self.home / sp)
        else:
            data_dir = self._read_data_dir()
            self.sock_path = data_dir / "brain.sock"
        self.timeout = timeout
        self._proc: subprocess.Popen[bytes] | None = None
        if auto_start:
            self.ensure_running()

    def _read_data_dir(self) -> Path:
        if self.config_path.is_file():
            try:
                cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
                raw = cfg.get("data_dir", "data")
                p = Path(raw)
                return p if p.is_absolute() else (self.home / p)
            except Exception:
                pass
        return self.home / "data"

    def is_running(self) -> bool:
        if not self.sock_path.exists():
            return False
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(1.0)
                s.connect(str(self.sock_path))
            return True
        except OSError:
            return False

    def _find_brain_binary(self) -> list[str]:
        candidates = [
            self.home / "target/release/aieco-brain",
            self.home / "target/debug/aieco-brain",
            Path("/opt/aiecosystem/target/release/aieco-brain"),
        ]
        for c in candidates:
            if c.is_file() and os.access(c, os.X_OK):
                return [str(c)]
        which_brain = shutil.which("aieco-brain")
        if which_brain:
            return [which_brain]
        raise AIEcosystemError(
            "Could not find 'aieco-brain' binary. Build with 'cargo build --release --bins' or start aieco-brain manually."
        )

    def ensure_running(self, startup_timeout: float = 15.0) -> None:
        if self.is_running():
            return
        cmd = [
            *self._find_brain_binary(),
            "--home",
            str(self.home),
            "--config",
            str(self.config_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise AIEcosystemError(
                    f"aieco-brain exited during startup (code {self._proc.returncode})"
                )
            if self.is_running():
                return
            time.sleep(0.08)
        raise AIEcosystemError(f"Timed out waiting for Unix socket {self.sock_path}")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=3)
        self._proc = None

    def request(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = dict(payload or {})
        body["action"] = action
        raw_line = (json.dumps(body) + "\n").encode("utf-8")
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(self.timeout)
                sock.connect(str(self.sock_path))
                sock.sendall(raw_line)
                buf = bytearray()
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if b"\n" in chunk:
                        break
        except OSError as exc:
            raise AIEcosystemError(
                f"Cannot connect to Brain Unix socket at {self.sock_path}: {exc}. "
                "Start 'aieco-brain' or pass Brain(auto_start=True)."
            ) from exc

        line = bytes(buf).split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
        if not line:
            raise AIEcosystemError(f"Empty response from {self.sock_path} for action '{action}'")
        resp = json.loads(line)
        if not resp.get("ok", False):
            raise AIEcosystemError(f"Brain IPC '{action}' failed: {resp.get('error', resp)}")
        return resp

    def stream_request(self, action: str, payload: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        body = dict(payload or {})
        body["action"] = action
        raw_line = (json.dumps(body) + "\n").encode("utf-8")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout)
            sock.connect(str(self.sock_path))
            sock.sendall(raw_line)
            f = sock.makefile("r", encoding="utf-8", errors="replace")
            for line in f:
                line = line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                if not msg.get("ok", True):
                    raise AIEcosystemError(f"Brain IPC stream '{action}' failed: {msg.get('error', msg)}")
                if msg.get("event") == "done":
                    break
                yield msg

    def stream_events(self, action: str = "debug_stream") -> Iterator[DebugEvent]:
        raw_line = (json.dumps({"action": action}) + "\n").encode("utf-8")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(None)
            sock.connect(str(self.sock_path))
            sock.sendall(raw_line)
            f = sock.makefile("r", encoding="utf-8", errors="replace")
            for line in f:
                line = line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                ev_type = msg.get("event", "trace")
                data = msg.get("data") or {}
                yield DebugEvent(
                    ts=str(data.get("ts", "")),
                    kind=str(data.get("kind", ev_type.upper())),
                    model=data.get("model"),
                    detail=str(data.get("detail", "")),
                    event_type=ev_type,
                    raw=msg,
                )

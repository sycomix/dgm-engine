"""
Tensor-Engine HTTP Server Wrapper

Manages the lifecycle of a Tensor-Engine ``engine`` binary subprocess that
exposes an OpenAI-compatible ``/v1/chat/completions`` endpoint for parallel
inference.

Usage::

    from server.engine_server import EngineServer

    server = EngineServer()
    server.start(port=8000, model_registry_path="models/")
    server.wait_ready()          # blocks until /health returns 200
    result = server.infer("hello world", model="mymodel")
    server.stop()
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import Request, urlopen
from urllib.error import URLError


class EngineServer:
    """Lifecycle manager for the Tensor-Engine HTTP inference binary."""

    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None
        self._host: str = "127.0.0.1"
        self._port: int = 8000

    # ── lifecycle ──────────────────────────────────────────────────────────

    def start(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        model_registry_path: Optional[str] = None,
        max_concurrent: int = 4,
        timeout_seconds: int = 60,
        log_file: Optional[str] = None,
    ) -> None:
        """Launch the ``engine`` binary as a background subprocess.

        Args:
            host: Listening address.
            port: Listening port.
            model_registry_path: Directory containing HuggingFace-style
                model directories (config.json + tokenizer.json + weights).
            max_concurrent: Max concurrent inference requests.
            timeout_seconds: Request timeout.
            log_file: Optional file for engine stdout/stderr (default: discard).
        """
        if self._proc and self._proc.poll() is None:
            raise RuntimeError(f"Server already running (pid={self._proc.pid})")

        engine_bin = self._find_engine_binary()
        cmd = [
            str(engine_bin),
            "--host", host,
            "--port", str(port),
        ]
        if model_registry_path:
            cmd.extend(["--model-registry", str(model_registry_path)])
        cmd.extend(["--max-concurrent", str(max_concurrent)])
        cmd.extend(["--timeout", str(timeout_seconds)])

        self._host = host
        self._port = port

        log_fh = open(log_file, "w") if log_file else subprocess.DEVNULL
        self._proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=log_fh,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        print(f"[engine_server] launched engine (pid={self._proc.pid}) at {host}:{port}")

    def wait_ready(self, timeout: float = 30.0, poll_interval: float = 0.3) -> bool:
        """Block until the server's ``/health`` endpoint returns 200.

        Returns True if ready, False on timeout.
        """
        deadline = time.monotonic() + timeout
        url = f"http://{self._host}:{self._port}/health"
        while time.monotonic() < deadline:
            if self._proc and self._proc.poll() is not None:
                print("[engine_server] engine process exited early")
                return False
            try:
                req = Request(url, method="GET")
                with urlopen(req, timeout=2) as resp:
                    if resp.status == 200:
                        print(f"[engine_server] ready at {self._host}:{self._port}")
                        return True
            except (URLError, OSError):
                pass
            time.sleep(poll_interval)
        print("[engine_server] timeout waiting for health")
        return False

    def stop(self, timeout: float = 5.0) -> None:
        """Terminate the engine subprocess gracefully, then force-kill if needed."""
        if not self._proc:
            return
        if self._proc.poll() is not None:
            self._proc = None
            return
        self._proc.terminate()
        try:
            self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(timeout=3)
        print(f"[engine_server] stopped (pid={self._proc.pid})")
        self._proc = None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self._port}"

    # ── inference ──────────────────────────────────────────────────────────

    def infer(
        self,
        prompt: str,
        model: str = "default",
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
    ) -> str:
        """Send a ``/v1/chat/completions`` request and return the generated text.

        Raises ``ConnectionError`` if the server is unreachable.
        """
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        data = json.dumps(payload).encode("utf-8")
        req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choices = body.get("choices", [])
                if choices:
                    msg = choices[0].get("message", {})
                    return msg.get("content", "") if isinstance(msg, dict) else str(msg)
                return ""
        except (URLError, OSError) as e:
            raise ConnectionError(f"engine server request failed: {e}") from e

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "default",
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> str:
        """Send a multi-message chat completion request."""
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        data = json.dumps(payload).encode("utf-8")
        req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choices = body.get("choices", [])
                if choices:
                    msg = choices[0].get("message", {})
                    return msg.get("content", "") if isinstance(msg, dict) else str(msg)
                return ""
        except (URLError, OSError) as e:
            raise ConnectionError(f"engine server request failed: {e}") from e

    # ── internals ──────────────────────────────────────────────────────────

    @staticmethod
    def _find_engine_binary() -> Path:
        """Locate the compiled engine binary."""
        # Check common cargo build output locations.
        candidates = [
            Path(__file__).resolve().parent.parent / "rust" / "target" / "release" / "engine",
            Path(__file__).resolve().parent.parent / "rust" / "target" / "release" / "engine.exe",
            Path(__file__).resolve().parent.parent / "target" / "release" / "engine",
        ]
        for p in candidates:
            if p.exists():
                return p
        raise FileNotFoundError(
            "engine binary not found. Build with: cd rust && cargo build --release --bin engine"
        )

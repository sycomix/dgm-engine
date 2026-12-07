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
from urllib.error import HTTPError, URLError


class EngineServerError(RuntimeError):
    """The engine server returned an error response.

    ``status`` is the HTTP status code and ``body`` is the parsed JSON body
    (or the raw text when the body was not JSON), so callers can show the
    server's own error message instead of a bare "request failed".
    """

    def __init__(self, message: str, status: Optional[int] = None, body: Any = None):
        super().__init__(message)
        self.status = status
        self.body = body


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
        allow_public_bind: bool = False,
    ) -> None:
        """Launch the ``engine`` binary as a background subprocess.

        Args:
            host: Listening address. Defaults to loopback; the engine binary
                refuses any other address unless ``allow_public_bind`` is set,
                because the server has no authentication.
            port: Listening port.
            model_registry_path: Directory containing HuggingFace-style
                model directories (config.json + tokenizer.json + weights).
                DGM's own ``p0..pN`` checkpoints are NOT registry-loadable;
                see README.md ("Tensor-Engine HTTP server").
            max_concurrent: Max concurrent inference requests.
            timeout_seconds: Request timeout.
            log_file: Optional file for engine stdout/stderr (default: discard).
            allow_public_bind: Acknowledge network exposure for a non-loopback
                ``host`` (passed through to the engine as --allow-public-bind).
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
        if allow_public_bind:
            cmd.append("--allow-public-bind")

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

        Raises ``EngineServerError`` (with ``status``/``body``) on an HTTP
        error response, or ``ConnectionError`` if the server is unreachable.
        """
        return self.chat(
            [{"role": "user", "content": prompt}],
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = "default",
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: Optional[float] = None,
    ) -> str:
        """Send a multi-message chat completion request."""
        url = f"{self.base_url}/v1/chat/completions"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if top_p is not None:
            payload["top_p"] = top_p
        return self._post_chat(url, payload)

    def list_models(self) -> List[Dict[str, Any]]:
        """Return the OpenAI-style model list from ``GET /v1/models``.

        Raises ``EngineServerError`` on an HTTP error response.
        """
        url = f"{self.base_url}/v1/models"
        try:
            with urlopen(Request(url, method="GET"), timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except HTTPError as e:
            raise self._http_error(e) from e
        except (URLError, OSError) as e:
            raise ConnectionError(f"engine server request failed: {e}") from e
        return body.get("data", [])

    # ── internals ──────────────────────────────────────────────────────────

    def _post_chat(self, url: str, payload: Dict[str, Any]) -> str:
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
        except HTTPError as e:
            raise self._http_error(e) from e
        except (URLError, OSError) as e:
            raise ConnectionError(f"engine server request failed: {e}") from e

    @staticmethod
    def _http_error(error: HTTPError) -> EngineServerError:
        """Turn an HTTPError into an EngineServerError carrying the body."""
        try:
            raw = error.read().decode("utf-8", errors="replace")
        except OSError:
            raw = ""
        try:
            body: Any = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            body = raw or None
        message = f"engine server returned HTTP {error.code}"
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                message = f"{message}: {err['message']}"
            elif isinstance(err, str):
                message = f"{message}: {err}"
        elif isinstance(body, str) and body:
            message = f"{message}: {body}"
        return EngineServerError(message, status=error.code, body=body)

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

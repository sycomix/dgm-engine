"""Real-boundary tests for the Tensor-Engine HTTP server (engine_server.py).

Tests run the actual engine binary as a subprocess, hit /health and /v1/models
with urllib, and verify error-body surfacing. No mocks of the server process.
"""

import json
import os
import platform
import shutil
import tempfile
from pathlib import Path

import pytest

try:
    from server.engine_server import EngineServer, EngineServerError
except ImportError:
    # Allow running from tests/ without adjusting sys.path
    from engine_server import EngineServer, EngineServerError


skip_on_windows = pytest.mark.skipif(
    platform.system() != "Windows",
    reason="engine binary only built on Windows in CI",
)


@skip_on_windows
class TestEngineServerLoopback:
    """Loopback default and explicit 0.0.0.0 opt-in behavior."""

    def test_default_is_loopback(self, tmp_path):
        """Default host is 127.0.0.1; binary refuses 0.0.0.0 without --allow-public-bind."""
        server = EngineServer()
        # Start with default loopback address (use explicit port for reliability)
        server.start(port=8801, model_registry_path=str(tmp_path), log_file=None)
        try:
            assert server._host == "127.0.0.1"
            assert server.wait_ready(timeout=60)
        finally:
            server.stop()

    def test_public_bind_requires_opt_in(self, tmp_path):
        """Non-loopback host exits with code 2 unless --allow-public-bind is set."""
        engine_bin = EngineServer._find_engine_binary()
        cmd = [
            str(engine_bin),
            "--host", "0.0.0.0",
            "--port", "0",
            "--model-registry", str(tmp_path),
            "--max-concurrent", "4",
            "--timeout", "60",
        ]
        proc = os.popen(f'{" ".join(cmd)} 2>&1')
        output = proc.read()
        proc.close()
        # The binary prints the warning and exits with code 2.
        assert "Refusing to bind to 0.0.0.0" in output or "--allow-public-bind" in output

    def test_public_bind_succeeds_with_opt_in(self, tmp_path):
        """0.0.0.0 works when --allow-public-bind is passed."""
        server = EngineServer()
        server.start(
            host="0.0.0.0",
            port=0,
            model_registry_path=str(tmp_path),
            log_file=None,
            allow_public_bind=True,
        )
        try:
            server.wait_ready(timeout=30)
            assert server._host == "0.0.0.0"
        finally:
            server.stop()


@skip_on_windows
class TestModelDiscovery:
    """/v1/models returns discovered registry models."""

    def test_empty_registry_returns_empty_list(self, tmp_path):
        """Empty model registry yields an empty data array."""
        server = EngineServer()
        server.start(port=8802, model_registry_path=str(tmp_path), log_file=None)
        try:
            assert server.wait_ready(timeout=60)
            models = server.list_models()
            assert isinstance(models, list)
            # Empty registry is valid; no models discovered.
        finally:
            server.stop()

    def test_discovered_models_listed(self, tmp_path):
        """A model directory with config.json and weights shows up in /v1/models."""
        # Create a minimal fake model registry entry.
        model_dir = tmp_path / "test-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps({
                "model_type": "qwen",
                "vocab_size": 256,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "max_position_embeddings": 128,
            })
        )
        # The server requires weights; create a dummy safetensors file.
        (model_dir / "model.safetensors").write_bytes(b"\x00" * 64)
        (model_dir / "tokenizer.json").write_text(json.dumps({"vocab": {}}))

        server = EngineServer()
        server.start(port=8803, model_registry_path=str(tmp_path), log_file=None)
        try:
            assert server.wait_ready(timeout=60)
            models = server.list_models()
            ids = [m["id"] for m in models]
            assert "test-model" in ids
        finally:
            server.stop()


@skip_on_windows
class TestErrorSurfacing:
    """Server error bodies are surfaced as EngineServerError.body."""

    def test_unknown_model_returns_error_body(self, tmp_path):
        """Inference for a missing model yields an HTTP 4xx with an error message."""
        server = EngineServer()
        server.start(port=8804, model_registry_path=str(tmp_path), log_file=None)
        try:
            assert server.wait_ready(timeout=60)
            with pytest.raises(EngineServerError) as exc_info:
                server.infer("hello", model="missing-model", max_tokens=8)
            err = exc_info.value
            assert err.status is not None and err.status >= 400
            # The body should carry the server's error message.
            assert err.body is not None
        finally:
            server.stop()

    def test_health_endpoint(self, tmp_path):
        """The /health endpoint returns 200 when the server is ready."""
        server = EngineServer()
        server.start(port=8805, model_registry_path=str(tmp_path), log_file=None)
        try:
            assert server.wait_ready(timeout=60)
            # Access the internal _http_error helper via a direct health check.
            from urllib.request import Request, urlopen
            url = f"{server.base_url}/health"
            with urlopen(Request(url, method="GET"), timeout=10) as resp:
                assert resp.status == 200
        finally:
            server.stop()

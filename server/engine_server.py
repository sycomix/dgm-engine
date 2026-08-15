"""
Server wrapper to launch Tensor-Engine HTTP endpoint.

Provides a Python interface to start/stop the Tensor-Engine
HTTP server for parallel agent evaluation.
"""

import asyncio
import json
import requests
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass


@dataclass
class ServerStatus:
    """Status of the Tensor-Engine HTTP server."""
    running: bool
    url: str
    uptime_seconds: float = 0.0
    active_connections: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "url": self.url,
            "uptime_seconds": self.uptime_seconds,
            "active_connections": self.active_connections,
        }


class TensorEngineServer:
    """Manages the Tensor-Engine HTTP server lifecycle."""
    
    def __init__(self, host: str = "127.0.0.1", port: int = 8000):
        self.host = host
        self.port = port
        self.url = f"http://{host}:{port}"
        self._start_time = None
        self._process = None
    
    def start(self, config_path: Optional[str] = None) -> bool:
        """Start the Tensor-Engine HTTP server.
        
        Args:
            config_path: Path to server configuration file
            
        Returns:
            True if server started successfully
        """
        try:
            # Try to start via cargo build/run
            import subprocess
            import threading
            
            cmd = [
                "cargo", "build", "--release",
                "--features", "server",
                "--manifest-path", str(Path(__file__).parent.parent / "rust" / "Cargo.toml"),
            ]
            
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            
            # Wait for server to be ready
            if self._wait_for_ready(timeout=30):
                self._start_time = time.time()
                return True
            
            return False
        
        except Exception as e:
            print(f"Failed to start Tensor-Engine server: {e}")
            return False
    
    def stop(self) -> bool:
        """Stop the Tensor-Engine HTTP server."""
        try:
            if self._process:
                self._process.terminate()
                self._process.wait(timeout=5)
                self._process = None
            
            self._start_time = None
            return True
        
        except Exception as e:
            print(f"Failed to stop Tensor-Engine server: {e}")
            return False
    
    def _wait_for_ready(self, timeout: int = 30) -> bool:
        """Wait for the server to become ready."""
        start = time.time()
        while time.time() - start < timeout:
            try:
                response = requests.get(f"{self.url}/health", timeout=1)
                if response.status_code == 200:
                    return True
            except requests.exceptions.ConnectionError:
                pass
            
            time.sleep(0.5)
        
        return False
    
    def status(self) -> ServerStatus:
        """Get the current server status."""
        running = self._start_time is not None
        
        uptime = 0.0
        if running and self._start_time:
            uptime = time.time() - self._start_time
        
        return ServerStatus(
            running=running,
            url=self.url,
            uptime_seconds=uptime,
        )
    
    def chat_completions(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        """Send a chat completion request to the server.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            **kwargs: Additional parameters (max_tokens, temperature, etc.)
            
        Returns:
            Response dict from the server
        """
        payload = {
            "model": "dgm-agent",
            "messages": messages,
            **kwargs,
        }
        
        try:
            response = requests.post(
                f"{self.url}/v1/chat/completions",
                json=payload,
                timeout=60,
            )
            response.raise_for_status()
            return response.json()
        
        except Exception as e:
            return {
                "error": str(e),
                "status_code": 500,
            }


def launch_server(host: str = "127.0.0.1", port: int = 8000) -> TensorEngineServer:
    """Convenience function to launch a Tensor-Engine server."""
    server = TensorEngineServer(host=host, port=port)
    
    if server.start():
        print(f"Tensor-Engine server started at {server.url}")
    else:
        print(f"Failed to start Tensor-Engine server at {server.url}")
    
    return server


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Launch Tensor-Engine HTTP server")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    
    args = parser.parse_args()
    
    server = launch_server(host=args.host, port=args.port)
    
    print(f"Server running at {server.url}")
    print("Press Ctrl+C to stop")
    
    try:
        while True:
            status = server.status()
            print(f"[{status.uptime_seconds:.0f}s] Status: {'running' if status.running else 'stopped'}")
            time.sleep(5)
    
    except KeyboardInterrupt:
        print("\nStopping server...")
        server.stop()
        print("Server stopped.")

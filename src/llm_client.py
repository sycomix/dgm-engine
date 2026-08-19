"""OpenAI-compatible LLM client for external code generation.

Talks to any OpenAI-compatible API (GlitchLabs, OpenAI, vLLM, Ollama, etc.)
Used as a bootstrap: the external LLM generates code improvements until the
internal model is competent enough to take over.

The self-deprecation mechanism tracks internal model competence via
perplexity scoring and gradually phases out external calls.
"""
import json
import time
import math
import requests
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class LLMResponse:
    """Response from an LLM API call."""
    content: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    error: Optional[str] = None


@dataclass
class DeprecationState:
    """Tracks when the internal model is good enough to replace the external LLM."""
    internal_scores: List[float] = field(default_factory=list)
    external_scores: List[float] = field(default_factory=list)
    total_external_calls: int = 0
    total_internal_calls: int = 0
    deprecation_threshold: float = 0.85  # internal must reach this fraction of external quality
    min_samples: int = 10  # minimum comparisons before deprecation kicks in
    external_budget: int = 100  # max total external calls before forced cutoff
    _deprecation_active: bool = False

    def record_comparison(self, internal_score: float, external_score: float):
        self.internal_scores.append(internal_score)
        self.external_scores.append(external_score)
        self._check_deprecation()

    def _check_deprecation(self):
        if len(self.internal_scores) < self.min_samples:
            return
        if self.total_external_calls >= self.external_budget:
            self._deprecation_active = True
            return
        recent_n = min(20, len(self.internal_scores))
        int_avg = sum(self.internal_scores[-recent_n:]) / recent_n
        ext_avg = sum(self.external_scores[-recent_n:]) / max(1, sum(1 for _ in self.external_scores[-recent_n:]))
        if ext_avg > 0 and int_avg / ext_avg >= self.deprecation_threshold:
            self._deprecation_active = True

    @property
    def should_deprecate(self) -> bool:
        return self._deprecation_active

    @property
    def internal_competence(self) -> float:
        if not self.internal_scores:
            return 0.0
        return sum(self.internal_scores[-10:]) / min(10, len(self.internal_scores))

    @property
    def external_competence(self) -> float:
        if not self.external_scores:
            return 0.0
        return sum(self.external_scores[-10:]) / min(10, len(self.external_scores))

    @property
    def competence_ratio(self) -> float:
        ext = self.external_competence
        if ext <= 0:
            return 1.0
        return self.internal_competence / ext


class ExternalLLMClient:
    """OpenAI-compatible client for external LLM code generation."""

    def __init__(
        self,
        api_url: str = "https://api.glitchlabs.net/v1/chat/completions",
        api_key: str = "",
        model: str = "cryptonaut/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive:IQ3_M",
        max_tokens: int = 4096,
        temperature: float = 0.7,
        timeout: int = 120,
        extra_body: Optional[Dict[str, Any]] = None,
    ):
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.deprecation = DeprecationState()
        self._call_log: List[Dict[str, Any]] = []
        self.extra_body = extra_body or {}

    def generate_code(
        self,
        current_code: str,
        task_description: str,
        failed_tasks: List[str] = None,
        context: str = "",
    ) -> LLMResponse:
        """Ask the external LLM to generate an improved version of the agent code."""
        failed_section = ""
        if failed_tasks:
            failed_section = f"\nFailed tasks: {', '.join(failed_tasks)}"

        system_prompt = (
            "You are a Python code improvement engine. "
            "You receive the current source code of a self-improving agent and must produce "
            "an improved version. Output ONLY valid Python code, nothing else. "
            "Do not include markdown, explanations, or code fences. "
            "The code must define a class named Agent with methods for self-improvement."
        )

        user_prompt = f"""Current agent code:
```python
{current_code}
```

Task: Improve this agent to better handle: {task_description}
{failed_section}

Requirements:
1. Keep the class named Agent
2. All methods must return dicts with at least a 'status' key
3. Add or improve methods that help with: {', '.join(failed_tasks or ['general improvement'])}
4. Output ONLY the Python class, no markdown, no explanation

Improved code:"""

        t0 = time.time()
        try:
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "top_p": 0.95,
            }
            if self.extra_body:
                payload.update(self.extra_body)

            resp = requests.post(
                self.api_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            elapsed = (time.time() - t0) * 1000

            choice = data.get("choices", [{}])[0]
            content = choice.get("message", {}).get("content", "")
            reasoning = choice.get("message", {}).get("reasoning_content", "")
            usage = data.get("usage", {})

            # Thinking models put output in reasoning_content when content is empty
            if not content.strip() and reasoning.strip():
                content = reasoning

            result = LLMResponse(
                content=content.strip(),
                model=self.model,
                tokens_in=usage.get("prompt_tokens", 0),
                tokens_out=usage.get("completion_tokens", 0),
                latency_ms=elapsed,
            )

            self.deprecation.total_external_calls += 1
            self._call_log.append({
                "timestamp": time.time(),
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "latency_ms": result.latency_ms,
            })

            return result

        except Exception as e:
            elapsed = (time.time() - t0) * 1000
            return LLMResponse(
                content="",
                model=self.model,
                latency_ms=elapsed,
                error=str(e),
            )

    def extract_python_class(self, raw_response: str) -> Optional[str]:
        """Extract a valid Python class from the LLM response."""
        text = raw_response.strip()

        # Strip markdown fences
        if text.startswith("```"):
            lines = text.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines)

        # Try to find a class definition
        if "class " in text:
            # Find the start of the class
            idx = text.index("class ")
            text = text[idx:]

        # Validate it's Python
        try:
            compile(text, "<llm>", "exec")
            return text
        except SyntaxError:
            # Try wrapping in a class if it's just methods
            if "def " in text:
                wrapped = f"class Agent:\n{text}"
                try:
                    compile(wrapped, "<llm>", "exec")
                    return wrapped
                except SyntaxError:
                    pass

        return None

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_calls": self.deprecation.total_external_calls,
            "total_tokens_in": sum(c["tokens_in"] for c in self._call_log),
            "total_tokens_out": sum(c["tokens_out"] for c in self._call_log),
            "avg_latency_ms": (
                sum(c["latency_ms"] for c in self._call_log) / max(1, len(self._call_log))
            ),
            "deprecation": {
                "should_deprecate": self.deprecation.should_deprecate,
                "competence_ratio": self.deprecation.competence_ratio,
                "internal_competence": self.deprecation.internal_competence,
                "external_competence": self.deprecation.external_competence,
                "external_calls_remaining": max(
                    0, self.deprecation.external_budget - self.deprecation.total_external_calls
                ),
            },
        }

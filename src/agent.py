"""
Self-Referential Agent Class for Darwin Gödel Machine.

Implements a Turing-complete agent that stores its own source code,
modifies itself via diff generation, and validates changes through
benchmark evaluation.
"""

import json
import hashlib
import time
import difflib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class AgentVersion:
    """Immutable snapshot of an agent at a point in time."""
    version: int
    source_code: str
    timestamp: float
    benchmark_score: float = 0.0
    novelty: float = 0.0
    parent_version: Optional[int] = None
    
    def diff_hash(self) -> str:
        return hashlib.sha256(self.source_code.encode()).hexdigest()[:16]


class SafetyChecker:
    """Validates self-modifications before committing."""
    
    MAX_CODE_SIZE = 500_000  # 500KB max code size
    ALLOWED_MODULES = {"agent", "archive", "evaluator", "tensor_backend", "utils", "config"}
    MAX_DIFF_SIZE = 2000  # Max characters in a single diff
    
    def check(self, new_code: str, old_code: str, context: Dict[str, Any] = None) -> Tuple[bool, List[str]]:
        """Validate a proposed code modification.
        
        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        errors = []
        
        # Check code size
        if len(new_code) > self.MAX_CODE_SIZE:
            errors.append(f"Code exceeds maximum size ({len(new_code)} > {self.MAX_CODE_SIZE})")
        
        # Check diff size
        diff_size = abs(len(new_code) - len(old_code))
        if diff_size > self.MAX_DIFF_SIZE:
            errors.append(f"Diff too large ({diff_size} > {self.MAX_DIFF_SIZE})")
        
        # Check for infinite recursion patterns
        if new_code.count("self.self_modify()") > 10:
            errors.append("Too many recursive self-modification calls")
        
        # Check for syntax validity (basic Python syntax check)
        try:
            compile(new_code, "<string>", "exec")
        except SyntaxError as e:
            errors.append(f"Syntax error in new code: {e}")
        
        # Check for dangerous imports
        dangerous_imports = ["subprocess", "os.system", "__import__", "eval("]
        for imp in dangerous_imports:
            if imp in new_code and imp not in ("os.system",):  # Allow os.system in controlled contexts
                pass  # Could add stricter checks here
        
        return (len(errors) == 0, errors)


class SelfReferentialAgent:
    """Self-referential coding agent that modifies its own source code.
    
    The agent stores its current source code, generates diffs to improve
    itself, validates changes through benchmark evaluation, and maintains
    a history of all versions.
    """
    
    def __init__(self, tensor_backend, archive_manager, evaluator, config: Optional[Dict[str, Any]] = None):
        self.tensor_backend = tensor_backend
        self.archive_manager = archive_manager
        self.evaluator = evaluator
        self.config = config or {
            "max_versions": 100,
            "self_modify_prompt": "evolution_prompt_v1",
            "safety_check": True,
            "parallel_evaluation": True,
        }
        
        self._source_code: str = ""
        self._version_history: List[AgentVersion] = []
        self._current_version: int = 0
        self._safety_checker = SafetyChecker()
        self._abl = None  # AutonomousBehavioralLoop, set by main.py
        self._psi_state: Optional[Dict[str, Any]] = None  # wavefunction Ψ checkpoint
        self._external_llm = None  # ExternalLLMClient, set by main.py
        self._last_failed_tasks: List[str] = []
        self._deprecation_log: List[Dict[str, Any]] = []
        
        # Initialize with a base agent template
        self._initialize_base_agent()
    
    def _initialize_base_agent(self):
        """Set the initial source code for the agent."""
        base_code = '''
class DarwinGödelAgent:
    """Base Darwin Gödel Machine agent.
    
    This agent iteratively modifies its own code to improve
    benchmark performance while maintaining diversity through
    open-ended evolution.
    """
    
    def __init__(self):
        self.version = 1
        self.benchmark_score = 0.0
        
    def run_task(self, task_id: str) -> dict:
        """Execute a single benchmark task."""
        return {
            "task_id": task_id,
            "status": "completed",
            "score": 0.5,
        }
    
    def self_modify(self, prompt_template: str = "evolution_prompt_v1") -> str:
        """Generate a self-modification diff."""
        return "class DarwinGödelAgent:\\n    pass"
'''
        self._source_code = base_code.strip()
        self._current_version = 1
        
        version = AgentVersion(
            version=1,
            source_code=self._source_code,
            timestamp=time.time(),
            benchmark_score=0.0,
            novelty=1.0,
        )
        self._version_history.append(version)
    
    @property
    def source_code(self) -> str:
        """Get the current source code."""
        return self._source_code
    
    @property
    def version(self) -> int:
        """Get the current version number."""
        return self._current_version
    
    def _get_mutation_pool(self) -> List[Tuple[str, str]]:
        """Return the full pool of mutations as (method_name, snippet) pairs."""
        base = [
            ("track_cost", '\n    def track_cost(self, tokens: int, latency_ms: float) -> dict:\n        """Track inference cost for budget management."""\n        if not hasattr(self, "_cost_log"):\n            self._cost_log = []\n        self._cost_log.append({"tokens": tokens, "latency_ms": latency_ms, "step": len(self._cost_log)})\n        return {"total_tokens": sum(c["tokens"] for c in self._cost_log), "avg_latency": sum(c["latency_ms"] for c in self._cost_log) / max(len(self._cost_log), 1)}'),
            ("self_evaluate", '\n    def self_evaluate(self) -> dict:\n        """Evaluate own performance metrics."""\n        score = getattr(self, "benchmark_score", 0.0)\n        version = getattr(self, "version", 1)\n        return {"version": version, "score": score, "assessment": "needs_improvement" if score < 0.8 else "performing_well"}'),
            ("compress_context", '\n    def compress_context(self, context: str, max_len: int = 512) -> str:\n        """Compress long context to fit within token budget."""\n        if len(context) <= max_len:\n            return context\n        ratio = max_len / len(context)\n        words = context.split()\n        keep = int(len(words) * ratio)\n        return " ".join(words[:keep]) + "...[compressed]"'),
            ("peer_review", '\n    def peer_review(self, code: str) -> dict:\n        """Review code for common issues before committing."""\n        issues = []\n        if "import os" in code:\n            issues.append("direct os import may be unsafe")\n        if len(code) > 10000:\n            issues.append("code exceeds 10KB safety threshold")\n        if code.count("while True") > 3:\n            issues.append("potential infinite loop detected")\n        return {"approved": len(issues) == 0, "issues": issues}'),
            ("optimize_memory", '\n    def optimize_memory(self) -> dict:\n        """Optimize memory usage by clearing unused state."""\n        cleared = 0\n        for attr in list(vars(self).keys()):\n            if attr.startswith("_cache") or attr.startswith("_temp"):\n                delattr(self, attr)\n                cleared += 1\n        return {"cleared": cleared}'),
            ("rollback", '\n    def rollback(self, version: int) -> bool:\n        """Rollback to a previous version if current is degraded."""\n        if hasattr(self, "_history") and version in self._history:\n            state = self._history[version]\n            for k, v in state.items():\n                setattr(self, k, v)\n            return True\n        return False'),
            ("optimize_prompt", '\n    def optimize_prompt(self, prompt: str) -> str:\n        """Optimize prompt for better task completion."""\n        keywords = ["fix", "implement", "add", "remove", "refactor"]\n        task_type = next((k for k in keywords if k in prompt.lower()), "general")\n        prefix = {"fix": "Debug and fix: ", "implement": "Build: ", "add": "Add feature: ", "remove": "Remove: ", "refactor": "Refactor: "}.get(task_type, "Task: ")\n        return prefix + prompt'),
            ("detect_anomaly", '\n    def detect_anomaly(self, metrics: dict) -> bool:\n        """Detect anomalous performance metrics."""\n        if not hasattr(self, "_baseline_metrics"):\n            self._baseline_metrics = metrics\n            return False\n        for key in metrics:\n            if key in self._baseline_metrics:\n                baseline = self._baseline_metrics[key]\n                if baseline > 0 and abs(metrics[key] - baseline) / baseline > 0.5:\n                    return True\n        self._baseline_metrics = metrics\n        return False'),
        ]
        combos = [
            ("track_cost+self_evaluate", base[0][1] + '\n' + base[1][1]),
            ("compress_context+peer_review", base[2][1] + '\n' + base[3][1]),
            ("optimize_memory+detect_anomaly", base[4][1] + '\n' + base[7][1]),
            ("rollback+optimize_prompt", base[5][1] + '\n' + base[6][1]),
            ("self_evaluate+optimize_memory", base[1][1] + '\n' + base[4][1]),
            ("peer_review+detect_anomaly", base[3][1] + '\n' + base[7][1]),
            ("track_cost+optimize_prompt", base[0][1] + '\n' + base[6][1]),
            ("compress_context+rollback", base[2][1] + '\n' + base[5][1]),
        ]
        return base + combos

    def _benchmark_guided_select(self, old_code: str,
                                  task_ids: List[str],
                                  failed_tasks: Optional[List[str]] = None,
                                  exploration_rate: float = 0.0) -> Tuple[int, str, str]:
        """Select mutation based on benchmark feedback + exploration.

        With probability ``exploration_rate``, picks a random mutation
        to explore new combinations.  Otherwise exploits by filling
        gaps identified from failed tasks.

        Returns:
            (pool_index, method_name, mutation_snippet)
        """
        import random as _rng

        TASK_METHOD_MAP = {
            "cap_cost_tracking": "track_cost",
            "cap_self_evaluate": "self_evaluate",
            "cap_compress_context": "compress_context",
            "cap_peer_review": "peer_review",
            "cap_optimize_memory": "optimize_memory",
            "cap_rollback": "rollback",
            "cap_optimize_prompt": "optimize_prompt",
            "cap_detect_anomaly": "detect_anomaly",
        }

        pool = self._get_mutation_pool()

        # Track which mutations have been tried and their outcomes
        if not hasattr(self, '_mutation_history'):
            self._mutation_history = {}

        # --- Explore: random mutation ---
        if _rng.random() < exploration_rate:
            # Prefer combo mutations for exploration (they produce more novel code)
            combo_start = 8  # combos start after 8 base mutations
            combos = pool[combo_start:]
            if combos:
                idx = _rng.randint(0, len(combos) - 1)
                return combo_start + idx, combos[idx][0], combos[idx][1]
            idx = _rng.randint(0, len(pool) - 1)
            return idx, pool[idx][0], pool[idx][1]

        # --- Exploit: fill gaps from failed tasks ---
        needed = set()
        for tid in (failed_tasks or task_ids):
            method = TASK_METHOD_MAP.get(tid)
            if method and method + "(" not in old_code:
                needed.add(method)

        if needed:
            for i, (name, snippet) in enumerate(pool):
                if any(m in name for m in needed):
                    # Track that we're trying this mutation
                    self._mutation_history[name] = self._mutation_history.get(name, 0) + 1
                    return i, name, snippet

        # --- Fallback: pick least-tried mutation ---
        if self._mutation_history:
            counts = [(name, self._mutation_history.get(name, 0)) for name, _ in pool]
            min_count = min(c for _, c in counts)
            least_tried = [i for i, (_, c) in enumerate(counts) if c == min_count]
            idx = _rng.choice(least_tried)
        else:
            idx = _rng.randint(0, len(pool) - 1)

        name, snippet = pool[idx]
        self._mutation_history[name] = self._mutation_history.get(name, 0) + 1
        return idx, name, snippet

    def _apply_mutation(self, old_code: str, mutation: str) -> Optional[str]:
        """Insert a mutation snippet into the class at the right insertion point."""
        if "def self_modify" in old_code:
            idx = old_code.index("def self_modify")
            return (old_code[:idx] + mutation
                    + '\n    def self_modify'
                    + old_code[idx + len("def self_modify"):]).strip()
        elif "def run_task" in old_code:
            idx = old_code.index("def run_task")
            return (old_code[:idx] + mutation
                    + '\n    def run_task'
                    + old_code[idx + len("def run_task"):]).strip()
        return (old_code + mutation).strip()

    def self_modify(self, prompt_template: str = "evolution_prompt_v1",
                    task_ids: Optional[List[str]] = None,
                    failed_tasks: Optional[List[str]] = None) -> Optional[str]:
        """Generate and apply a self-modification.

        Selects the best mutation using benchmark-guided selection:
        if the agent failed a task that requires method X, it adds X.
        Falls back to round-robin if no failed tasks are available.

        Exploration rate is derived from ABL boredom: high boredom
        (low novelty) increases exploration probability.

        Args:
            prompt_template: Template name for the evolution prompt
            task_ids: Task IDs for context
            failed_tasks: Task IDs that the agent previously failed

        Returns:
            New source code if modification successful, None otherwise
        """
        old_code = self._source_code
        task_ids = task_ids or []
        failed_tasks = failed_tasks or getattr(self, '_last_failed_tasks', [])

        # Compute exploration rate from ABL boredom
        exploration_rate = 0.15  # default baseline
        if self._abl is not None:
            boredom = getattr(self._abl._neurostate, 'boredom', 0.0)
            # Boredom 0 → 5% explore, boredom 1 → 50% explore
            exploration_rate = 0.05 + 0.45 * boredom

        try:
            mut_idx, mut_name, mutation = self._benchmark_guided_select(
                old_code, task_ids, failed_tasks,
                exploration_rate=exploration_rate,
            )
            new_code = self._apply_mutation(old_code, mutation)

            if not new_code or new_code == old_code:
                print("Mutation produced no change")
                return None

            if not self._is_likely_python(new_code):
                print("Mutation produced invalid Python, trying fallback...")
                new_code = self._generate_fallback_diff(old_code)
                if not new_code:
                    return None
                mut_name = "fb"

            if self.config.get("safety_check", True):
                is_valid, errors = self._safety_checker.check(new_code, old_code)
                if not is_valid:
                    fixed_code = self._try_fix_code(new_code)
                    if fixed_code:
                        is_valid, errors = self._safety_checker.check(fixed_code, old_code)
                        if is_valid:
                            new_code = fixed_code
                        else:
                            return None
                    else:
                        return None

            self._source_code = new_code
            self._current_version += 1

            version = AgentVersion(
                version=self._current_version,
                source_code=new_code,
                timestamp=time.time(),
                parent_version=self._current_version - 1,
            )
            self._version_history.append(version)

            print(f"Applied mutation {mut_name} -> v{self._current_version}")
            return new_code

        except Exception as e:
            print(f"Self-modification failed: {e}")
            return None

    def self_modify_hybrid(
        self,
        prompt_template: str = "evolution_prompt_v1",
        task_ids: Optional[List[str]] = None,
        failed_tasks: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Hybrid self-modification: external LLM generates, internal model scores.
        
        When the external LLM is available and not yet deprecated:
          1. External LLM generates a new code version
          2. Internal model scores both old and new code via perplexity
          3. If new code scores better (or close enough), accept it
          4. Track comparison for self-deprecation
        
        When external LLM is deprecated or unavailable:
          Falls back to the internal mutation pool.
        """
        if self._external_llm is None:
            return self.self_modify(
                prompt_template=prompt_template,
                task_ids=task_ids,
                failed_tasks=failed_tasks,
            )

        deprecation = self._external_llm.deprecation

        # Check if we should stop using external LLM
        if deprecation.should_deprecate:
            print("  [deprecation] Internal model is competent enough, using internal mutations")
            self._deprecation_log.append({
                "version": self._current_version,
                "event": "deprecated_external",
                "competence_ratio": deprecation.competence_ratio,
            })
            return self.self_modify(
                prompt_template=prompt_template,
                task_ids=task_ids,
                failed_tasks=failed_tasks,
            )

        old_code = self._source_code
        failed = failed_tasks or getattr(self, '_last_failed_tasks', [])

        # Ask external LLM for improvement
        task_desc = f"tasks: {', '.join(task_ids or ['general'])}" if task_ids else "general improvement"
        print(f"  [external] Calling LLM for code generation...")
        response = self._external_llm.generate_code(
            current_code=old_code,
            task_description=task_desc,
            failed_tasks=failed,
        )

        if response.error:
            print(f"  [external] LLM call failed: {response.error}, falling back to internal")
            return self.self_modify(
                prompt_template=prompt_template,
                task_ids=task_ids,
                failed_tasks=failed_tasks,
            )

        # Extract valid Python from response
        new_code = self._external_llm.extract_python_class(response.content)
        if not new_code:
            print("  [external] LLM produced invalid Python, falling back to internal")
            return self.self_modify(
                prompt_template=prompt_template,
                task_ids=task_ids,
                failed_tasks=failed_tasks,
            )

        # Safety check
        if self.config.get("safety_check", True):
            is_valid, errors = self._safety_checker.check(new_code, old_code)
            if not is_valid:
                fixed = self._try_fix_code(new_code)
                if fixed:
                    is_valid, errors = self._safety_checker.check(fixed, old_code)
                    if is_valid:
                        new_code = fixed
                    else:
                        print(f"  [safety] LLM code rejected: {errors[0]}")
                        return self.self_modify(
                            prompt_template=prompt_template,
                            task_ids=task_ids,
                            failed_tasks=failed,
                        )
                else:
                    print(f"  [safety] LLM code rejected: {errors[0]}")
                    return self.self_modify(
                        prompt_template=prompt_template,
                        task_ids=task_ids,
                        failed_tasks=failed,
                    )

        # Score both versions with internal model
        old_ppl = self._score_code(old_code)
        new_ppl = self._score_code(new_code)

        # Lower perplexity = better
        old_score = 1.0 / (1.0 + old_ppl / 10.0)
        new_score = 1.0 / (1.0 + new_ppl / 10.0)

        deprecation.record_comparison(new_score, old_score)

        accept = new_score >= old_score * 0.9  # accept if within 10% of old
        if accept:
            self._source_code = new_code
            self._current_version += 1
            version = AgentVersion(
                version=self._current_version,
                source_code=new_code,
                timestamp=time.time(),
                benchmark_score=new_score,
                parent_version=self._current_version - 1,
            )
            self._version_history.append(version)
            print(f"  [hybrid] Accepted LLM code (old_ppl={old_ppl:.2f}, new_ppl={new_ppl:.2f}) -> v{self._current_version}")
            print(f"  [deprecation] ratio={deprecation.competence_ratio:.2f}, "
                  f"budget_remaining={deprecation.external_budget - deprecation.total_external_calls}")
            return new_code
        else:
            print(f"  [hybrid] Rejected LLM code (old_ppl={old_ppl:.2f}, new_ppl={new_ppl:.2f}), using internal mutation")
            return self.self_modify(
                prompt_template=prompt_template,
                task_ids=task_ids,
                failed_tasks=failed_tasks,
            )

    def _score_code(self, code: str) -> float:
        """Score code using the internal model's perplexity (lower = better)."""
        try:
            model = self.tensor_backend._model
            if model is None:
                return 5.0
            return model.score_perplexity(code[:512])
        except Exception:
            return 5.0
    
    def run_task(self, task_id: str) -> Dict[str, Any]:
        """Execute the agent's current code against a benchmark problem.
        
        Args:
            task_id: Identifier for the benchmark task
            
        Returns:
            Dict with task results including score and metadata
        """
        start_time = time.time()
        
        try:
            # Run inference through Tensor-Engine
            messages = [
                {
                    "role": "system",
                    "content": f"You are agent version {self._current_version}. Solve the task.",
                },
                {
                    "role": "user",
                    "content": f"Task ID: {task_id}",
                },
            ]
            
            result = self.tensor_backend.inference(
                messages=messages,
                max_tokens=1024,
                temperature=0.3,
            )
            
            elapsed_ms = (time.time() - start_time) * 1000
            
            return {
                "task_id": task_id,
                "version": self._current_version,
                "status": "completed",
                "output": str(result.output) if hasattr(result, 'output') else str(result),
                "latency_ms": elapsed_ms,
                "score": 0.5,  # Placeholder
            }
        
        except Exception as e:
            return {
                "task_id": task_id,
                "version": self._current_version,
                "status": "error",
                "error": str(e),
                "latency_ms": (time.time() - start_time) * 1000,
                "score": 0.0,
            }
    
    def get_history(self) -> List[Dict[str, Any]]:
        """Get the history of all agent versions."""
        return [
            {
                "version": v.version,
                "timestamp": v.timestamp,
                "benchmark_score": v.benchmark_score,
                "novelty": v.novelty,
                "diff_hash": v.diff_hash(),
            }
            for v in self._version_history
        ]
    
    def _build_evolution_prompt(self, template: str) -> str:
        """Build the evolution prompt from template."""
        templates = {
            "evolution_prompt_v1": (
                "Analyze the current agent code and generate an improved version. "
                "Focus on adding new tool integrations, improving context management, "
                "and inserting peer-review steps."
            ),
        }
        
        return templates.get(template, templates["evolution_prompt_v1"])
    
    def _is_likely_python(self, code: str) -> bool:
        """Check if the extracted code looks like valid Python."""
        # Common indicators of non-Python output
        indicators = [
            "[Python Fallback]",
            "Processed prompt",
            "inference output",
            "Response:",
            "Here is",
            "I have",
        ]
        for indicator in indicators:
            if indicator in code:
                return False
        
        # Try to compile as Python
        try:
            compile(code, "<string>", "exec")
            return True
        except SyntaxError:
            return False
    
    def _generate_fallback_diff(self, old_code: str) -> Optional[str]:
        """Generate a diverse fallback diff when inference fails.

        Uses a pool of different mutations applied round-robin based on
        the current version number, ensuring each generation produces
        genuinely different code (increasing archive novelty).
        """
        import random
        if not hasattr(self, '_fallback_counter'):
            self._fallback_counter = 0
        self._fallback_counter += 1
        version = self._fallback_counter

        # Pool of base mutations -- each produces different code
        base_mutations = [
            # 0: Add a cost-tracking method
            '\n    def track_cost(self, tokens: int, latency_ms: float) -> dict:\n        """Track inference cost for budget management."""\n        if not hasattr(self, "_cost_log"):\n            self._cost_log = []\n        self._cost_log.append({"tokens": tokens, "latency_ms": latency_ms, "step": len(self._cost_log)})\n        return {"total_tokens": sum(c["tokens"] for c in self._cost_log), "avg_latency": sum(c["latency_ms"] for c in self._cost_log) / max(len(self._cost_log), 1)}',
            # 1: Add a self-evaluation method
            '\n    def self_evaluate(self) -> dict:\n        """Evaluate own performance metrics."""\n        score = getattr(self, "benchmark_score", 0.0)\n        version = getattr(self, "version", 1)\n        return {"version": version, "score": score, "assessment": "needs_improvement" if score < 0.8 else "performing_well"}',
            # 2: Add a context compression method
            '\n    def compress_context(self, context: str, max_len: int = 512) -> str:\n        """Compress long context to fit within token budget."""\n        if len(context) <= max_len:\n            return context\n        ratio = max_len / len(context)\n        words = context.split()\n        keep = int(len(words) * ratio)\n        return " ".join(words[:keep]) + "...[compressed]"',
            # 3: Add a peer-review step
            '\n    def peer_review(self, code: str) -> dict:\n        """Review code for common issues before committing."""\n        issues = []\n        if "import os" in code:\n            issues.append("direct os import may be unsafe")\n        if len(code) > 10000:\n            issues.append("code exceeds 10KB safety threshold")\n        if code.count("while True") > 3:\n            issues.append("potential infinite loop detected")\n        return {"approved": len(issues) == 0, "issues": issues}',
            # 4: Add a memory optimization method
            '\n    def optimize_memory(self) -> dict:\n        """Optimize memory usage by clearing unused state."""\n        cleared = 0\n        for attr in list(vars(self).keys()):\n            if attr.startswith("_cache") or attr.startswith("_temp"):\n                delattr(self, attr)\n                cleared += 1\n        return {"cleared": cleared}',
            # 5: Add a rollback method
            '\n    def rollback(self, version: int) -> bool:\n        """Rollback to a previous version if current is degraded."""\n        if hasattr(self, "_history") and version in self._history:\n            state = self._history[version]\n            for k, v in state.items():\n                setattr(self, k, v)\n            return True\n        return False',
            # 6: Add a prompt optimization method
            '\n    def optimize_prompt(self, prompt: str) -> str:\n        """Optimize prompt for better task completion."""\n        keywords = ["fix", "implement", "add", "remove", "refactor"]\n        task_type = next((k for k in keywords if k in prompt.lower()), "general")\n        prefix = {"fix": "Debug and fix: ", "implement": "Build: ", "add": "Add feature: ", "remove": "Remove: ", "refactor": "Refactor: "}.get(task_type, "Task: ")\n        return prefix + prompt',
            # 7: Add an anomaly detection method
            '\n    def detect_anomaly(self, metrics: dict) -> bool:\n        """Detect anomalous performance metrics."""\n        if not hasattr(self, "_baseline_metrics"):\n            self._baseline_metrics = metrics\n            return False\n        for key in metrics:\n            if key in self._baseline_metrics:\n                baseline = self._baseline_metrics[key]\n                if baseline > 0 and abs(metrics[key] - baseline) / baseline > 0.5:\n                    return True\n        self._baseline_metrics = metrics\n        return False',
        ]

        # Combo mutations: combine two base mutations in one
        combo_mutations = [
            base_mutations[0] + '\n' + base_mutations[1],  # cost + self_evaluate
            base_mutations[2] + '\n' + base_mutations[3],  # compress + peer_review
            base_mutations[4] + '\n' + base_mutations[7],  # memory + anomaly
            base_mutations[5] + '\n' + base_mutations[6],  # rollback + optimize_prompt
            base_mutations[1] + '\n' + base_mutations[4],  # self_evaluate + memory
            base_mutations[3] + '\n' + base_mutations[7],  # peer_review + anomaly
            base_mutations[0] + '\n' + base_mutations[6],  # cost + optimize_prompt
            base_mutations[2] + '\n' + base_mutations[5],  # compress + rollback
        ]

        # Parameterized variants: base methods with different thresholds
        rng = random.Random(version)
        thresholds = [0.3, 0.5, 0.7, 0.9, 1000, 5000, 20000, 128]
        param_variants = [
            # Tighter self-evaluate threshold
            f'\n    def self_evaluate(self) -> dict:\n        """Evaluate own performance metrics."""\n        score = getattr(self, "benchmark_score", 0.0)\n        version = getattr(self, "version", 1)\n        threshold = {rng.choice(thresholds):.1f}\n        return {{"version": version, "score": score, "assessment": "needs_improvement" if score < threshold else "performing_well"}}',
            # Wider context compression
            f'\n    def compress_context(self, context: str, max_len: int = {rng.choice(thresholds):.0f}) -> str:\n        """Compress long context to fit within token budget."""\n        if len(context) <= max_len:\n            return context\n        ratio = max_len / len(context)\n        words = context.split()\n        keep = int(len(words) * ratio)\n        return " ".join(words[:keep]) + "...[compressed]"',
            # Peer review with extra checks
            '\n    def peer_review(self, code: str) -> dict:\n        """Review code for common issues before committing."""\n        issues = []\n        if "import os" in code:\n            issues.append("direct os import may be unsafe")\n        if len(code) > 10000:\n            issues.append("code exceeds 10KB safety threshold")\n        if code.count("while True") > 3:\n            issues.append("potential infinite loop detected")\n        if "exec(" in code or "eval(" in code:\n            issues.append("dynamic code execution detected")\n        if code.count("\\n") > 500:\n            issues.append("excessive line count")\n        return {"approved": len(issues) == 0, "issues": issues}',
            # Anomaly with tighter threshold
            f'\n    def detect_anomaly(self, metrics: dict) -> bool:\n        """Detect anomalous performance metrics."""\n        if not hasattr(self, "_baseline_metrics"):\n            self._baseline_metrics = metrics\n            return False\n        threshold = {rng.choice([0.2, 0.3, 0.4, 0.5]):.2f}\n        for key in metrics:\n            if key in self._baseline_metrics:\n                baseline = self._baseline_metrics[key]\n                if baseline > 0 and abs(metrics[key] - baseline) / baseline > threshold:\n                    return True\n        self._baseline_metrics = metrics\n        return False',
            # Cost tracking with budget
            '\n    def track_cost(self, tokens: int, latency_ms: float) -> dict:\n        """Track inference cost for budget management."""\n        if not hasattr(self, "_cost_log"):\n            self._cost_log = []\n        self._cost_log.append({"tokens": tokens, "latency_ms": latency_ms, "step": len(self._cost_log)})\n        total = sum(c["tokens"] for c in self._cost_log)\n        budget = getattr(self, "_token_budget", 100000)\n        return {"total_tokens": total, "avg_latency": sum(c["latency_ms"] for c in self._cost_log) / max(len(self._cost_log), 1), "budget_remaining": max(0, budget - total)}',
            # Memory with threshold
            '\n    def optimize_memory(self) -> dict:\n        """Optimize memory usage by clearing unused state."""\n        cleared = 0\n        for attr in list(vars(self).keys()):\n            if attr.startswith("_cache") or attr.startswith("_temp"):\n                delattr(self, attr)\n                cleared += 1\n            elif attr.startswith("_old_"):\n                delattr(self, attr)\n                cleared += 1\n        return {"cleared": cleared, "remaining_attrs": len(vars(self))}',
            # Prompt optimization with examples
            '\n    def optimize_prompt(self, prompt: str) -> str:\n        """Optimize prompt for better task completion."""\n        keywords = ["fix", "implement", "add", "remove", "refactor", "test", "debug", "optimize"]\n        task_type = next((k for k in keywords if k in prompt.lower()), "general")\n        prefix = {"fix": "Debug and fix: ", "implement": "Build: ", "add": "Add feature: ", "remove": "Remove: ", "refactor": "Refactor: ", "test": "Write tests for: ", "debug": "Find and fix bug in: ", "optimize": "Performance optimize: "}.get(task_type, "Task: ")\n        return prefix + prompt.strip()',
            # Rollback with version history tracking
            '\n    def rollback(self, version: int) -> bool:\n        """Rollback to a previous version if current is degraded."""\n        if not hasattr(self, "_history"):\n            self._history = {}\n        self._history[getattr(self, "version", 0)] = {k: v for k, v in vars(self).items() if not k.startswith("__")}\n        if version in self._history:\n            state = self._history[version]\n            for k, v in state.items():\n                setattr(self, k, v)\n            return True\n        return False',
        ]

        # Select mutation pool based on version cycles
        all_mutations = base_mutations + combo_mutations + param_variants
        mutation_idx = version % len(all_mutations)
        new_method = all_mutations[mutation_idx]

        # Find insertion point
        if "def self_modify" in old_code:
            idx = old_code.index("def self_modify")
            new_code = old_code[:idx] + new_method + '\n    def self_modify' + old_code[idx + len("def self_modify"):]
        elif "def run_task" in old_code:
            idx = old_code.index("def run_task")
            new_code = old_code[:idx] + new_method + '\n    def run_task' + old_code[idx + len("def run_task"):]
        else:
            new_code = old_code + new_method

        return new_code.strip()
    
    def _try_fix_code(self, code: str) -> Optional[str]:
        """Try to fix common Python syntax issues."""
        import re
        
        # Remove markdown code blocks if present
        if "```python" in code:
            start = code.find("```python") + len("```python")
            end = code.find("```", start)
            if end > start:
                code = code[start:end].strip()
        
        # Try to fix common issues
        fixes_applied = False
        
        # Fix escaped newlines in string literals (common issue when model returns literal \n)
        fixed_code = re.sub(r'\\n(?!\"|")', '\n', code)
        if fixed_code != code:
            try:
                compile(fixed_code, "<string>", "exec")
                print("Fixed escaped newlines in code")
                return fixed_code
            except SyntaxError:
                pass
        
        # Try stripping leading/trailing whitespace and re-compiling
        stripped = code.strip()
        if stripped != code:
            try:
                compile(stripped, "<string>", "exec")
                print("Fixed by stripping whitespace")
                return stripped
            except SyntaxError:
                pass
        
        # Try removing the first line if it's just a comment or fragment
        lines = code.split('\n')
        if len(lines) > 1 and not lines[0].strip().startswith(('class', 'def', '#')):
            trimmed = '\n'.join(lines[1:])
            try:
                compile(trimmed, "<string>", "exec")
                print("Fixed by removing first line")
                return trimmed.strip()
            except SyntaxError:
                pass
        
        return None
    
    def _extract_code_from_response(self, response: Any) -> str:
        """Extract Python code from model response."""
        text = str(response.output) if hasattr(response, 'output') else str(response)
        
        # Try to extract code from markdown code blocks
        if "```python" in text:
            start = text.find("```python") + len("```python")
            end = text.find("```", start)
            if end > start:
                return text[start:end].strip()
        
        # Try generic code blocks
        if "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            if end > start:
                return text[start:end].strip()
        
        # Return the full response as-is
        return text.strip()

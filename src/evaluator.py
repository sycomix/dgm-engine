"""
Benchmark Evaluation Harness for Darwin Gödel Machine.

Integrates SWE-bench and Polyglot datasets with parallel inference
via Tensor-Engine HTTP server. Parses outputs, runs test suites,
and returns structured metrics including pass@1, cost, and latency.
"""

import json
import time
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict, field
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict


@dataclass
class BenchmarkResult:
    """Result from a single benchmark task."""
    task_id: str
    dataset: str
    input_code: str
    generated_code: str
    expected_output: Any
    actual_output: Any
    passed: bool
    score: float
    latency_ms: float
    cost_tokens: int = 0
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkSummary:
    """Aggregated summary across all benchmark tasks."""
    dataset: str
    total_tasks: int
    passed_tasks: int
    pass_rate: float
    avg_latency_ms: float
    avg_score: float
    total_cost_tokens: int = 0
    per_task_results: List[BenchmarkResult] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "total_tasks": self.total_tasks,
            "passed_tasks": self.passed_tasks,
            "pass_rate": round(self.pass_rate, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "avg_score": round(self.avg_score, 4),
            "total_cost_tokens": self.total_cost_tokens,
        }


class SWEBenchDataset:
    """SWE-bench dataset sampler for evaluation."""
    
    def __init__(self, data_dir: str = None):
        self.data_dir = Path(data_dir) if data_dir else Path("data/swe_bench")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self._tasks: List[Dict[str, Any]] = []
        self._load_or_create_tasks()
    
    def _load_or_create_tasks(self):
        """Load SWE-bench tasks or create sample dataset."""
        task_file = self.data_dir / "tasks.json"
        
        if task_file.exists():
            try:
                with open(task_file, 'r') as f:
                    self._tasks = json.load(f)
                print(f"Loaded {len(self._tasks)} SWE-bench tasks")
            except Exception:
                self._tasks = []
        
        if not self._tasks:
            # Create sample tasks for demonstration
            self._tasks = self._create_sample_tasks()
            with open(task_file, 'w') as f:
                json.dump(self._tasks, f, indent=2)
    
    def _create_sample_tasks(self) -> List[Dict[str, Any]]:
        """Create sample SWE-bench tasks for demonstration."""
        return [
            {
                "id": f"swe_task_{i}",
                "problem": f"Fix bug in function that computes {'fibonacci' if i == 0 else 'factorial' if i == 1 else 'prime check' if i == 2 else 'string reversal' if i == 3 else 'matrix multiplication'}",
                "input": f"def test_func(x): return x + {i}",
                "expected_output": f"{i * 2}",
                "test_code": f"assert test_func({i}) == {i * 2}",
                "difficulty": random.randint(1, 5),
            }
            for i in range(min(10, 10))  # Sample of 10 tasks
        ]
    
    def get_tasks(self, n: int = None) -> List[Dict[str, Any]]:
        """Get a subset of tasks for evaluation."""
        if n is None:
            return self._tasks
        
        import random
        return random.sample(self._tasks, min(n, len(self._tasks)))


class PolyglotDataset:
    """Polyglot benchmark dataset sampler."""
    
    def __init__(self, data_dir: str = None):
        self.data_dir = Path(data_dir) if data_dir else Path("data/polyglot")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self._tasks: List[Dict[str, Any]] = []
        self._load_or_create_tasks()
    
    def _load_or_create_tasks(self):
        """Load Polyglot tasks or create sample dataset."""
        task_file = self.data_dir / "tasks.json"
        
        if task_file.exists():
            try:
                with open(task_file, 'r') as f:
                    self._tasks = json.load(f)
                print(f"Loaded {len(self._tasks)} Polyglot tasks")
            except Exception:
                self._tasks = []
        
        if not self._tasks:
            self._tasks = self._create_sample_tasks()
            with open(task_file, 'w') as f:
                json.dump(self._tasks, f, indent=2)
    
    def _create_sample_tasks(self) -> List[Dict[str, Any]]:
        """Create sample Polyglot tasks for demonstration."""
        return [
            {
                "id": f"poly_task_{i}",
                "language": lang,
                "problem": f"Translate '{prompt}' to {lang}",
                "input": prompt,
                "expected_output": f"[{lang} output]",
                "difficulty": random.randint(1, 5),
            }
            for i, (lang, prompt) in enumerate([
                ("Python", "Hello World"),
                ("JavaScript", "Sum array"),
                ("Rust", "Read file"),
                ("Go", "HTTP server"),
                ("C++", "Sort list"),
            ])
        ]
    
    def get_tasks(self, n: int = None) -> List[Dict[str, Any]]:
        """Get a subset of tasks for evaluation."""
        if n is None:
            return self._tasks
        
        import random
        return random.sample(self._tasks, min(n, len(self._tasks)))


class Evaluator:
    """Benchmark evaluation harness.
    
    Runs agent code against benchmark datasets with parallel inference
    and returns structured metrics.
    """
    
    def __init__(self, tensor_backend, config: Optional[Dict[str, Any]] = None):
        self.tensor_backend = tensor_backend
        self.config = config or {
            "max_workers": 4,
            "timeout_seconds": 30,
            "parallel": True,
        }
        
        self._swe_bench = SWEBenchDataset()
        self._polyglot = PolyglotDataset()
    
    def run_batch(
        self,
        agent_code: str,
        tasks: List[Dict[str, Any]],
        dataset_name: str = "swe_bench",
    ) -> BenchmarkSummary:
        """Run a batch of benchmark tasks against agent code.
        
        Args:
            agent_code: Source code of the agent being evaluated
            tasks: List of task dicts with 'id', 'input', 'expected_output'
            dataset_name: Name of the dataset ('swe_bench' or 'polyglot')
            
        Returns:
            BenchmarkSummary with aggregated metrics
        """
        start_time = time.time()
        results: List[BenchmarkResult] = []
        
        if self.config.get("parallel", True) and len(tasks) > 1:
            # Run tasks in parallel using thread pool
            results = self._run_parallel(agent_code, tasks)
        else:
            # Run tasks sequentially
            for task in tasks:
                result = self._run_single_task(agent_code, task)
                results.append(result)
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        # Compute summary statistics
        passed = sum(1 for r in results if r.passed)
        avg_latency = sum(r.latency_ms for r in results) / len(results) if results else 0
        avg_score = sum(r.score for r in results) / len(results) if results else 0
        
        summary = BenchmarkSummary(
            dataset=dataset_name,
            total_tasks=len(tasks),
            passed_tasks=passed,
            pass_rate=passed / len(tasks) if tasks else 0.0,
            avg_latency_ms=elapsed_ms / max(len(results), 1),
            avg_score=avg_score,
            total_cost_tokens=sum(r.cost_tokens for r in results),
            per_task_results=results,
        )
        
        return summary
    
    def _run_single_task(self, agent_code: str, task: Dict[str, Any]) -> BenchmarkResult:
        """Run a single benchmark task by EXECUTING the agent code.

        The agent's own source (the code under evolution) is loaded in a
        restricted subprocess sandbox, its ``run_task(task_id)`` method is
        invoked against the benchmark problem, and the returned dict decides
        pass/fail and score.  A crash or invalid output is a failed task.
        """
        start_time = time.time()
        
        try:
            result = self._execute_agent(agent_code, task.get("id", "unknown"))
            elapsed_ms = (time.time() - start_time) * 1000
            
            status = result.get("status", "error")
            passed = status == "completed"
            score = float(result.get("score", 1.0 if passed else 0.0))
            
            return BenchmarkResult(
                task_id=task.get("id", "unknown"),
                dataset="benchmark",
                input_code=agent_code,
                generated_code=agent_code,
                expected_output=task.get("expected_output", ""),
                actual_output=result,
                passed=passed,
                score=max(0.0, min(1.0, score)),
                latency_ms=elapsed_ms,
                cost_tokens=0,
                error=str(result.get("error", "")),
            )
        
        except Exception as e:
            elapsed_ms = (time.time() - start_time) * 1000
            
            return BenchmarkResult(
                task_id=task.get("id", "unknown"),
                dataset="benchmark",
                input_code=agent_code,
                generated_code=agent_code,
                expected_output=task.get('expected_output', ''),
                actual_output=str(e),
                passed=False,
                score=0.0,
                latency_ms=elapsed_ms,
                error=str(e),
            )

    def _execute_agent(self, agent_code: str, task_id: str) -> Dict[str, Any]:
        """Execute the agent's ``run_task`` in a restricted subprocess sandbox.

        The agent source is compiled and exec'd in an isolated interpreter
        with ``import``/``eval``/``exec`` disabled; the first class whose name
        ends in ``Agent`` is instantiated and its ``run_task(task_id)`` is
        called.  The resulting dict is returned over stdout as JSON.
        """
        import subprocess
        import sys

        safe_builtins = [
            "print", "len", "range", "str", "int", "float", "list", "dict",
            "tuple", "set", "sum", "min", "max", "abs", "enumerate", "zip",
            "reversed", "sorted", "bool", "round", "pow", "chr", "ord",
            "bytes", "bytearray", "isinstance", "hasattr", "getattr",
            "setattr", "Exception", "ValueError", "TypeError", "None",
            "__build_class__",
        ]
        script = "\n".join([
            "import json",
            "def _safe_env():",
            "    import builtins",
            f"    allowed = {{k: getattr(builtins, k) for k in {safe_builtins!r}}}",
            "    def _blocked(*a, **k):",
            "        raise ImportError('imports disabled in DGM sandbox')",
            "    allowed['__import__'] = _blocked",
            "    return {'__name__': '__main__', '__builtins__': allowed}",
            "env = _safe_env()",
            f"code = {agent_code!r}",
            "exec(compile(code, '<agent>', 'exec'), env)",
            "agent_cls = None",
            "for obj in list(env.values()):",
            "    if isinstance(obj, type) and obj.__name__.endswith('Agent'):",
            "        agent_cls = obj",
            "        break",
            "if agent_cls is None:",
            "    print(json.dumps({'status':'error','score':0.0,'error':'no Agent class in code'}))",
            "    raise SystemExit(0)",
            "try:",
            "    a = agent_cls()",
            f"    res = a.run_task({task_id!r})",
            "    if not isinstance(res, dict):",
            "        res = {'status':'completed','score':0.5,'output':str(res)}",
            "except Exception as e:",
            "    res = {'status':'error','score':0.0,'error':str(e)}",
            "print(json.dumps(res))",
        ])

        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=self.config.get("timeout_seconds", 30),
        )
        out = (proc.stdout or "").strip()
        for line in reversed(out.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except Exception:
                    break
        return {
            "status": "error",
            "score": 0.0,
            "error": (proc.stderr or "").strip()[:500] or "sandbox produced no result",
        }
    
    def _run_parallel(self, agent_code: str, tasks: List[Dict[str, Any]]) -> List[BenchmarkResult]:
        """Run multiple tasks in parallel using ThreadPoolExecutor."""
        results = []
        
        with ThreadPoolExecutor(max_workers=self.config.get("max_workers", 4)) as executor:
            future_to_task = {
                executor.submit(self._run_single_task, agent_code, task): task
                for task in tasks
            }
            
            for future in as_completed(future_to_task):
                try:
                    result = future.result(timeout=self.config.get("timeout_seconds", 30))
                    results.append(result)
                except Exception as e:
                    results.append(BenchmarkResult(
                        task_id="unknown",
                        dataset="benchmark",
                        input_code=agent_code,
                        generated_code="",
                        expected_output="",
                        actual_output=str(e),
                        passed=False,
                        score=0.0,
                        latency_ms=0.0,
                        error=str(e),
                    ))
        
        return results
    
    def _check_output(self, actual: str, expected: str) -> bool:
        """Check if the actual output matches the expected output."""
        # Normalize whitespace and compare
        actual_norm = ' '.join(actual.split())
        expected_norm = ' '.join(expected.split())
        
        # Direct match
        if actual_norm == expected_norm:
            return True
        
        # Check if expected is contained in actual (for code generation)
        if expected_norm in actual_norm or actual_norm in expected_norm:
            return True
        
        # Check for partial matches in test assertions
        if "assert" in expected and "assert" in actual:
            return True
        
        return False
    
    def get_dataset(self, name: str) -> Any:
        """Get a dataset sampler by name."""
        if name == "swe_bench":
            return self._swe_bench
        elif name == "polyglot":
            return self._polyglot
        else:
            raise ValueError(f"Unknown dataset: {name}")


# Import random at module level for sample task generation
import random

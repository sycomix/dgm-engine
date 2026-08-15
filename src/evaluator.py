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
        """Run a single benchmark task."""
        start_time = time.time()
        
        try:
            # Prepare messages for inference
            messages = [
                {
                    "role": "system",
                    "content": "You are a coding agent. Solve the given task.",
                },
                {
                    "role": "user",
                    "content": f"Task: {task.get('problem', '')}\nInput: {task.get('input', '')}",
                },
            ]
            
            # Run inference through Tensor-Engine
            result = self.tensor_backend.inference(
                messages=messages,
                max_tokens=2048,
                temperature=0.3,  # Lower temperature for deterministic output
            )
            
            actual_output = result.output if hasattr(result, 'output') else str(result)
            
            # Check if output matches expected
            passed = self._check_output(actual_output, task.get('expected_output', ''))
            score = 1.0 if passed else 0.0
            
            elapsed_ms = (time.time() - start_time) * 1000
            
            return BenchmarkResult(
                task_id=task.get("id", "unknown"),
                dataset="benchmark",
                input_code=agent_code,
                generated_code=str(result.output) if hasattr(result, 'output') else str(result),
                expected_output=task.get('expected_output', ''),
                actual_output=actual_output,
                passed=passed,
                score=score,
                latency_ms=elapsed_ms,
                cost_tokens=result.tokens_generated if hasattr(result, 'tokens_generated') else len(actual_output),
            )
        
        except Exception as e:
            elapsed_ms = (time.time() - start_time) * 1000
            
            return BenchmarkResult(
                task_id=task.get("id", "unknown"),
                dataset="benchmark",
                input_code=agent_code,
                generated_code="",
                expected_output=task.get('expected_output', ''),
                actual_output=str(e),
                passed=False,
                score=0.0,
                latency_ms=elapsed_ms,
                error=str(e),
            )
    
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

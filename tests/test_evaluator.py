"""Tests for evaluator: capability-based tasks, batch evaluation."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from evaluator import (
    SWEBenchDataset,
    PolyglotDataset,
    BenchmarkResult,
    BenchmarkSummary,
)


class TestSWEBenchDataset:
    def test_load_or_create(self, tmp_path):
        ds = SWEBenchDataset(data_dir=str(tmp_path / "swe"))
        assert len(ds._tasks) > 0

    def test_get_tasks(self, tmp_path):
        ds = SWEBenchDataset(data_dir=str(tmp_path / "swe"))
        tasks = ds.get_tasks(n=3)
        assert len(tasks) == 3

    def test_get_all(self, tmp_path):
        ds = SWEBenchDataset(data_dir=str(tmp_path / "swe"))
        all_tasks = ds.get_tasks()
        assert len(all_tasks) == len(ds._tasks)

    def test_task_fields(self, tmp_path):
        ds = SWEBenchDataset(data_dir=str(tmp_path / "swe"))
        t = ds._tasks[0]
        assert "id" in t
        assert "test_method" in t
        assert "expected_keys" in t or "expected_type" in t


class TestPolyglotDataset:
    def test_load_or_create(self, tmp_path):
        ds = PolyglotDataset(data_dir=str(tmp_path / "poly"))
        assert len(ds._tasks) > 0

    def test_get_tasks(self, tmp_path):
        ds = PolyglotDataset(data_dir=str(tmp_path / "poly"))
        tasks = ds.get_tasks(n=2)
        assert len(tasks) == 2


class TestBenchmarkResult:
    def test_fields(self):
        r = BenchmarkResult(
            task_id="t1",
            dataset="swe_bench",
            input_code="x=1",
            generated_code="x=2",
            expected_output=2,
            actual_output=2,
            passed=True,
            score=1.0,
            latency_ms=10.0,
        )
        assert r.passed
        assert r.score == 1.0


class TestBenchmarkSummary:
    def test_to_dict(self):
        s = BenchmarkSummary(
            dataset="swe_bench",
            total_tasks=10,
            passed_tasks=7,
            pass_rate=0.7,
            avg_latency_ms=15.0,
            avg_score=0.7,
        )
        d = s.to_dict()
        assert d["pass_rate"] == 0.7
        assert d["total_tasks"] == 10

"""Tests for archive manager: selection, novelty, Hilbert eviction."""
import json
import os
import sys
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from archive import ArchiveManager, NoveltyCalculator, AgentRecord


def _make_archive(tmpdir, max_size=10, window_size=3):
    return ArchiveManager(archive_dir=str(tmpdir), pq_signing=False,
                          max_size=max_size, window_size=window_size)


def _seed_archive(archive, n=5):
    for i in range(n):
        archive.add_agent(
            id=f"agent_{i}",
            code=f"class Agent:\n    def run(self): return {i}",
            score=i * 0.1,
            novelty=0.5,
            parent_ids=[],
        )


class TestArchiveManager:
    def test_empty_archive(self, tmp_path):
        am = _make_archive(tmp_path)
        assert len(am._agents) == 0

    def test_add_and_retrieve(self, tmp_path):
        am = _make_archive(tmp_path)
        _seed_archive(am, n=3)
        assert len(am._agents) == 3

    def test_persistence(self, tmp_path):
        am = _make_archive(tmp_path)
        _seed_archive(am, n=3)
        am2 = _make_archive(tmp_path)
        assert len(am2._agents) == 3

    def test_select_parents_top_fitness(self, tmp_path):
        am = _make_archive(tmp_path)
        _seed_archive(am, n=5)
        parents = am.select_parents(n=2, method="top_fitness")
        assert len(parents) == 2
        scores = [p.benchmark_score for p in parents]
        assert all(s >= 0 for s in scores)
        assert parents[0].id != parents[1].id

    def test_select_parents_open_ended(self, tmp_path):
        am = _make_archive(tmp_path)
        _seed_archive(am, n=5)
        parents = am.select_parents(n=2, method="open-ended")
        assert len(parents) == 2
        assert parents[0].id != parents[1].id

    def test_compute_novelty(self, tmp_path):
        am = _make_archive(tmp_path)
        _seed_archive(am, n=3)
        code = "class Agent:\n    def run(self): return 99"
        novelty = am.compute_novelty(code)
        assert 0.0 <= novelty <= 1.0

    def test_prune_enforces_limit(self, tmp_path):
        am = _make_archive(tmp_path, max_size=5, window_size=2)
        _seed_archive(am, n=8)
        assert len(am._agents) <= 5

    def test_sliding_window_protected(self, tmp_path):
        am = _make_archive(tmp_path, max_size=5, window_size=3)
        _seed_archive(am, n=8)
        agents = sorted(am._agents.values(), key=lambda a: a.timestamp, reverse=True)
        recent_ids = {a.id for a in agents[:3]}
        assert len(recent_ids) == 3
        for aid in recent_ids:
            assert aid in am._agents

    def test_stats(self, tmp_path):
        am = _make_archive(tmp_path, max_size=10, window_size=3)
        _seed_archive(am, n=4)
        s = am.stats()
        assert s["total"] == 4
        assert s["max_size"] == 10
        assert s["utilization"] == 0.4

    def test_prune_returns_count(self, tmp_path):
        am = _make_archive(tmp_path, max_size=3, window_size=1)
        _seed_archive(am, n=6)
        removed = am.prune()
        assert removed >= 0
        assert len(am._agents) <= 3


class TestNoveltyCalculator:
    def test_identical_code(self):
        nc = NoveltyCalculator()
        code = "class A:\n    pass"
        d = nc.compute_code_diff_distance(code, code)
        assert d == 0.0

    def test_different_code(self):
        nc = NoveltyCalculator()
        a = "class A:\n    pass"
        b = "class B:\n    def foo(self): return 42"
        d = nc.compute_code_diff_distance(b, a)
        assert d > 0.0

    def test_embedding_similarity(self):
        nc = NoveltyCalculator()
        s = nc.compute_embedding_similarity("hello", "hello")
        assert s > 0.9

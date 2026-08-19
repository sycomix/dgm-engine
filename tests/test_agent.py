"""Tests for agent: mutations, benchmark-guided selection, safety."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from agent import (
    SelfReferentialAgent,
    SafetyChecker,
    AgentVersion,
)


SEED_CODE = '''class DarwinGodelAgent:
    def __init__(self):
        self.version = 1

    def run_task(self, task_id):
        return {"task_id": task_id, "status": "completed"}

    def self_modify(self, prompt_template="v1"):
        return "pass"
'''


class TestSafetyChecker:
    def test_valid_code(self):
        sc = SafetyChecker()
        ok, errs = sc.check(SEED_CODE, SEED_CODE)
        assert ok

    def test_too_large(self):
        sc = SafetyChecker()
        big = "x = 1\n" * 100_001
        ok, errs = sc.check(big, SEED_CODE)
        assert not ok
        assert any("size" in e.lower() for e in errs)

    def test_syntax_error(self):
        sc = SafetyChecker()
        bad = "def foo(:\n  pass"
        ok, errs = sc.check(bad, SEED_CODE)
        assert not ok


class TestAgentVersion:
    def test_diff_hash(self):
        v = AgentVersion(version=1, source_code="hello", timestamp=0.0)
        h = v.diff_hash()
        assert len(h) == 16


class TestMutationPool:
    def test_pool_size(self):
        """Should have 8 base + 8 combo = 16 mutations."""
        class FakeBackend:
            _model = None
            def inference(self, **kw): return ""

        agent = SelfReferentialAgent(
            tensor_backend=FakeBackend(),
            archive_manager=None,
            evaluator=None,
        )
        pool = agent._get_mutation_pool()
        assert len(pool) == 16
        for name, snippet in pool:
            assert "def " in snippet
            assert len(name) > 0


class TestBenchmarkGuidedSelect:
    def test_select_for_failed_cost_tracking(self):
        class FakeBackend:
            _model = None
            def inference(self, **kw): return ""

        agent = SelfReferentialAgent(
            tensor_backend=FakeBackend(),
            archive_manager=None,
            evaluator=None,
        )
        idx, name, snippet = agent._benchmark_guided_select(
            SEED_CODE,
            task_ids=["cap_cost_tracking"],
            failed_tasks=["cap_cost_tracking"],
        )
        assert "track_cost" in name

    def test_select_for_failed_self_evaluate(self):
        class FakeBackend:
            _model = None
            def inference(self, **kw): return ""

        agent = SelfReferentialAgent(
            tensor_backend=FakeBackend(),
            archive_manager=None,
            evaluator=None,
        )
        idx, name, snippet = agent._benchmark_guided_select(
            SEED_CODE,
            task_ids=["cap_self_evaluate"],
            failed_tasks=["cap_self_evaluate"],
        )
        assert "self_evaluate" in name

    def test_fallback_random(self):
        class FakeBackend:
            _model = None
            def inference(self, **kw): return ""

        agent = SelfReferentialAgent(
            tensor_backend=FakeBackend(),
            archive_manager=None,
            evaluator=None,
        )
        idx, name, snippet = agent._benchmark_guided_select(
            SEED_CODE, task_ids=[], failed_tasks=[]
        )
        assert 0 <= idx < 16


class TestApplyMutation:
    def test_insert_before_self_modify(self):
        class FakeBackend:
            _model = None
            def inference(self, **kw): return ""

        agent = SelfReferentialAgent(
            tensor_backend=FakeBackend(),
            archive_manager=None,
            evaluator=None,
        )
        mut = "\n    def foo(self): pass"
        result = agent._apply_mutation(SEED_CODE, mut)
        assert "def foo" in result
        assert "def self_modify" in result
        assert result.index("def foo") < result.index("def self_modify")

    def test_insert_before_run_task_when_no_self_modify(self):
        code = "class A:\n    def run_task(self): pass"
        class FakeBackend:
            _model = None
            def inference(self, **kw): return ""

        agent = SelfReferentialAgent(
            tensor_backend=FakeBackend(),
            archive_manager=None,
            evaluator=None,
        )
        mut = "\n    def bar(self): pass"
        result = agent._apply_mutation(code, mut)
        assert "def bar" in result
        assert result.index("def bar") < result.index("def run_task")


class TestIsLikelyPython:
    def test_valid_python(self):
        class FakeBackend:
            _model = None
            def inference(self, **kw): return ""

        agent = SelfReferentialAgent(
            tensor_backend=FakeBackend(),
            archive_manager=None,
            evaluator=None,
        )
        assert agent._is_likely_python("x = 1\nprint(x)")

    def test_invalid_python(self):
        class FakeBackend:
            _model = None
            def inference(self, **kw): return ""

        agent = SelfReferentialAgent(
            tensor_backend=FakeBackend(),
            archive_manager=None,
            evaluator=None,
        )
        assert not agent._is_likely_python("def foo(:\n  pass")

    def test_rejects_indicator(self):
        class FakeBackend:
            _model = None
            def inference(self, **kw): return ""

        agent = SelfReferentialAgent(
            tensor_backend=FakeBackend(),
            archive_manager=None,
            evaluator=None,
        )
        assert not agent._is_likely_python("[Python Fallback] something")

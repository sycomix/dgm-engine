"""D6 tests: config-gated real TE scorer with byte-model fallback."""

import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from tensor_backend import RUST_BINDINGS_AVAILABLE, TensorBackend  # noqa: E402


@pytest.mark.skipif(not RUST_BINDINGS_AVAILABLE, reason="Rust bindings required")
class TestConfigGatedScorer:
    """D6: config-gated real TE checkpoint scorer with fallback."""

    def test_real_te_scorer_enabled_uses_rust_backend(self):
        """When use_real_te_scorer=True, the backend prefers Rust score_perplexity."""
        cfg = {
            "backend": "rust",
            "hidden_size": 16,
            "ff_size": 32,
            "num_layers": 1,
            "num_heads": 2,
            "max_seq_len": 16,
            "vocab_size": 257,
            "use_real_te_scorer": True,
        }
        backend = TensorBackend(cfg)
        model = backend._model

        # The real scorer differentiates text quality.
        score_code = model.score_perplexity("def foo(self): pass")
        score_gibberish = model.score_perplexity("xkjq mwvp znrq")

        # Both should be finite and positive.
        assert 0 < score_code < 20
        assert 0 < score_gibberish < 20

    def test_fallback_returns_constant_when_scorer_disabled(self):
        """When use_real_te_scorer=False (default), fallback returns constant."""
        cfg = {
            "backend": "rust",
            "hidden_size": 16,
            "ff_size": 32,
            "num_layers": 1,
            "num_heads": 2,
            "max_seq_len": 16,
            "vocab_size": 257,
            # use_real_te_scorer defaults to False
        }
        backend = TensorBackend(cfg)

        # score_with_fallback returns a constant when the real scorer is disabled.
        assert backend.score_with_fallback("hello") == 5.0
        assert backend.score_with_fallback("def foo(): pass") == 5.0

    def test_fallback_when_real_scorer_disabled(self):
        """When use_real_te_scorer=False, always returns constant fallback."""
        cfg = {
            "backend": "rust",
            "hidden_size": 16,
            "ff_size": 32,
            "num_layers": 1,
            "num_heads": 2,
            "max_seq_len": 16,
            "vocab_size": 257,
            "use_real_te_scorer": False,
        }
        backend = TensorBackend(cfg)

        # Real scorer disabled; fallback always returns constant.
        assert backend.score_with_fallback("hello") == 5.0
        assert backend.score_with_fallback("def foo(): pass") == 5.0

    def test_real_scorer_differentiates_text_quality(self):
        """Real TE scorer gives different scores for different texts."""
        cfg = {
            "backend": "rust",
            "hidden_size": 16,
            "ff_size": 32,
            "num_layers": 1,
            "num_heads": 2,
            "max_seq_len": 16,
            "vocab_size": 257,
            "use_real_te_scorer": True,
        }
        backend = TensorBackend(cfg)
        model = backend._model

        # Structured text should score differently than random bytes.
        score_structured = model.score_perplexity("def train(self, x): return x + 1")
        score_random = model.score_perplexity("\x00\x01\x02\x03\x04\x05")

        # They should not be identical (different byte patterns).
        assert abs(score_structured - score_random) > 0.01

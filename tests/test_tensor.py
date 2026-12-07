"""Tests for tensor_backend: perplexity scoring, model init, checkpoint load."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

pytest.importorskip("numpy")

from tensor_backend import RUST_BINDINGS_AVAILABLE, RustGenerationModel, TensorBackend  # noqa: E402

SMALL = dict(
    vocab_size=257,
    d_model=16,
    d_ff=32,
    num_layers=1,
    num_heads=2,
    max_seq_len=16,
)


def _get_model(tmp_path):
    """Load a real checkpoint: the shipped one if present, else build one."""
    if not RUST_BINDINGS_AVAILABLE:
        return None, None

    ckpt = os.path.join(
        os.path.dirname(__file__), '..', 'data', 'checkpoints',
        'checkpoint_step_1000.safetensors',
    )
    if not os.path.exists(ckpt):
        model = RustGenerationModel(**SMALL, seed=0)
        ckpt = model.save_state_dict(str(tmp_path / "checkpoint.safetensors"))
        with open(os.path.splitext(ckpt)[0] + ".json", "w") as handle:
            json.dump(SMALL, handle)

    config = {
        "backend": "rust",
        "model_path": ckpt,
        "hidden_size": SMALL["d_model"],
        "ff_size": SMALL["d_ff"],
        "num_layers": SMALL["num_layers"],
        "num_heads": SMALL["num_heads"],
        "max_seq_len": SMALL["max_seq_len"],
        "vocab_size": SMALL["vocab_size"],
    }
    backend = TensorBackend(config)
    return backend, backend._model


class TestPerplexityScoring:
    def test_short_text(self, tmp_path):
        backend, model = _get_model(tmp_path)
        if model is None:
            pytest.skip("Rust bindings required")
        score = model.score_perplexity("hello")
        assert isinstance(score, float)
        assert score > 0.0

    def test_similar_texts(self, tmp_path):
        backend, model = _get_model(tmp_path)
        if model is None:
            pytest.skip("Rust bindings required")
        s1 = model.score_perplexity("def foo(self): pass")
        s2 = model.score_perplexity("def bar(self): pass")
        assert isinstance(s1, float)
        assert isinstance(s2, float)

    def test_empty_text(self, tmp_path):
        backend, model = _get_model(tmp_path)
        if model is None:
            pytest.skip("Rust bindings required")
        score = model.score_perplexity("")
        assert score >= 5.0

    def test_checkpoint_loaded_through_backend(self, tmp_path):
        backend, model = _get_model(tmp_path)
        if model is None:
            pytest.skip("Rust bindings required")
        assert backend.config["backend"] == "rust"
        assert model.num_parameters() > 0


class TestEncodeDecode:
    def test_encode_decode_roundtrip(self):
        text = "hello world"
        ids = RustGenerationModel.encode(text, 64)
        decoded = RustGenerationModel.decode(ids)
        assert text in decoded

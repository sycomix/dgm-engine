"""Tests for tensor_backend: perplexity scoring, model init."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def _get_model():
    """Load the trained model (skips if checkpoint not found)."""
    from tensor_backend import TensorBackend
    ckpt = os.path.join(os.path.dirname(__file__), '..', 'data', 'checkpoints', 'checkpoint_step_1000.safetensors')
    if not os.path.exists(ckpt):
        return None
    config = {
        "backend": "rust",
        "model_path": ckpt,
        "hidden_size": 64,
        "ff_size": 256,
        "num_layers": 2,
        "num_heads": 4,
        "max_seq_len": 128,
        "vocab_size": 257,
    }
    tb = TensorBackend(config)
    return tb._model


class TestPerplexityScoring:
    def test_short_text(self):
        model = _get_model()
        if model is None:
            return
        score = model.score_perplexity("hello")
        assert isinstance(score, float)
        assert score > 0.0

    def test_similar_texts(self):
        model = _get_model()
        if model is None:
            return
        s1 = model.score_perplexity("def foo(self): pass")
        s2 = model.score_perplexity("def bar(self): pass")
        assert isinstance(s1, float)
        assert isinstance(s2, float)

    def test_empty_text(self):
        model = _get_model()
        if model is None:
            return
        score = model.score_perplexity("")
        assert score >= 5.0

    def test_encode_decode_roundtrip(self):
        from tensor_backend import RustGenerationModel
        text = "hello world"
        ids = RustGenerationModel.encode(text, 64)
        decoded = RustGenerationModel.decode(ids)
        assert text in decoded

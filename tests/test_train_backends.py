"""Real-boundary tests for the train_dgm/train_code backends.

No mocks: the Rust tests run the compiled extension, the NumPy tests run the
actual fallback arithmetic, and checkpoints are real files under tmp_path.
"""

import json
import math

import pytest

numpy = pytest.importorskip("numpy")
safetensors = pytest.importorskip("safetensors")

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import train_dgm  # noqa: E402
from tensor_backend import RUST_BINDINGS_AVAILABLE, RustGenerationModel  # noqa: E402

SMALL = dict(
    vocab_size=257,
    d_model=8,
    d_ff=16,
    num_layers=1,
    num_heads=2,
    max_seq_len=8,
)


def _batch():
    pad = RustGenerationModel.PAD
    token_ids = [[65, 66, 67, 68] + [pad] * 4]
    targets = [[66, 67, 68, pad] + [pad] * 4]
    mask = [[1.0, 1.0, 1.0, 0.0] + [0.0] * 4]
    return token_ids, targets, mask


def _manual_mean_nll(model, token_ids, targets, mask):
    """Independent per-token NLL from Tensor Engine logits via NumPy."""
    logits = model.forward(token_ids).numpy().reshape(-1, model.vocab_size)
    rows = [i for i, m in enumerate(sum(mask, [])) if m > 0.0]
    losses = []
    for row in rows:
        target = targets[row // model.max_seq_len][row % model.max_seq_len]
        logits_row = logits[row]
        peak = logits_row.max()
        logsum = peak + math.log(float(numpy.exp(logits_row - peak).sum()))
        losses.append(float(logits_row[target]) - logsum)
    return -sum(losses) / len(losses)


@pytest.mark.skipif(not RUST_BINDINGS_AVAILABLE, reason="Rust bindings required")
class TestRustBackend:
    def test_embedding_forward_and_fused_loss_match_numpy(self):
        model = RustGenerationModel(**SMALL, seed=0)
        token_ids, targets, mask = _batch()

        loss, n_tokens = model.eval_loss(token_ids, targets, mask)
        assert n_tokens == 3
        assert loss == pytest.approx(
            _manual_mean_nll(model, token_ids, targets, mask), rel=1e-5, abs=1e-5
        )

    def test_empty_mask_has_no_loss(self):
        model = RustGenerationModel(**SMALL, seed=0)
        token_ids, targets, _ = _batch()
        empty = [[0.0] * model.max_seq_len]
        loss, n_tokens = model.eval_loss(token_ids, targets, empty)
        assert (loss, n_tokens) == (0.0, 0)

    def test_real_training_step_updates_weights(self):
        model = RustGenerationModel(**SMALL, seed=0, lr=1e-2)
        token_ids, targets, mask = _batch()
        before = numpy.asarray(model._params[0].get_data(), dtype="float32")

        first, grad_norm, n_tokens = model.loss_and_backward(token_ids, targets, mask)
        assert n_tokens == 3
        assert math.isfinite(first) and grad_norm > 0.0
        model.step(1e-2)
        after = numpy.asarray(model._params[0].get_data(), dtype="float32")

        assert not numpy.array_equal(before, after), "Adam did not update the weights"
        second, _ = model.eval_loss(token_ids, targets, mask)
        assert second != first

    def test_checkpoint_roundtrip_is_exact(self, tmp_path):
        model = RustGenerationModel(**SMALL, seed=0)
        path = model.save_state_dict(str(tmp_path / "new.safetensors"))
        assert Path(path).exists()

        restored = RustGenerationModel(**SMALL, seed=1)
        restored.load_parameters(model.state_dict())
        for key, value in model.state_dict().items():
            assert numpy.array_equal(restored.state_dict()[key], value)

    def test_legacy_flat_checkpoint_loads(self, tmp_path):
        """A pre-Embedding checkpoint: flat p0..pN tensors + stripped .json."""
        model = RustGenerationModel(**SMALL, seed=0)
        weights = model.state_dict()
        path = tmp_path / "checkpoint_step_1000.safetensors"
        safetensors.numpy.save_file(weights, str(path))

        meta = {"vocab_size": 257, "d_model": 8, "d_ff": 16,
                "num_layers": 1, "num_heads": 2, "max_seq_len": 8}
        path.with_suffix(".json").write_text(json.dumps(meta))

        restored = RustGenerationModel(**SMALL, seed=1)
        info = restored.load_checkpoint(str(path))
        assert info["tensors"] == len(weights)
        for key, value in weights.items():
            assert numpy.array_equal(restored.state_dict()[key], value)

    def test_score_perplexity_matches_forward_nll(self):
        model = RustGenerationModel(**SMALL, seed=0)
        text = "hello"
        score = model.score_perplexity(text)

        raw = list(text.encode("utf-8"))
        padded = raw + [model.PAD] * (model.max_seq_len - len(raw))
        logits = model.forward([padded]).numpy().reshape(-1, model.vocab_size)
        losses = []
        for pos in range(len(raw) - 1):
            row = logits[pos]
            peak = row.max()
            logsum = peak + math.log(float(numpy.exp(row - peak).sum()))
            losses.append(float(row[padded[pos + 1]]) - logsum)
        expected = -sum(losses) / len(losses)
        assert score == pytest.approx(expected, rel=1e-5, abs=1e-5)


class TestNumpyFallback:
    def test_training_step_and_checkpoint_roundtrip(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        dataset = train_dgm.SyntheticDataset(8)
        trainer = train_dgm.DGMTrainer(
            dataset,
            max_steps=2,
            batch_size=2,
            backend="numpy",
            d_model=8,
            d_ff=16,
            num_layers=1,
            num_heads=2,
            max_seq_len=8,
        )
        batch = [next(iter(dataset)) for _ in range(2)]
        result = trainer.train_step(batch)

        assert math.isfinite(result.loss) and result.loss > 0.0
        assert result.gradient_norm > 0.0
        assert result.tokens_processed > 0

        path = trainer._save_checkpoint(1)
        assert Path(path).exists()
        assert Path(path).suffix == ".safetensors"

        weights = trainer.backend.state_dict()
        restored = train_dgm.DGMTrainer(
            dataset, max_steps=1, batch_size=1, backend="numpy",
            d_model=8, d_ff=16, num_layers=1, num_heads=2, max_seq_len=8,
        )
        restored.load_checkpoint(path)
        for key, value in weights.items():
            # The checkpoint is float32; the fallback works in float64.
            assert numpy.allclose(
                restored.backend.state_dict()[key], value, rtol=1e-6, atol=1e-6
            )

    def test_rust_and_numpy_losses_are_comparably_scaled(self):
        """Both backends return mean per-token NLL, not a sum."""
        if not RUST_BINDINGS_AVAILABLE:
            pytest.skip("Rust bindings required")

        rust = RustGenerationModel(**SMALL, seed=0)
        token_ids, targets, mask = _batch()
        rust_loss, _ = rust.eval_loss(token_ids, targets, mask)

        numpy_backend = train_dgm.NumpyModelBackend(**SMALL, seed=0)
        np_loss, np_tokens = numpy_backend.eval_loss(token_ids, targets, mask)

        # Different architectures/initialisations, but both are means over the
        # same three tokens, so they must be on the same scale (not 3x apart).
        assert np_tokens == 3
        assert 0.5 < rust_loss / np_loss < 2.0

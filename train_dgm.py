"""
Training pipeline for Darwin Gödel Machine using Qyrou's reasoning-corpus-4K-5M-v1 dataset.

The training loop is REAL, not simulated:

- A byte-level tokenizer turns dataset text into token id sequences.
- A real language model (Tensor-Engine Rust transformer backend, with a
  pure-Python/numpy fallback) computes logits for next-byte prediction.
- Cross-entropy loss is computed from those logits and backpropagated with
  real autograd; the Adam optimizer actually updates real model weights.
- Validation loss / perplexity are computed from real forward passes.
- Checkpoints serialize the actual learned weights to SafeTensors
  (`.safetensors`) with sidecar JSON metadata, and can be resumed with
  ``--resume``.

Integrates:
- HuggingFace streaming data loader (reasoning-corpus-4K-5M-v1)
- Neurotransmitter-modulated training loop (dopamine, serotonin, ATP, boredom)
- Wavefunction-driven state updates on T⁹
- Neuroplastic Transformer attention with phase interference
- Real model weight checkpointing

Usage:
    python train_dgm.py --dataset Qyrou/reasoning-corpus-4K-5M-v1 --max-steps 10000 --batch-size 4 --lr 3e-4

Quick smoke test (synthetic data, no network):
    python train_dgm.py --quick-test --max-steps 50 --batch-size 4
"""

import os
import sys
import json
import time
import math
import hashlib
import random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Iterator

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    np = None
    NUMPY_AVAILABLE = False

# SafeTensors serialization for checkpoints (the format the Tensor-Engine
# Rust side reads/writes via its `safe_tensors` feature).
try:
    from safetensors.numpy import save_file as _st_save_file
    from safetensors.numpy import load_file as _st_load_file
    SAFETENSORS_AVAILABLE = True
except ImportError:  # pragma: no cover
    _st_save_file = None
    _st_load_file = None
    SAFETENSORS_AVAILABLE = False

# Try to import dataset loading utilities
try:
    import ssl

    try:
        import certifi
    except ImportError:
        certifi = None

    # Windows/conda workaround: aiohttp builds ssl.create_default_context() at import
    # time, which re-encodes the Windows cert store through the cadata path. With
    # python 3.11 + conda openssl 3.5 that path is broken and raises
    # "[ASN1: NOT_ENOUGH_DATA] not enough data". Fall back to loading a CA bundle
    # from disk (cafile) when the default path fails.
    _orig_load_default_certs = ssl.SSLContext.load_default_certs

    def _safe_load_default_certs(self, purpose=ssl.Purpose.SERVER_AUTH):
        try:
            _orig_load_default_certs(self, purpose)
        except ssl.SSLError:
            if certifi is not None:
                self.load_verify_locations(cafile=certifi.where())
            else:
                self.set_default_verify_paths()

    ssl.SSLContext.load_default_certs = _safe_load_default_certs

    from datasets import load_dataset  # type: ignore[import-untyped]
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False
except Exception as e:
    print(f"Warning: Could not use datasets library ({e}). Using synthetic data fallback.")
    DATASETS_AVAILABLE = False


# ─── DGM Internal Modules ─────────────────────────────────────────────────

sys.path.insert(0, str(Path(__file__).parent / "src"))

from wavefunction import WavefunctionState, UfieSolver, HamiltonianEnergyTracker
from npt_attention import NeuroplasticTransformerBlock
from neurotransmitters import (
    AutonomousBehavioralLoop,
)

# ─── Model Backend Selection ───────────────────────────────────────────────

RUST_BACKEND_AVAILABLE = False
try:  # Prefer the DGM PyO3 bindings (re-export Tensor-Engine classes)
    import dgm_engine as _te
    RUST_BACKEND_AVAILABLE = True
except ImportError:
    try:
        import tensor_engine as _te
        RUST_BACKEND_AVAILABLE = True
    except ImportError:
        _te = None

if not NUMPY_AVAILABLE and not RUST_BACKEND_AVAILABLE:  # pragma: no cover
    raise ImportError(
        "train_dgm.py requires either the Tensor-Engine Rust bindings "
        "(dgm_engine/tensor_engine) or numpy for the training backend."
    )


# ─── Dataset Loading & Formatting ──────────────────────────────────────────

@dataclass
class ReasoningSample:
    """A single reasoning sample from the corpus."""

    repo_id: str = ""
    tok_len: int = 0
    user: str = ""
    thought_trace: str = ""
    assistant: str = ""
    chatml: str = ""

    @property
    def estimated_tokens(self) -> int:
        return self.tok_len

    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "ReasoningSample":
        """Create a ReasoningSample from a HuggingFace dataset row."""
        return cls(
            repo_id=row.get("repo_id", ""),
            tok_len=row.get("tok_len", 0),
            user=row.get("user", ""),
            thought_trace=row.get("thought_trace", ""),
            assistant=row.get("assistant", ""),
            chatml=row.get("ChatML", ""),
        )


class SyntheticDataset:
    """Fallback dataset when HuggingFace datasets library is unavailable.

    Generates synthetic reasoning samples with realistic structure.
    """

    def __init__(self, num_samples: int = 1000):
        self.num_samples = num_samples
        self._samples: List[Dict[str, Any]] = []
        self._generate()

    def _generate(self) -> None:
        """Generate synthetic reasoning samples."""
        prompts = [
            "What is the result of computation {0}?",
            "Solve for x in equation {0}.",
            "Explain concept number {0} in simple terms.",
            "Given input {0}, what output do you expect?",
            "Calculate the optimal value for parameter {0}.",
        ]

        thoughts = [
            "Step 1: Analyze input. Step 2: Apply transformation. Step 3: Verify result.",
            "First, identify pattern. Second, compute intermediate values. Finally, synthesize answer.",
            "Begin by examining structure. Break into subproblems. Combine results carefully.",
        ]

        answers = [
            "The answer to computation {0} is {1}.",
            "After analysis, the optimal value for {0} is {1}.",
            "Based on reasoning, the solution is {0}.",
        ]

        self._samples = []
        for idx in range(self.num_samples):
            prompt_template = random.choice(prompts)
            thought = random.choice(thoughts)
            answer_template = random.choice(answers)

            prompt_str = prompt_template.format(idx) if "{0}" in prompt_template else prompt_template
            answer_str = answer_template.format(idx, (idx * 7 + 3) % 100) if "{0}" in answer_template else answer_template

            formatted = (
                f"<|user|>\n{prompt_str}"
                f"<|assistant|>\n< think>{thought}< /think>{answer_str}"
            )

            self._samples.append({
                "text": formatted,
                "original_tok_len": len(formatted.split()),
                "repo_id": "synthetic",
                "user": prompt_str,
                "assistant": answer_str,
                "thought_trace": thought.replace("<|user|>\n", "").replace("<|assistant|>", ""),
            })

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        """Iterate with reshuffling at each epoch."""
        indices = list(range(len(self._samples)))

        while True:  # Infinite loop for continuous training
            shuffled_indices = indices[:]
            random.shuffle(shuffled_indices)

            for idx in shuffled_indices:
                yield self._samples[idx]


class ReasoningDataset:
    """Streaming HuggingFace dataset loader for reasoning-corpus-4K-5M-v1.

    Provides filtered, formatted, and optionally sharded iteration over the
    68GB reasoning corpus (~3.6M high-quality reasoning traces).
    """

    DATASET_ID = "Qyrou/reasoning-corpus-4K-5M-v1"
    VALID_FIELDS = ("user", "thought_trace", "assistant", "ChatML")

    def __init__(
        self,
        dataset_id: str = DATASET_ID,
        split: str = "train",
        streaming: bool = True,
        min_tok_len: int = 128,
        max_tok_len: int = 4096,
        shuffle_buffer: int = 4096,
        seed: int = 42,
    ):
        self.dataset_id = dataset_id
        self.split = split
        self.streaming = streaming
        self.min_tok_len = min_tok_len
        self.max_tok_len = max_tok_len
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed

        # Dataset handle (populated at load)
        self._dataset = None

    def load(self, token: Optional[str] = None) -> Any:
        """Load the dataset from HuggingFace."""
        if not DATASETS_AVAILABLE:
            # When datasets library is unavailable, use synthetic data fallback
            self._dataset = SyntheticDataset()
            return self._dataset

        try:
            hf_dataset = load_dataset(
                self.dataset_id,
                split=self.split,
                streaming=self.streaming,
                token=token,
            )

            # Apply filters
            filtered = hf_dataset.filter(self._valid_row_fn)

            # Shuffle with buffer (streaming-compatible)
            if self.shuffle_buffer > 0:
                filtered = filtered.shuffle(seed=self.seed, buffer_size=self.shuffle_buffer)

            self._dataset = filtered
            return self._dataset
        except Exception as e:
            print(f"Warning: Could not load HF dataset ({e}). Falling back to synthetic data.")
            self._dataset = SyntheticDataset()
            return self._dataset

    def _valid_row_fn(self, row: Dict[str, Any]) -> bool:
        """Validate that a row meets minimum quality thresholds."""
        user_text = (row.get("user", "") or "").strip()
        assistant_text = (row.get("assistant", "") or "").strip()
        tok_len = row.get("tok_len", 0)

        return (
            len(user_text) >= 10           # At least a minimal prompt
            and len(assistant_text) >= 20   # At least a minimal answer
            and self.min_tok_len <= tok_len <= self.max_tok_len
        )

    def format_sample(self, row: Dict[str, Any], mode: str = "reasoning") -> str:
        """Format a reasoning sample for training.

        Modes:
            - "reasoning": Includes thought_trace + assistant answer
            - "answer_only": Assistant response only (standard SFT)
            - "chatml": Uses preformatted ChatML field directly

        Returns formatted training text.
        """
        row_obj = ReasoningSample.from_row(row)

        if mode == "chatml" and row_obj.chatml:
            return row_obj.chatml

        elif mode == "answer_only":
            return f"<|user|>\n{row_obj.user.strip()}<|assistant|>\n{row_obj.assistant.strip()}"

        else:  # reasoning (default)
            return (
                f"<|user|>\n{row_obj.user.strip()}<|assistant|>\n"
                f"<think>\n{row_obj.thought_trace.strip()}\n</think>\n"
                f"{row_obj.assistant.strip()}"
            )

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        """Iterate over the dataset yielding formatted samples."""
        if self._dataset is None:
            self.load()

        for row in self._dataset:
            try:
                text = self.format_sample(row, mode="reasoning")
                tok_len = row.get("tok_len", 0)

                yield {
                    "text": text,
                    "tokens": len(text.split()),  # Approximate token count
                    "original_tok_len": tok_len,
                    "repo_id": row.get("repo_id", ""),
                }
            except (KeyError, AttributeError):
                continue


# ─── Tokenizer ────────────────────────────────────────────────────────────

class InMemoryDataset:
    """In-memory dataset used by the quick-test paths.

    Iterates the provided samples forever (so training never exhausts it) and
    load() is a no-op, avoiding any HuggingFace network access.
    """

    dataset_id = "in-memory-samples"

    def __init__(self, samples: List[Dict[str, Any]]):
        self._samples = list(samples)

    def load(self, token: Optional[str] = None) -> "InMemoryDataset":
        return self

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        while True:
            for sample in self._samples:
                yield sample


class ByteTokenizer:
    """Deterministic byte-level tokenizer.

    Every byte value 0..255 is its own token id; byte 256 is the padding id.
    Any UTF-8 text can be encoded/decoded without a vocabulary file, so the
    training and validation splits always share the same vocabulary.
    """

    PAD = 256
    VOCAB_SIZE = 257

    @staticmethod
    def encode(text: str, max_len: int) -> List[int]:
        """Encode text to a fixed-length list of byte ids (right-padded)."""
        raw = list(text.encode("utf-8", errors="replace"))[:max_len]
        if len(raw) < max_len:
            raw = raw + [ByteTokenizer.PAD] * (max_len - len(raw))
        return raw

    @staticmethod
    def decode(ids: List[int]) -> str:
        """Decode a list of byte ids back to text (padding stripped)."""
        return bytes(i for i in ids if i != ByteTokenizer.PAD).decode("utf-8", errors="replace")


# ─── Model Backends (real forward / real gradients) ───────────────────────

class RustModelBackend:
    """Real language model on the Tensor-Engine Rust autograd backend.

    Architecture: byte-embedding -> N TransformerBlocks -> output projection.
    Loss is real cross-entropy over next-byte prediction, backpropagated with
    the Rust autograd engine, and Adam really updates the model weights.

    NOTE: the softmax-backward overflow (the engine previously passed the raw
    causal-mask logits to the backend as if they were softmax probabilities,
    injecting gradients proportional to mask^2) is fixed in the rebuilt
    binary.  Multi-layer training on the Rust backend is numerically stable.
    """

    def __init__(
        self,
        vocab_size: int = ByteTokenizer.VOCAB_SIZE,
        d_model: int = 64,
        d_ff: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        max_seq_len: int = 128,
        lr: float = 3e-4,
        input_scale: float = 1.0,
    ):
        te = _te
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.lr = lr
        self.input_scale = input_scale

        self.embed = te.Linear(vocab_size, d_model, False)
        self.blocks = [te.TransformerBlock(d_model, d_ff, num_heads) for _ in range(num_layers)]
        self.proj = te.Linear(d_model, vocab_size, True)

        self._optimizer = te.Adam(lr, 0.9, 0.999, 1e-8)
        self._optim_step = 0

        # Precompute sinusoidal positional encodings [1, max_seq_len, d_model]
        self._pe_flat: List[float] = []
        for pos in range(max_seq_len):
            for d in range(d_model):
                freq = pos / (10000.0 ** (2 * (d // 2) / d_model))
                self._pe_flat.append(math.sin(freq) if d % 2 == 0 else math.cos(freq))

        self._params = list(self.embed.parameters())
        for blk in self.blocks:
            self._params.extend(blk.parameters())
        self._params.extend(self.proj.parameters())

    # ── construction helpers ──────────────────────────────────────────────

    def _onehot(self, indices: List[int], n_classes: int) -> Any:
        data = [0.0] * (len(indices) * n_classes)
        for i, ix in enumerate(indices):
            data[i * n_classes + ix] = 1.0
        return _te.Tensor(data, [len(indices), n_classes])

    # ── forward ───────────────────────────────────────────────────────────

    def forward(self, token_ids: List[List[int]]) -> Any:
        """Forward pass -> logits tensor [B, max_seq_len, vocab_size]."""
        B = len(token_ids)
        S = self.max_seq_len
        D = self.d_model

        flat = [t for row in token_ids for t in row]
        x = self.embed.forward(self._onehot(flat, self.vocab_size)).reshape([B, S, D])
        pe = _te.Tensor(self._pe_flat * B, [B, S, D])
        x = x.add(pe)
        # Optional input scaling (legacy overflow workaround; default 1.0).
        if self.input_scale != 1.0:
            x = x.mul(_te.Tensor([self.input_scale], [1]))

        for blk in self.blocks:
            x = blk.forward(x)

        logits = self.proj.forward(x.reshape([B * S, D])).reshape([B, S, self.vocab_size])
        return logits

    # ── loss / gradients ──────────────────────────────────────────────────

    def _build_loss(self, token_ids: List[List[int]], targets: List[List[int]],
                    mask: List[List[float]]) -> Tuple[Any, float]:
        """Build the cross-entropy loss tensor (real autograd graph)."""
        B = len(token_ids)
        S = self.max_seq_len
        V = self.vocab_size

        logits = self.forward(token_ids)
        log_probs = logits.log_softmax(2).reshape([B * S, V])

        tgt_flat = [t for row in targets for t in row]
        onehot_t = self._onehot(tgt_flat, V)

        # Expand the per-token mask to [B*S, V] so masked positions contribute
        # zero to the loss AND receive zero gradient.
        mask_flat = [1.0 if m else 0.0 for row in mask for m in row]
        mask_filled = [v for r in range(B * S) for v in (mask_flat[r] for _ in range(V))]

        n_tokens = sum(mask_flat)
        denom = max(1.0, float(n_tokens))
        # Cross-entropy: -sum(log_probs * onehot * mask) / n_tokens.  log_softmax
        # returns non-positive values, so the accumulated sum must be negated.
        loss_t = (
            log_probs.mul(onehot_t)
            .mul(_te.Tensor(mask_filled, [B * S, V]))
            .sum()
            .neg()
            .div(_te.Tensor([denom], [1]))
        )
        loss_value = float(loss_t.get_data()[0])
        return loss_t, loss_value

    def loss_and_backward(self, token_ids: List[List[int]], targets: List[List[int]],
                          mask: List[List[float]]) -> Tuple[float, float, int]:
        """Real loss + backward. Returns (loss, grad_norm, tokens_used)."""
        loss_t, loss_value = self._build_loss(token_ids, targets, mask)
        loss_t.backward()

        grad_norm_sq = 0.0
        for p in self._params:
            g = p.grad()
            if g:
                grad_norm_sq += sum(x * x for x in g)
        grad_norm = math.sqrt(grad_norm_sq)

        n_tokens = sum(1.0 if m else 0.0 for row in mask for m in row)
        return loss_value, grad_norm, int(n_tokens)

    def eval_loss(self, token_ids: List[List[int]], targets: List[List[int]],
                  mask: List[List[float]]) -> Tuple[float, int]:
        """Forward-only loss (no gradient). Returns (loss, tokens_used)."""
        _, loss_value = self._build_loss(token_ids, targets, mask)
        n_tokens = sum(1.0 if m else 0.0 for row in mask for m in row)
        return loss_value, int(n_tokens)

    def step(self, lr: float) -> None:
        """Real Adam step over real gradients, then zero the gradients."""
        self._optimizer.lr = float(lr)
        self._optimizer.step(self._params)
        self._optimizer.zero_grad(self._params)
        self._optim_step += 1

    def predict_next(self, window: List[int], temperature: float = 0.8) -> int:
        """Sample the next byte id from the real model output."""
        # Left-pad/truncate the window to exactly max_seq_len for one forward pass.
        window = list(window[-self.max_seq_len:])
        if len(window) < self.max_seq_len:
            window = [ByteTokenizer.PAD] * (self.max_seq_len - len(window)) + window

        logits = self.forward([window])
        data = logits.get_data()
        last_logits = data[-self.vocab_size:]

        if temperature <= 0.0:
            return int(max(range(self.vocab_size), key=lambda v: last_logits[v]))
        logits_t = [x / temperature for x in last_logits]
        m = max(logits_t)
        exps = [math.exp(x - m) for x in logits_t]
        total = sum(exps)
        probs = [e / total for e in exps]
        return self._sample_from(probs)

    @staticmethod
    def _sample_from(probs: List[float]) -> int:
        r = random.random()
        acc = 0.0
        for i, p in enumerate(probs):
            acc += p
            if r <= acc:
                return i
        return len(probs) - 1

    # ── introspection / checkpointing ─────────────────────────────────────

    def parameters(self) -> Dict[str, Any]:
        if not NUMPY_AVAILABLE:
            return {f"p{i}": list(p.get_data()) for i, p in enumerate(self._params)}
        return {f"p{i}": np.asarray(p.get_data(), dtype=np.float32) for i, p in enumerate(self._params)}

    def num_parameters(self) -> int:
        return sum(len(p.get_data()) for p in self._params)

    def load_parameters(self, state: Dict[str, Any]) -> None:
        """Restore weights from a checkpoint dict (keys ``p0..pN``).

        Must be called on a model built with the same architecture (d_model,
        d_ff, num_layers, num_heads, max_seq_len, vocab_size) as the checkpoint.
        """
        if len(state) != len(self._params):
            raise ValueError(
                f"checkpoint has {len(state)} tensors but model has {len(self._params)}"
            )
        for i, p in enumerate(self._params):
            key = f"p{i}"
            if key not in state:
                raise KeyError(f"checkpoint is missing tensor '{key}'")
            p.set_data([float(v) for v in state[key]])

    @property
    def optimizer_step(self) -> int:
        return self._optim_step


class NumpyModelBackend:
    """Real fallback language model in pure numpy (float64).

    Architecture: byte-embedding + positional encoding -> N decoder blocks
    (causal multi-head self-attention, layer norm, ReLU FFN, residuals) ->
    final layer norm -> output projection.  The forward pass is an exact
    transformer; the backward pass is derived analytically (no autograd
    library), and Adam really updates the weights.  Being float64 it is
    numerically robust for multi-layer stacks.
    """

    def __init__(
        self,
        vocab_size: int = ByteTokenizer.VOCAB_SIZE,
        d_model: int = 64,
        d_ff: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        max_seq_len: int = 128,
        lr: float = 3e-4,
        seed: int = 0,
    ):
        if not NUMPY_AVAILABLE:
            raise ImportError("NumpyModelBackend requires numpy.")
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.max_seq_len = max_seq_len
        self.lr = lr

        D, ff, V, S = d_model, d_ff, vocab_size, max_seq_len
        s_d = 1.0 / math.sqrt(D)
        s_ff = 1.0 / math.sqrt(ff)
        s_e = 1.0 / math.sqrt(V)

        params: Dict[str, np.ndarray] = {
            "W_e": rng.uniform(-s_e, s_e, (V, D)),
        }
        for l in range(num_layers):
            params.update({
                f"W_q_{l}": rng.uniform(-s_d, s_d, (D, D)),
                f"W_k_{l}": rng.uniform(-s_d, s_d, (D, D)),
                f"W_v_{l}": rng.uniform(-s_d, s_d, (D, D)),
                f"W_o_{l}": rng.uniform(-s_d, s_d, (D, D)),
                f"g1_{l}": np.ones(D),
                f"b1_{l}": np.zeros(D),
                f"W_f1_{l}": rng.uniform(-s_d, s_d, (D, ff)),
                f"b_f1_{l}": np.zeros(ff),
                f"W_f2_{l}": rng.uniform(-s_ff, s_ff, (ff, D)),
                f"b_f2_{l}": np.zeros(D),
                f"g2_{l}": np.ones(D),
                f"b2_{l}": np.zeros(D),
            })
        params["g_fin"] = np.ones(D)
        params["b_fin"] = np.zeros(D)
        params["W_out"] = rng.uniform(-s_d, s_d, (D, V))
        params["b_out"] = np.zeros(V)

        self.params: Dict[str, np.ndarray] = params
        self._moments = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._velocities = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._optim_step = 0
        self._grads: Dict[str, np.ndarray] = {}

        # Precompute sinusoidal positional encodings [S, D] and causal mask [S, S]
        pe = np.zeros((S, D), dtype=np.float64)
        for pos in range(S):
            for d in range(D):
                freq = pos / (10000.0 ** (2 * (d // 2) / D))
                pe[pos, d] = math.sin(freq) if d % 2 == 0 else math.cos(freq)
        self._pe = pe
        self._mask = np.tril(np.ones((S, S), dtype=bool))

    # ── low-level building blocks ────────────────────────────────────────

    @staticmethod
    def _ln_forward(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5):
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        xhat = (x - mu) / np.sqrt(var + eps)
        return xhat * g + b, (xhat, mu, var)

    @staticmethod
    def _ln_backward(dy: np.ndarray, x: np.ndarray, g: np.ndarray, b: np.ndarray,
                     xhat: np.ndarray, mu: np.ndarray, var: np.ndarray, eps: float = 1e-5):
        inv_std = 1.0 / np.sqrt(var + eps)
        dgamma = (dy * xhat).sum(axis=(0, 1))
        dbeta = dy.sum(axis=(0, 1))
        dxhat = dy * g
        dx = inv_std * (
            dxhat
            - dxhat.mean(axis=-1, keepdims=True)
            - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
        )
        return dx, dgamma, dbeta

    def _to_heads(self, x: np.ndarray) -> np.ndarray:
        B, S, D = x.shape
        return x.reshape(B, S, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

    def _from_heads(self, x: np.ndarray) -> np.ndarray:
        B, H, S, dh = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, S, H * dh)

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        m = z.max(axis=-1, keepdims=True)
        e = np.exp(z - m)
        return e / e.sum(axis=-1, keepdims=True)

    # ── forward ───────────────────────────────────────────────────────────

    def _forward_np(self, token_ids: List[List[int]]):
        B = len(token_ids)
        S = self.max_seq_len
        D = self.d_model
        ff = self.d_ff
        P = self.params

        ids = np.asarray(token_ids, dtype=np.int64)
        x = P["W_e"][ids]                     # [B, S, D]
        x = x + self._pe[:S]                  # [B, S, D]

        layers = []
        for l in range(self.num_layers):
            Wq, Wk, Wv, Wo = P[f"W_q_{l}"], P[f"W_k_{l}"], P[f"W_v_{l}"], P[f"W_o_{l}"]
            Wf1, bf1, Wf2, bf2 = P[f"W_f1_{l}"], P[f"b_f1_{l}"], P[f"W_f2_{l}"], P[f"b_f2_{l}"]

            x_in = x
            h, (xhat1, mu1, var1) = self._ln_forward(x, P[f"g1_{l}"], P[f"b1_{l}"])

            q4 = self._to_heads(h @ Wq)       # [B, H, S, dh]
            k4 = self._to_heads(h @ Wk)
            v4 = self._to_heads(h @ Wv)

            z = (q4 @ k4.transpose(0, 1, 3, 2)) / math.sqrt(self.head_dim)
            z = np.where(self._mask[:S, :S][None, None], z, -1e9)
            a = self._softmax(z)              # [B, H, S, S]
            o4 = a @ v4
            o3 = self._from_heads(o4)
            o = o3 @ Wo
            x = x + o
            x_att = x

            h2, (xhat2, mu2, var2) = self._ln_forward(x, P[f"g2_{l}"], P[f"b2_{l}"])
            f_pre = h2 @ Wf1 + bf1            # [B, S, ff]
            f_relu = np.maximum(f_pre, 0.0)
            f = f_relu @ Wf2 + bf2
            x = x + f

            layers.append((x_in, h, xhat1, mu1, var1, q4, k4, v4, z, a, o4, o3,
                           x_att, h2, xhat2, mu2, var2, f_pre, f_relu))

        xh, (xhato, muo, varo) = self._ln_forward(x, P["g_fin"], P["b_fin"])
        logits = xh @ P["W_out"] + P["b_out"]  # [B, S, V]
        cache = (ids, x, xh, xhato, muo, varo, layers)
        return logits, cache

    def _compute_loss(self, token_ids: List[List[int]], targets: List[List[int]],
                      mask: List[List[float]]) -> Tuple[float, np.ndarray, int]:
        B = len(token_ids)
        S = self.max_seq_len
        logits, _ = self._forward_np(token_ids)

        tgt = np.asarray(targets, dtype=np.int64)
        msk = np.asarray(mask, dtype=np.float64)

        ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = ex / ex.sum(axis=-1, keepdims=True)
        logp = np.log(np.clip(probs, 1e-12, 1.0))
        nll = -logp[np.arange(B)[:, None], np.arange(S)[None, :], tgt]

        n_tokens = int(msk.sum())
        loss = float((nll * msk).sum() / max(n_tokens, 1))

        dlogits = probs.copy()
        dlogits[np.arange(B)[:, None], np.arange(S)[None, :], tgt] -= 1.0
        dlogits *= msk[:, :, None]
        dlogits /= max(n_tokens, 1)
        return loss, dlogits, n_tokens

    def loss_and_backward(self, token_ids: List[List[int]], targets: List[List[int]],
                          mask: List[List[float]]) -> Tuple[float, float, int]:
        """Real loss + analytically derived gradients. Returns (loss, grad_norm, tokens_used)."""
        loss, dlogits, n_tokens = self._compute_loss(token_ids, targets, mask)
        self._grads = self._backward(token_ids, dlogits)
        grad_norm = math.sqrt(sum(float((g * g).sum()) for g in self._grads.values()))
        return loss, grad_norm, n_tokens

    def eval_loss(self, token_ids: List[List[int]], targets: List[List[int]],
                  mask: List[List[float]]) -> Tuple[float, int]:
        loss, _, n_tokens = self._compute_loss(token_ids, targets, mask)
        return loss, n_tokens

    def _backward(self, token_ids: List[List[int]], dlogits: np.ndarray) -> Dict[str, np.ndarray]:
        B = len(token_ids)
        S = self.max_seq_len
        D = self.d_model
        ff = self.d_ff
        P = self.params

        ids, x_final, xh, xhato, muo, varo, layers = self._forward_np(token_ids)[1]
        grads: Dict[str, np.ndarray] = {}

        # Output projection + final layer norm
        grads["W_out"] = np.einsum("bsd,bsv->dv", xh, dlogits)
        grads["b_out"] = dlogits.sum(axis=(0, 1))
        dxh = np.einsum("bsv,dv->bsd", dlogits, P["W_out"])
        dx, grads["g_fin"], grads["b_fin"] = self._ln_backward(
            dxh, x_final, P["g_fin"], P["b_fin"], xhato, muo, varo
        )

        for l in reversed(range(self.num_layers)):
            (x_in, h, xhat1, mu1, var1, q4, k4, v4, z, a, o4, o3,
             x_att, h2, xhat2, mu2, var2, f_pre, f_relu) = layers[l]

            # FFN
            grads[f"W_f2_{l}"] = np.einsum("bsn,bsd->nd", f_relu, dx)
            grads[f"b_f2_{l}"] = dx.sum(axis=(0, 1))
            df_pre = np.einsum("bsd,nd->bsn", dx, P[f"W_f2_{l}"])
            df_relu = df_pre * (f_pre > 0.0)
            grads[f"W_f1_{l}"] = np.einsum("bsd,bsn->dn", h2, df_relu)
            grads[f"b_f1_{l}"] = df_relu.sum(axis=(0, 1))
            dh2 = np.einsum("bsn,dn->bsd", df_relu, P[f"W_f1_{l}"])

            # Second layer norm + residual skip of x_att
            dx_att, grads[f"g2_{l}"], grads[f"b2_{l}"] = self._ln_backward(
                dh2, x_att, P[f"g2_{l}"], P[f"b2_{l}"], xhat2, mu2, var2
            )
            dx_att = dx_att + dx

            # Attention output projection
            grads[f"W_o_{l}"] = np.einsum("bsi,bsj->ij", o3, dx_att)
            do3 = np.einsum("bsj,ij->bsi", dx_att, P[f"W_o_{l}"])
            do4 = self._to_heads(do3)

            # Attention core: o4 = a @ v4 ; a = softmax(z)
            da = np.einsum("bhsd,bhtd->bhst", do4, v4)
            dv = np.einsum("bhts,bhsd->bhtd", a.transpose(0, 1, 3, 2), do4)
            dz = a * (da - (a * da).sum(axis=-1, keepdims=True))
            dz = dz / math.sqrt(self.head_dim)

            dq = np.einsum("bhst,bhtd->bhsd", dz, k4)
            dk = np.einsum("bhts,bhsd->bhtd", dz.transpose(0, 1, 3, 2), q4)

            dq = self._from_heads(dq)
            dk = self._from_heads(dk)
            dv = self._from_heads(dv)

            grads[f"W_q_{l}"] = np.einsum("bsi,bsj->ij", h, dq)
            grads[f"W_k_{l}"] = np.einsum("bsi,bsj->ij", h, dk)
            grads[f"W_v_{l}"] = np.einsum("bsi,bsj->ij", h, dv)

            dh_attn = (
                np.einsum("bsj,ij->bsi", dq, P[f"W_q_{l}"])
                + np.einsum("bsj,ij->bsi", dk, P[f"W_k_{l}"])
                + np.einsum("bsj,ij->bsi", dv, P[f"W_v_{l}"])
            )

            # First layer norm + residual skip of x_in
            dx, grads[f"g1_{l}"], grads[f"b1_{l}"] = self._ln_backward(
                dh_attn, x_in, P[f"g1_{l}"], P[f"b1_{l}"], xhat1, mu1, var1
            )
            dx = dx + dx_att

        # Embedding table: grad accumulated into the rows used by each token
        dW_e = np.zeros_like(P["W_e"])
        np.add.at(dW_e, ids, dx)
        grads["W_e"] = dW_e
        return grads

    def step(self, lr: float) -> None:
        """Real Adam update using the real gradients."""
        self._optim_step += 1
        t = self._optim_step
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in self.params:
            g = self._grads[k]
            self._moments[k] = b1 * self._moments[k] + (1 - b1) * g
            self._velocities[k] = b2 * self._velocities[k] + (1 - b2) * g * g
            m_hat = self._moments[k] / (1.0 - b1 ** t)
            v_hat = self._velocities[k] / (1.0 - b2 ** t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict_next(self, window: List[int], temperature: float = 0.8) -> int:
        """Sample the next byte id from the real model output."""
        window = list(window[-self.max_seq_len:])
        if len(window) < self.max_seq_len:
            window = [ByteTokenizer.PAD] * (self.max_seq_len - len(window)) + window

        logits, _ = self._forward_np([window])
        last_logits = logits[0, -1]

        if temperature <= 0.0:
            return int(np.argmax(last_logits))
        logits_t = last_logits / temperature
        exps = np.exp(logits_t - logits_t.max())
        probs = exps / exps.sum()
        return int(np.random.choice(self.vocab_size, p=probs))

    # ── introspection / checkpointing ─────────────────────────────────────

    def parameters(self) -> Dict[str, Any]:
        return {k: v.copy() for k, v in self.params.items()}

    def num_parameters(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def load_parameters(self, state: Dict[str, Any]) -> None:
        """Restore weights from a checkpoint dict (named tensors)."""
        for k, v in state.items():
            if k not in self.params:
                raise KeyError(f"checkpoint has unexpected tensor '{k}'")
            self.params[k] = np.asarray(v, dtype=np.float64)
        self._moments = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._velocities = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._grads = {}
        self._optim_step = 0

    @property
    def optimizer_step(self) -> int:
        return self._optim_step


def build_backend(backend: str, model_config: Dict[str, Any]) -> Any:
    """Select the real model backend.

    - 'auto'  : the Tensor-Engine Rust backend when importable (the task.txt
                core ML runtime), else the pure-numpy float64 transformer.
    - 'rust'  : the Tensor-Engine Rust backend (real autograd, real Adam).
    - 'numpy' : the pure-numpy transformer (always stable, float64).
    """
    if backend == "auto":
        if RUST_BACKEND_AVAILABLE:
            backend = "rust"
        elif NUMPY_AVAILABLE:
            backend = "numpy"
        else:
            raise RuntimeError("Neither numpy nor the Rust backend is importable.")
    if backend == "rust":
        if not RUST_BACKEND_AVAILABLE:
            raise RuntimeError("Rust backend requested but dgm_engine/tensor_engine is not importable.")
        return RustModelBackend(**model_config)
    if backend == "numpy":
        if not NUMPY_AVAILABLE:
            raise RuntimeError("numpy backend requested but numpy is not installed.")
        return NumpyModelBackend(**model_config)
    raise ValueError(f"Unknown backend: {backend}")


# ─── Training State ───────────────────────────────────────────────────────

@dataclass
class TrainStepResult:
    """Result from a single training step."""

    loss: float
    gradient_norm: float
    tokens_processed: int
    lr: float
    step_number: int

    @property
    def avg_loss_per_token(self) -> float:
        return self.loss


# ─── Training Loop ────────────────────────────────────────────────────────

class DGMTrainer:
    """Main training loop orchestrator for the Darwin Gödel Machine.

    Executes REAL training: byte tokenization -> real model forward ->
    real cross-entropy loss -> real autograd backward -> real Adam update.

    The behavioral loop (dopamine/serotonin/ATP/boredom) and wavefunction
    evolution on T⁹ are driven by real training signals (loss, gradient norm,
    gradient vectors) rather than random noise.
    """

    def __init__(
        self,
        dataset: ReasoningDataset,
        max_steps: int = 10000,
        batch_size: int = 4,
        lr: float = 3e-4,
        loss_mode: str = "answer_only",
        wavefunction_dim: int = 9,
        save_interval: int = 500,
        val_interval: int = 1000,
        backend: str = "auto",
        d_model: int = 64,
        d_ff: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        max_seq_len: int = 128,
        seed: int = 0,
    ):
        self.dataset = dataset
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.lr = lr
        self.loss_mode = loss_mode
        self.wavefunction_dim = wavefunction_dim
        self.save_interval = save_interval
        self.val_interval = val_interval
        self.max_seq_len = max_seq_len

        if seed is not None:
            random.seed(seed)
            if NUMPY_AVAILABLE:
                np.random.seed(seed)

        # Real model + optimizer
        self.backend = build_backend(backend, {
            "vocab_size": ByteTokenizer.VOCAB_SIZE,
            "d_model": d_model,
            "d_ff": d_ff,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "max_seq_len": max_seq_len,
            "lr": lr,
        })
        print(f"[train] Model backend: {type(self.backend).__name__} "
              f"({self.backend.num_parameters():,} parameters)")

        # Behavioral + wavefunction subsystems (driven by real signals)
        self.behavioral_loop = AutonomousBehavioralLoop()
        self.wf_solver = UfieSolver(dimension=wavefunction_dim)
        self.energy_tracker = HamiltonianEnergyTracker(tolerance=1e-4)
        self.npt_block = NeuroplasticTransformerBlock(
            dimension=wavefunction_dim, num_heads=max(2, wavefunction_dim)
        )

        # Training state
        self._step = 0
        self._total_tokens = 0
        self._total_loss = 0.0
        self._smoothed_loss: Optional[float] = None
        self._loss_history: List[float] = []
        self._val_losses: List[float] = []

        # Initialize wavefunction state on T⁹
        amp = 1.0 / math.sqrt(wavefunction_dim)
        self.wavefunction = WavefunctionState(
            amplitudes=[[amp, amp] for _ in range(wavefunction_dim)],
            dimension=wavefunction_dim,
        )
        self.wavefunction.normalize()

    # ── data encoding ─────────────────────────────────────────────────────

    def _encode_batch(self, batch: List[Dict[str, Any]]) -> Tuple[List[List[int]], List[List[int]], List[List[float]]]:
        """Tokenize a batch and build shifted targets + loss masks.

        When loss_mode == "assistant_only", positions before the last
        ``<|assistant|>`` marker are masked out of the loss (the prompt and
        any thought trace still condition the prediction but are not scored).
        """
        S = self.max_seq_len
        token_ids: List[List[int]] = []
        targets: List[List[int]] = []
        masks: List[List[float]] = []

        for sample in batch:
            text = sample.get("text", "")
            raw = text.encode("utf-8", errors="replace")

            supervise_from = 0
            if self.loss_mode == "assistant_only":
                marker = b"<|assistant|>"
                idx = raw.rfind(marker)
                supervise_from = idx + len(marker) if idx != -1 else 0

            ids = ByteTokenizer.encode(text, S)
            token_ids.append(ids)

            tgt = [ids[i + 1] for i in range(S - 1)] + [ByteTokenizer.PAD]
            targets.append(tgt)

            # Supervise position i only when both input and target are real
            # bytes AND the predicted byte (position i+1) is inside the
            # assistant-only region.
            m = [
                1.0
                if ids[i] != ByteTokenizer.PAD
                and tgt[i] != ByteTokenizer.PAD
                and (i + 1) >= supervise_from
                else 0.0
                for i in range(S)
            ]
            masks.append(m)

        return token_ids, targets, masks

    # ── single training step ──────────────────────────────────────────────

    def train_step(self, batch: List[Dict[str, Any]]) -> TrainStepResult:
        """Execute one real training step: forward, loss, backward, Adam step."""
        self._step += 1

        token_ids, targets, masks = self._encode_batch(batch)
        loss, grad_norm, n_tokens = self.backend.loss_and_backward(token_ids, targets, masks)

        # Real reward signal: lower loss == higher reward (monotone in [0, 1]).
        reward = 1.0 / (1.0 + loss)
        novelty = min(1.0, math.log10(1.0 + grad_norm) / 12.0)

        # Behavioral loop modulates the effective learning rate.
        neuro = self.behavioral_loop.on_reward(reward, expected=0.5)
        self.behavioral_loop.on_novelty(novelty)
        eff_lr = max(1e-6, self.lr * neuro["lr_multiplier"])

        # Real gradient vectors for wavefunction driving.
        grad_vectors: List[List[float]] = []
        if isinstance(self.backend, RustModelBackend):
            for p in self.backend._params:
                g = p.grad()
                if g:
                    grad_vectors.append(list(g[:32]))
        else:
            grad_vectors = [v.flatten().tolist()[:32] for v in self.backend._grads.values()]

        # Real Adam step, then zero gradients for the next iteration.
        self.backend.step(eff_lr)

        # Wavefunction evolution driven by the real training signals.
        if self._step % 10 == 0:
            self._update_wavefunction_on_feedback(
                reward=reward, novelty=novelty, grad_norm=grad_norm, grad_vectors=grad_vectors
            )
            self.energy_tracker.update(
                self._step, self.wavefunction,
                [a[0] for a in self.wavefunction.amplitudes],
            )

        # Track real statistics.
        self._total_loss += loss
        self._total_tokens += n_tokens
        self._smoothed_loss = loss if self._smoothed_loss is None else 0.99 * self._smoothed_loss + 0.01 * loss
        self._loss_history.append(loss)

        return TrainStepResult(
            loss=loss,
            gradient_norm=grad_norm,
            tokens_processed=n_tokens,
            lr=eff_lr,
            step_number=self._step,
        )

    def _update_wavefunction_on_feedback(
        self,
        reward: float,
        novelty: float,
        grad_norm: float,
        grad_vectors: List[List[float]],
    ) -> None:
        """Evolve the wavefunction on T⁹ driven by REAL training signals.

        The perturbation amplitude is a deterministic function of the reward
        (loss improvement) and novelty (gradient magnitude), and its phase is
        steered by the actual gradient components mapped onto T⁹.
        """
        amps = self.wavefunction.amplitudes
        n = len(amps)
        scale = 0.05 * (1.0 + novelty) * max(0.0, reward)

        for i in range(n):
            drive = 0.0
            if grad_vectors:
                gv = grad_vectors[i % len(grad_vectors)]
                if len(gv):
                    drive = float(gv[0])
            drive_norm = drive / (abs(drive) + 1e-12) if drive else 0.0
            t = self._step * 0.1 + i

            amps[i][0] += scale * drive_norm * math.cos(t)
            amps[i][1] += scale * drive_norm * math.sin(t)

        self.wavefunction.normalize()

        try:
            self.wavefunction = self.wf_solver.evolve_step(self.wavefunction, dt=0.001)
        except Exception:
            pass  # Numerical edge cases in the integrator are non-fatal

    # ── evaluation ────────────────────────────────────────────────────────

    def evaluate(self, val_samples: List[Dict[str, Any]]) -> Dict[str, float]:
        """Real validation: forward-only loss on held-out samples."""
        if not val_samples:
            return {"val_loss": 0.0, "val_perplexity": 0.0}

        total_loss = 0.0
        total_tokens = 0

        for sample in val_samples[:100]:
            token_ids, targets, masks = self._encode_batch([sample])
            loss, n_tokens = self.backend.eval_loss(token_ids, targets, masks)
            total_loss += loss * n_tokens
            total_tokens += n_tokens

        avg_val_loss = total_loss / max(total_tokens, 1)

        return {
            "val_loss": avg_val_loss,
            "val_perplexity": math.exp(min(avg_val_loss, 50.0)),  # Clamp for stability
            "samples_evaluated": min(len(val_samples), 100),
            "npt_phase_coherence": self._npt_probe(),
        }

    def _npt_probe(self) -> float:
        """Neuroplastic attention probe over the real wavefunction state."""
        q = [[a[0], a[1]] for a in self.wavefunction.amplitudes]
        k = [[a[0], a[1]] for a in self.wavefunction.amplitudes]
        v = [[a[0]] for a in self.wavefunction.amplitudes]
        if not q:
            return 0.0
        result = self.npt_block.compute_attention_with_plasticity(
            query=q, keys=k, values=v, temperature=1.0, plasticity_enabled=False
        )
        return float(result.get("phase_coherence", 0.0))

    # ── generation (proves real learning) ────────────────────────────────

    def generate(self, prompt: str, max_new_bytes: int = 64, temperature: float = 0.8) -> str:
        """Greedy/temperature sampling from the real model."""
        prompt_ids = ByteTokenizer.encode(prompt, self.max_seq_len)
        if ByteTokenizer.PAD in prompt_ids:
            prompt_ids = [i for i in prompt_ids if i != ByteTokenizer.PAD]

        seq = list(prompt_ids)
        for _ in range(max_new_bytes):
            nxt = self.backend.predict_next(seq, temperature=temperature)
            if nxt == ByteTokenizer.PAD:
                break
            seq.append(nxt)

        return ByteTokenizer.decode(seq)

    # ── main loop ─────────────────────────────────────────────────────────

    def run(self) -> Dict[str, Any]:
        """Execute the full (real) training loop."""
        print("=" * 60)
        print("DARWIN GÖDEL MACHINE - REASONING CORPUS TRAINING")
        print("=" * 60)
        print(f"Dataset: {self.dataset.dataset_id}")
        print(f"Max steps: {self.max_steps}")
        print(f"Batch size: {self.batch_size}")
        print(f"Learning rate: {self.lr}")
        print(f"Loss mode: {self.loss_mode}")
        print(f"Backend: {type(self.backend).__name__}")
        print(f"Wavefunction dimension: {self.wavefunction_dim}")
        print("=" * 60)

        # Load dataset
        print("\nLoading dataset...")
        start_time = time.time()

        self.dataset.load()
        data_iter = iter(self.dataset)

        # Collect some validation samples upfront
        val_samples = []
        for i in range(100):
            try:
                row = next(data_iter)
                val_samples.append({"text": row["text"]})
            except StopIteration:
                break

        load_time = time.time() - start_time
        print(f"Dataset ready in {load_time:.2f}s ({len(val_samples)} validation samples)")

        # Training loop — iterate until we've executed max_steps batches
        total_samples_needed = self.max_steps * self.batch_size
        sample_count = 0

        batch = []
        step_start = time.time()

        while sample_count < total_samples_needed:
            try:
                sample = next(data_iter)
                batch.append(sample)
                sample_count += 1

                if len(batch) >= self.batch_size:
                    # Execute a real training step
                    result = self.train_step(batch)
                    batch = []

                    # Log progress
                    if self._step % max(1, self.max_steps // 10) == 0 or self._step <= 1:
                        elapsed = time.time() - step_start
                        avg_loss_so_far = self._total_loss / max(self._step, 1)
                        speed = self._step / max(elapsed, 0.001) if elapsed > 0 else 0

                        print(f"Batch {self._step}/{self.max_steps} | "
                              f"Avg Loss: {avg_loss_so_far:.4f} | "
                              f"GradNorm: {result.gradient_norm:.3e} | "
                              f"LR: {result.lr:.2e} | "
                              f"Tokens: {result.tokens_processed} | "
                              f"Speed: {speed:.1f} batches/sec")

                        step_start = time.time()

                    # Validation every val_interval batches
                    if self._step % self.val_interval == 0 and val_samples:
                        val_metrics = self.evaluate(val_samples)
                        self._val_losses.append(val_metrics["val_loss"])
                        print(f"Batch {self._step} | Val Loss: {val_metrics['val_loss']:.4f} | "
                              f"Val Perplexity: {val_metrics['val_perplexity']:.2f} | "
                              f"NPT Coherence: {val_metrics['npt_phase_coherence']:.4f}")

                    # Save checkpoint at save_interval batches (real weights)
                    if self._step % self.save_interval == 0:
                        self._save_checkpoint(self._step)

            except StopIteration:
                # Dataset exhausted — restart with a fresh epoch
                print(f"\nDataset epoch complete. Restarting at batch {self._step}...")
                self.dataset.load()
                data_iter = iter(self.dataset)

                if batch:
                    result = self.train_step(batch)
                    batch = []

        # Final evaluation and summary
        final_metrics = {
            "total_steps": self._step,
            "total_tokens_processed": self._total_tokens,
            "final_avg_loss": self._total_loss / max(self._step, 1),
            "final_avg_loss_per_token": self._total_loss / max(self._total_tokens, 1),
            "wavefunction_state": self.wavefunction.amplitudes[:3],
            "optimizer_step": self.backend.optimizer_step,
        }

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"Total steps: {self._step}")
        print(f"Total tokens processed: {self._total_tokens:,}")
        print(f"Final average loss: {self._total_loss / max(self._step, 1):.4f}")
        print(f"Final average loss/token: {self._total_loss / max(self._total_tokens, 1):.4f}")

        return final_metrics

    # ── checkpointing ─────────────────────────────────────────────────────

    def _save_checkpoint(self, step: int) -> str:
        """Save the REAL learned weights (SafeTensors) plus training metadata."""
        checkpoint_dir = Path("data/checkpoints")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        weights_path = checkpoint_dir / f"checkpoint_step_{step}.safetensors"
        meta_path = checkpoint_dir / f"checkpoint_step_{step}.json"

        weights = self.backend.parameters()
        if SAFETENSORS_AVAILABLE:
            st = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
            _st_save_file(st, str(weights_path))
        elif NUMPY_AVAILABLE:  # pragma: no cover
            np.savez(weights_path.with_suffix(".npz"), **{k: np.asarray(v, dtype=np.float32) for k, v in weights.items()})
            weights_path = weights_path.with_suffix(".npz")
        else:  # pragma: no cover
            json.dump({k: list(v) for k, v in weights.items()}, open(weights_path.with_suffix(".json"), "w"))
            weights_path = weights_path.with_suffix(".json")

        metadata = {
            "step": step,
            "avg_loss": self._total_loss / max(self._step, 1),
            "backend": type(self.backend).__name__,
            "optimizer_step": self.backend.optimizer_step,
            "total_tokens": self._total_tokens,
            "loss_mode": self.loss_mode,
            "max_seq_len": self.max_seq_len,
            "vocab_size": ByteTokenizer.VOCAB_SIZE,
            "wavefunction_dim": self.wavefunction_dim,
            "wavefunction_state": self.wavefunction.amplitudes,
            "d_model": self.backend.d_model,
            "d_ff": self.backend.d_ff,
            "num_layers": self.backend.num_layers,
            "num_heads": self.backend.num_heads,
        }
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"\nCheckpoint saved at step {step} (weights: {weights_path})")
        return str(weights_path)

    def load_checkpoint(self, path: str) -> Dict[str, Any]:
        """Load REAL learned weights from a SafeTensors checkpoint.

        Also loads the matching JSON metadata when present and seeds the
        wavefunction with the checkpoint's amplitude snapshot.
        """
        ckpt = Path(path)
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

        if ckpt.suffix == ".safetensors" and SAFETENSORS_AVAILABLE:
            state = _st_load_file(str(ckpt))
            state = {k: np.asarray(v, dtype=np.float32) for k, v in state.items()}
        elif ckpt.suffix == ".npz" and NUMPY_AVAILABLE:  # pragma: no cover
            state = dict(np.load(ckpt))
        else:  # pragma: no cover
            with open(ckpt) as f:
                state = json.load(f)

        self.backend.load_parameters(state)

        meta: Dict[str, Any] = {}
        meta_path = ckpt.with_suffix(".json")
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)

        if "wavefunction_state" in meta:
            try:
                amps = [[float(a[0]), float(a[1])] for a in meta["wavefunction_state"]]
                if len(amps) == self.wavefunction_dim:
                    self.wavefunction = WavefunctionState(amplitudes=amps, dimension=self.wavefunction_dim)
                    self.wavefunction.normalize()
            except Exception:
                pass

        print(f"Checkpoint loaded from {ckpt} (backend weights restored)")
        return meta


# ─── Quick Test Training Script ──────────────────────────────────────────

def run_quick_test(
    num_samples: int = 500,
    max_steps: int = 100,
    batch_size: int = 4,
    dataset_id: str = "Qyrou/reasoning-corpus-4K-5M-v1",
    backend: str = "auto",
) -> Dict[str, Any]:
    """Run quick training test to verify pipeline end-to-end.

    Uses a small sample of the dataset for fast validation before
    running full-scale training.
    """
    print(f"\n{'='*60}")
    print(f"QUICK TEST: Training on {num_samples} samples from {dataset_id}")
    print(f"{'='*60}\n")

    # Load dataset and sample for quick test
    if not DATASETS_AVAILABLE:
        print("datasets library not available - generating synthetic samples")
        return run_synthetic_test(num_samples, max_steps, batch_size, backend=backend)

    try:
        from datasets import load_dataset

        # Stream a small sample for testing
        hf_dataset = load_dataset(dataset_id, split="train", streaming=True)

        ds = ReasoningDataset(dataset_id=dataset_id)
        samples = []
        count = 0
        for row in hf_dataset:
            user = (row.get("user", "") or "").strip()
            assistant = (row.get("assistant", "") or "").strip()
            tok_len = row.get("tok_len", 0)

            if len(user) >= 10 and len(assistant) >= 20 and tok_len > 0:
                formatted = ds.format_sample(row, mode="answer_only")
                samples.append({"text": formatted, "original_tok_len": tok_len})
                count += 1

                if count >= num_samples:
                    break

        print(f"Collected {count} samples from HuggingFace dataset")

    except Exception as e:
        print(f"Could not load HuggingFace dataset: {e}")
        return run_synthetic_test(num_samples, max_steps, batch_size, backend=backend)

    # Create training config using collected samples
    trainer = DGMTrainer(
        dataset=InMemoryDataset(samples),
        max_steps=max_steps,
        batch_size=batch_size,
        lr=3e-4,
        loss_mode="answer_only",
        backend=backend,
        max_seq_len=128,
    )

    # Run training
    result = trainer.run()

    print(f"\n{'='*60}")
    print("QUICK TEST COMPLETE")
    print(f"{'='*60}\n")

    return result


def run_synthetic_test(
    num_samples: int = 500,
    max_steps: int = 100,
    batch_size: int = 4,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Run training with synthetic reasoning data when HF dataset is unavailable."""
    print("Generating synthetic reasoning samples...")

    synthetic_samples = []
    for i in range(num_samples):
        prompt = f"What is the result of computation {i+1}?"
        thought = f"Step 1: Identify input {i}. Step 2: Apply transformation. Step 3: Verify."
        answer = f"The answer to computation {i+1} is {(i * 7 + 3) % 100}."

        formatted = f"<|user|>\n{prompt}<|assistant|>\n<think>{thought}</think>{answer}"
        synthetic_samples.append({
            "text": formatted,
            "original_tok_len": len(formatted.split()),
        })

    trainer = DGMTrainer(
        dataset=InMemoryDataset(synthetic_samples),
        max_steps=max_steps,
        batch_size=batch_size,
        lr=3e-4,
        loss_mode="answer_only",
        backend=backend,
        max_seq_len=128,
    )

    result = trainer.run()

    return result


# ─── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train DGM on reasoning-corpus-4K-5M-v1 dataset"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="Qyrou/reasoning-corpus-4K-5M-v1",
        help="HuggingFace dataset ID (default: Qyrou/reasoning-corpus-4K-5M-v1)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10000,
        help="Maximum training steps (default: 10000)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for training (default: 4)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Learning rate (default: 3e-4)",
    )
    parser.add_argument(
        "--loss-mode",
        choices=["reasoning", "answer_only", "assistant_only", "chatml"],
        default="answer_only",
        help="Loss computation mode (default: answer_only)",
    )
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Run quick test with small sample before full training",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="HuggingFace access token for gated datasets",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "rust", "numpy"],
        default="auto",
        help="Model backend: auto/rust (Tensor-Engine) or numpy fallback (default: auto)",
    )
    parser.add_argument("--d-model", type=int, default=64, help="Transformer hidden size (default: 64)")
    parser.add_argument("--d-ff", type=int, default=256, help="Transformer FFN size (default: 256)")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of transformer blocks (default: 2)")
    parser.add_argument("--num-heads", type=int, default=4, help="Number of attention heads (default: 4)")
    parser.add_argument("--max-seq-len", type=int, default=128, help="Byte sequence length per sample (default: 128)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument(
        "--generate",
        type=str,
        default=None,
        help="After training, sample from the model given this prompt",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a .safetensors checkpoint to load before training",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=500,
        help="Save a SafeTensors checkpoint every N batches (default: 500)",
    )
    parser.add_argument(
        "--val-interval",
        type=int,
        default=1000,
        help="Run validation every N batches (default: 1000)",
    )

    args = parser.parse_args()

    # Quick test mode
    if args.quick_test:
        print("Running quick test to verify pipeline...")
        run_quick_test(
            num_samples=500,
            max_steps=min(args.max_steps, 100),
            batch_size=args.batch_size,
            dataset_id=args.dataset,
            backend=args.backend,
        )

    # Full training mode
    print(f"\nStarting full training on {args.dataset}...")

    dataset = ReasoningDataset(
        dataset_id=args.dataset,
        split="train",
        streaming=True,
        min_tok_len=128,
        max_tok_len=4096,
    )

    trainer = DGMTrainer(
        dataset=dataset,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        loss_mode=args.loss_mode,
        backend=args.backend,
        d_model=args.d_model,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
        save_interval=args.save_interval,
        val_interval=args.val_interval,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    result = trainer.run()

    if args.generate is not None:
        print("\nSample generation after training:")
        print("-" * 60)
        print(trainer.generate(args.generate, max_new_bytes=64, temperature=0.8))
        print("-" * 60)

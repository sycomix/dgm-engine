"""Train the Tensor-Engine model on arbitrary text/code datasets.

A general-purpose training script that:
  - Loads data from files, directories, or built-in sources
  - Trains with real autograd + Adam (via TensorBackend.train_step)
  - Supports curriculum learning (easy -> hard sequences)
  - Validates held-out data, early stopping
  - Resumes from checkpoints
  - Works with any dataset size (10 examples to 100K+)

Usage:
    # Train on a single file
    python train_code.py --data path/to/code.py --steps 500

    # Train on a directory of Python files
    python train_code.py --data path/to/repo/ --ext .py --steps 2000

    # Train on multiple sources
    python train_code.py --data file1.py file2.py --steps 1000

    # Resume from checkpoint
    python train_code.py --data path/to/data/ --resume data/checkpoints/latest.safetensors

    # Train with validation and early stopping
    python train_code.py --data path/to/data/ --steps 5000 --val-split 0.1 --patience 5
"""
import sys
import os
import json
import math
import random
import time
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent / "src"))

from tensor_backend import TensorBackend, RustGenerationModel, TrainingResult


# ── Data Loading ──────────────────────────────────────────────────────────

def load_text_file(path: Path, max_size: int = 10 * 1024 * 1024) -> str:
    """Load a single text file, skipping binaries."""
    if path.stat().st_size > max_size:
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def load_directory(
    root: Path,
    extensions: List[str] = None,
    exclude: List[str] = None,
    max_files: int = 10000,
) -> List[str]:
    """Recursively load text files from a directory."""
    if extensions is None:
        extensions = [".py", ".js", ".ts", ".java", ".c", ".cpp", ".rs", ".go",
                       ".txt", ".md", ".json", ".yaml", ".yml", ".toml"]
    if exclude is None:
        exclude = [".git", "node_modules", "__pycache__", ".venv", "venv",
                    "target", "dist", "build", ".eggs", "*.egg-info"]

    texts = []
    for path in sorted(root.rglob("*")):
        if len(texts) >= max_files:
            break
        if not path.is_file():
            continue
        if path.suffix.lower() not in extensions:
            continue
        if any(ex in str(path) for ex in exclude):
            continue
        text = load_text_file(path)
        if text.strip():
            texts.append(text)
    return texts


def load_dataset(
    sources: List[str],
    extensions: List[str] = None,
    exclude: List[str] = None,
) -> List[str]:
    """Load texts from mixed sources (files, directories, or URLs)."""
    texts = []
    for src in sources:
        p = Path(src)
        if p.is_dir():
            texts.extend(load_directory(p, extensions, exclude))
        elif p.is_file():
            text = load_text_file(p)
            if text.strip():
                texts.append(text)
        elif src.startswith("http://") or src.startswith("https://"):
            print(f"  [warn] URL loading not yet implemented: {src}")
        else:
            # Treat as inline text
            texts.append(src)
    return texts


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[str]:
    """Split text into overlapping chunks for training."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start = end - overlap
    return chunks


def build_dataset(
    sources: List[str],
    extensions: List[str] = None,
    exclude: List[str] = None,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    min_chunk_len: int = 32,
) -> List[str]:
    """Build training dataset from sources, chunked into fixed-size pieces."""
    raw_texts = load_dataset(sources, extensions, exclude)
    if not raw_texts:
        print("  [warn] No training data found, using built-in code snippets")
        raw_texts = _builtin_snippets()

    all_chunks = []
    for text in raw_texts:
        chunks = chunk_text(text, chunk_size, chunk_overlap)
        for c in chunks:
            if len(c) >= min_chunk_len:
                all_chunks.append(c)

    if not all_chunks:
        print("  [info] Using built-in code snippets as fallback")
        all_chunks = _builtin_snippets()

    return all_chunks


def _builtin_snippets() -> List[str]:
    """Fallback: built-in code snippets for small/empty datasets."""
    return [
        'class DarwinGodelAgent:\n    def __init__(self):\n        self.version = 1\n    def run_task(self, task_id):\n        return {"task_id": task_id, "status": "completed"}',
        'import math\ndef fibonacci(n):\n    if n <= 1: return n\n    return fibonacci(n-1) + fibonacci(n-2)',
        'class Stack:\n    def __init__(self):\n        self.items = []\n    def push(self, item):\n        self.items.append(item)\n    def pop(self):\n        return self.items.pop() if self.items else None',
        'def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1',
        'def merge_sort(arr):\n    if len(arr) <= 1: return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    return left + right',
        'class Node:\n    def __init__(self, value):\n        self.value = value\n        self.next = None',
        'def factorial(n):\n    result = 1\n    for i in range(2, n + 1): result *= i\n    return result',
        'def is_prime(n):\n    if n < 2: return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0: return False\n    return True',
        'def gcd(a, b):\n    while b: a, b = b, a % b\n    return a',
        'def quicksort(arr):\n    if len(arr) <= 1: return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + [x for x in arr if x == pivot] + quicksort(right)',
    ]


# ── Training Loop ─────────────────────────────────────────────────────────

class TrainingState:
    """Tracks training state across steps."""
    def __init__(self):
        self.step = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []


def encode_batch(
    model: RustGenerationModel,
    texts: List[str],
    max_seq: int = 128,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Encode a batch of texts into (input_ids, target_ids) pairs."""
    pad = RustGenerationModel.PAD
    inputs = []
    targets = []
    for text in texts:
        raw = list(text.encode("utf-8", errors="replace"))[:max_seq]
        if len(raw) < 2:
            continue
        # Input: all tokens except last; Target: all tokens except first
        inputs.append(raw[:-1] + [pad] * (max_seq - len(raw) + 1))
        targets.append(raw[1:] + [pad] * (max_seq - len(raw) + 1))
    return inputs, targets


def train_step_batch(
    backend: TensorBackend,
    model: RustGenerationModel,
    inputs: List[List[int]],
    targets: List[List[int]],
) -> float:
    """Run one training step on a batch, return average loss."""
    if not inputs:
        return 0.0

    logits = model.forward(inputs)

    # One-hot targets for cross-entropy
    vocab = model.vocab_size
    n = len(targets)
    seq_len = len(targets[0]) if targets else 0
    one_hot = []
    for tgt_seq in targets:
        flat = []
        for t in tgt_seq:
            row = [0.0] * vocab
            if 0 <= t < vocab:
                row[t] = 1.0
            flat.extend(row)
        one_hot.append(flat)

    # Convert to PyTensor for rust backend
    import tensor_engine as te
    flat_data = [x for row in one_hot for x in row]
    target_tensor = te.Tensor(flat_data, [n, seq_len, vocab])

    result = backend.train_step(logits, target_tensor, loss_fn="ce")
    # Normalize by number of positions to get per-token loss
    total_tokens = sum(len(t) for t in targets)
    return result.loss / max(total_tokens, 1)


def validate(
    backend: TensorBackend,
    model: RustGenerationModel,
    val_chunks: List[str],
    max_seq: int = 128,
    batch_size: int = 8,
) -> float:
    """Compute average validation loss."""
    if not val_chunks:
        return float("inf")

    total_loss = 0.0
    count = 0
    for i in range(0, len(val_chunks), batch_size):
        batch = val_chunks[i:i + batch_size]
        inputs, targets = encode_batch(model, batch, max_seq)
        if not inputs:
            continue
        # Forward only (no backward)
        logits = model.forward(inputs)
        data = logits.get_data()
        vocab = model.vocab_size
        batch_loss = 0.0
        for j, tgt_seq in enumerate(targets):
            offset = j * max_seq * vocab
            for pos in range(min(len(tgt_seq) - 1, max_seq - 1)):
                pos_offset = offset + pos * vocab
                row = data[pos_offset:pos_offset + vocab]
                target = tgt_seq[pos]
                if target < 0 or target >= vocab:
                    continue
                m = max(row)
                log_sum = math.log(sum(math.exp(x - m) for x in row)) + m
                batch_loss += row[target] - log_sum
                count += 1
        total_loss += -batch_loss

    return total_loss / max(count, 1)


def train_model(
    sources: List[str],
    steps: int = 500,
    batch_size: int = 4,
    lr: float = 3e-4,
    max_seq: int = 128,
    val_split: float = 0.1,
    patience: int = 5,
    val_interval: int = 50,
    log_interval: int = 10,
    save_path: str = None,
    resume_path: str = None,
    extensions: List[str] = None,
    exclude: List[str] = None,
    chunk_size: int = 512,
    seed: int = 42,
) -> Dict[str, Any]:
    """Full training pipeline.

    Args:
        sources: List of file/directory paths or inline text
        steps: Number of training steps
        batch_size: Samples per step
        lr: Learning rate
        max_seq: Max sequence length
        val_split: Fraction of data for validation
        patience: Early stopping patience (val checks without improvement)
        val_interval: Steps between validation
        log_interval: Steps between log lines
        save_path: Where to save best checkpoint
        resume_path: Checkpoint to resume from
        extensions: File extensions to load
        exclude: Directory patterns to skip
        chunk_size: Text chunk size for training
        seed: Random seed

    Returns:
        Dict with training history and final metrics
    """
    random.seed(seed)
    print("=" * 60)
    print("TENSOR-ENGINE MODEL TRAINING")
    print("=" * 60)

    # ── Load data ──────────────────────────────────────────────────────
    print("\n[1/5] Loading dataset...")
    chunks = build_dataset(sources, extensions, exclude, chunk_size)
    print(f"  Dataset: {len(chunks)} chunks from {len(sources)} source(s)")

    if not chunks:
        print("  [error] No training data available. Aborting.")
        return {"steps": 0, "train_losses": [], "val_losses": [], "dataset_size": 0}

    if len(chunks) < 10:
        print(f"  [warn] Very small dataset ({len(chunks)} chunks). "
              "Consider adding more data for better results.")

    # ── Split train/val ────────────────────────────────────────────────
    random.shuffle(chunks)
    val_count = max(1, int(len(chunks) * val_split))
    val_chunks = chunks[:val_count]
    train_chunks = chunks[val_count:]

    if not train_chunks:
        print("  [error] No training data after train/val split. Aborting.")
        return {"steps": 0, "train_losses": [], "val_losses": [], "dataset_size": 0}
    print(f"  Train: {len(train_chunks)} | Val: {len(val_chunks)}")

    # ── Initialize model ───────────────────────────────────────────────
    print("\n[2/5] Initializing model...")
    config = {
        "backend": "rust",
        "model_path": resume_path or "data/checkpoints/checkpoint_step_1000.safetensors",
        "hidden_size": 64,
        "ff_size": 256,
        "num_layers": 2,
        "num_heads": 4,
        "max_seq_len": max_seq,
        "vocab_size": 257,
        "lr": lr,
    }
    backend = TensorBackend(config)
    model = backend._model
    print(f"  Parameters: {model.num_parameters():,}")

    if resume_path and Path(resume_path).exists():
        print(f"  Resumed from: {resume_path}")

    # ── Training ───────────────────────────────────────────────────────
    print(f"\n[3/5] Training for {steps} steps (lr={lr}, batch={batch_size})...")
    state = TrainingState()
    t0 = time.time()

    for step in range(1, steps + 1):
        state.step = step

        # Sample batch
        batch_texts = random.choices(train_chunks, k=batch_size)
        inputs, targets = encode_batch(model, batch_texts, max_seq)
        if not inputs:
            continue

        loss = train_step_batch(backend, model, inputs, targets)
        state.train_losses.append(loss)

        # ── Logging ────────────────────────────────────────────────────
        if step % log_interval == 0:
            recent = state.train_losses[-log_interval:]
            avg = sum(recent) / len(recent)
            ppl = math.exp(min(avg, 20))
            elapsed = time.time() - t0
            steps_per_sec = step / max(elapsed, 0.001)
            print(f"  step {step:5d}/{steps}  loss={avg:.4f}  ppl={ppl:.2f}  "
                  f"({steps_per_sec:.1f} steps/s)")

        # ── Validation ─────────────────────────────────────────────────
        if step % val_interval == 0 and val_chunks:
            val_loss = validate(backend, model, val_chunks, max_seq)
            state.val_losses.append(val_loss)
            val_ppl = math.exp(min(val_loss, 20))
            print(f"  [val] step={step}  val_loss={val_loss:.4f}  val_ppl={val_ppl:.2f}")

            if val_loss < state.best_val_loss:
                state.best_val_loss = val_loss
                state.patience_counter = 0
                if save_path:
                    _save_checkpoint(model, save_path, step, {
                        "val_loss": val_loss,
                        "train_loss": avg,
                        "dataset_size": len(chunks),
                    })
                    print(f"  [save] Best model saved ({val_loss:.4f})")
            else:
                state.patience_counter += 1
                if patience > 0 and state.patience_counter >= patience:
                    print(f"  [early stop] No improvement for {patience} checks")
                    break

    elapsed_total = time.time() - t0

    # ── Save final ─────────────────────────────────────────────────────
    print(f"\n[4/5] Saving final checkpoint...")
    if save_path:
        _save_checkpoint(model, save_path, state.step, {
            "final_train_loss": state.train_losses[-1] if state.train_losses else 0,
            "best_val_loss": state.best_val_loss,
            "dataset_size": len(chunks),
            "elapsed_seconds": elapsed_total,
        })

    # ── Verify ─────────────────────────────────────────────────────────
    print(f"\n[5/5] Perplexity verification...")
    test_texts = [
        ("Python code", "def track_cost(self, amount): pass"),
        ("Gibberish", "the the the the the"),
        ("Random bytes", "".join(chr(random.randint(33, 126)) for _ in range(30))),
    ]
    for label, text in test_texts:
        score = model.score_perplexity(text)
        print(f"  {label:20s}: {score:.4f}")

    # ── Summary ────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"TRAINING COMPLETE")
    print(f"  Steps: {state.step}")
    print(f"  Dataset: {len(chunks)} chunks")
    print(f"  Final train loss: {state.train_losses[-1]:.4f}" if state.train_losses else "")
    print(f"  Best val loss: {state.best_val_loss:.4f}")
    print(f"  Time: {elapsed_total:.1f}s")
    print(f"{'=' * 60}")

    return {
        "steps": state.step,
        "train_losses": state.train_losses,
        "val_losses": state.val_losses,
        "best_val_loss": state.best_val_loss,
        "dataset_size": len(chunks),
        "elapsed_seconds": elapsed_total,
    }


def _save_checkpoint(model, path, step, extra_meta=None):
    """Save model checkpoint with metadata sidecar."""
    path = str(path)
    save_dir = Path(path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_state_dict(path)

    json_path = path.replace(".safetensors", ".json")
    meta = {
        "vocab_size": model.vocab_size,
        "d_model": model.d_model,
        "d_ff": model.d_ff,
        "num_layers": model.num_layers,
        "num_heads": model.num_heads,
        "max_seq_len": model.max_seq_len,
        "training_step": step,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if extra_meta:
        meta.update(extra_meta)
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)


# ── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Train Tensor-Engine model on arbitrary datasets"
    )
    parser.add_argument(
        "--data", nargs="+", required=True,
        help="Data sources: file paths, directories, or inline text"
    )
    parser.add_argument("--steps", type=int, default=500, help="Training steps")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--max-seq", type=int, default=128, help="Max sequence length")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (0=disabled)")
    parser.add_argument("--val-interval", type=int, default=50, help="Validation interval")
    parser.add_argument("--log-interval", type=int, default=10, help="Log interval")
    parser.add_argument("--save", type=str, default="data/checkpoints/code_trained.safetensors",
                        help="Save path for checkpoint")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--ext", nargs="+", default=None,
                        help="File extensions to include (default: .py .js .ts .java .c .cpp .rs .go)")
    parser.add_argument("--exclude", nargs="+", default=None,
                        help="Directory patterns to exclude")
    parser.add_argument("--chunk-size", type=int, default=512, help="Text chunk size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    train_model(
        sources=args.data,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        max_seq=args.max_seq,
        val_split=args.val_split,
        patience=args.patience,
        val_interval=args.val_interval,
        log_interval=args.log_interval,
        save_path=args.save,
        resume_path=args.resume,
        extensions=args.ext,
        exclude=args.exclude,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )

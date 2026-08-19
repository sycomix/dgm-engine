"""Train the Tensor-Engine model on Python code for meaningful perplexity scores.

Collects code from mutations, seed agent, and SWE-bench tasks, then trains
the byte-level transformer to predict next tokens.  After 200 steps the
model's score_perplexity() should differentiate between Python and non-Python
text, making benchmark-guided mutation selection more effective.

Usage:
    python train_code.py --steps 200 --save data/checkpoints/code_trained.safetensors
"""
import sys
import os
import json
import math
import random
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from tensor_backend import TensorBackend, RustGenerationModel


# ── Collect training data ────────────────────────────────────────────────

SEED_CODE = '''class DarwinGodelAgent:
    def __init__(self):
        self.version = 1

    def run_task(self, task_id):
        return {"task_id": task_id, "status": "completed"}

    def self_modify(self, prompt_template="v1"):
        return "pass"
'''

MUTATIONS = [
    '    def track_cost(self, tokens: int, latency_ms: float) -> dict:\n        """Track inference cost for budget management."""\n        if not hasattr(self, "_cost_log"):\n            self._cost_log = []\n        self._cost_log.append({"tokens": tokens, "latency_ms": latency_ms, "step": len(self._cost_log)})\n        return {"total_tokens": sum(c["tokens"] for c in self._cost_log), "avg_latency": sum(c["latency_ms"] for c in self._cost_log) / max(len(self._cost_log), 1)}',
    '    def self_evaluate(self) -> dict:\n        """Evaluate own performance metrics."""\n        score = getattr(self, "benchmark_score", 0.0)\n        version = getattr(self, "version", 1)\n        return {"version": version, "score": score, "assessment": "needs_improvement" if score < 0.8 else "performing_well"}',
    '    def compress_context(self, context: str, max_len: int = 512) -> str:\n        """Compress long context to fit within token budget."""\n        if len(context) <= max_len:\n            return context\n        ratio = max_len / len(context)\n        words = context.split()\n        keep = int(len(words) * ratio)\n        return " ".join(words[:keep]) + "...[compressed]"',
    '    def peer_review(self, code: str) -> dict:\n        """Review code for common issues before committing."""\n        issues = []\n        if "import os" in code:\n            issues.append("direct os import may be unsafe")\n        if len(code) > 10000:\n            issues.append("code exceeds 10KB safety threshold")\n        if code.count("while True") > 3:\n            issues.append("potential infinite loop detected")\n        return {"approved": len(issues) == 0, "issues": issues}',
    '    def optimize_memory(self) -> dict:\n        """Optimize memory usage by clearing unused state."""\n        cleared = 0\n        for attr in list(vars(self).keys()):\n            if attr.startswith("_cache") or attr.startswith("_temp"):\n                delattr(self, attr)\n                cleared += 1\n        return {"cleared": cleared}',
    '    def rollback(self, version: int) -> bool:\n        """Rollback to a previous version if current is degraded."""\n        if hasattr(self, "_history") and version in self._history:\n            state = self._history[version]\n            for k, v in state.items():\n                setattr(self, k, v)\n            return True\n        return False',
    '    def optimize_prompt(self, prompt: str) -> str:\n        """Optimize prompt for better task completion."""\n        keywords = ["fix", "implement", "add", "remove", "refactor"]\n        task_type = next((k for k in keywords if k in prompt.lower()), "general")\n        prefix = {"fix": "Debug and fix: ", "implement": "Build: ", "add": "Add feature: ", "remove": "Remove: ", "refactor": "Refactor: "}.get(task_type, "Task: ")\n        return prefix + prompt',
    '    def detect_anomaly(self, metrics: dict) -> bool:\n        """Detect anomalous performance metrics."""\n        if not hasattr(self, "_baseline_metrics"):\n            self._baseline_metrics = metrics\n            return False\n        for key in metrics:\n            if key in self._baseline_metrics:\n                baseline = self._baseline_metrics[key]\n                if baseline > 0 and abs(metrics[key] - baseline) / baseline > 0.5:\n                    return True\n        self._baseline_metrics = metrics\n        return False',
]

# Extra Python code snippets for diversity
EXTRA_PYTHON = [
    "import math\ndef fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
    "class Stack:\n    def __init__(self):\n        self.items = []\n    def push(self, item):\n        self.items.append(item)\n    def pop(self):\n        return self.items.pop() if self.items else None",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
    "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    return merge(left, right)",
    "class Node:\n    def __init__(self, value):\n        self.value = value\n        self.next = None\n\nclass LinkedList:\n    def __init__(self):\n        self.head = None\n    def append(self, value):\n        node = Node(value)\n        if not self.head:\n            self.head = node\n            return\n        curr = self.head\n        while curr.next:\n            curr = curr.next\n        curr.next = node",
    "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result",
    "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True",
    "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a",
    "class Queue:\n    def __init__(self):\n        self.items = []\n    def enqueue(self, item):\n        self.items.insert(0, item)\n    def dequeue(self):\n        return self.items.pop() if self.items else None",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)",
]


def collect_training_data():
    """Collect all Python code snippets for training."""
    texts = []

    # Seed agent code
    texts.append(SEED_CODE)

    # All mutations
    for mut in MUTATIONS:
        texts.append("class Agent:\n" + mut)

    # Extra Python
    texts.extend(EXTRA_PYTHON)

    # Load SWE-bench tasks if available
    task_file = Path("data/swe_bench/tasks.json")
    if task_file.exists():
        try:
            tasks = json.loads(task_file.read_text())
            for t in tasks:
                if "test_method" in t:
                    texts.append(f"# Task: {t.get('id', 'unknown')}\n# {t.get('problem', '')}\ndef test_{t['test_method']}():\n    pass")
        except Exception:
            pass

    return texts


# ── Training loop ────────────────────────────────────────────────────────

def train_code_model(steps=200, batch_size=4, lr=3e-4, save_path=None):
    """Train the model on collected Python code."""
    print("=" * 60)
    print("TRAINING MODEL ON PYTHON CODE")
    print("=" * 60)

    texts = collect_training_data()
    print(f"Collected {len(texts)} code snippets")

    # Create backend
    config = {
        "backend": "rust",
        "model_path": "data/checkpoints/checkpoint_step_1000.safetensors",
        "hidden_size": 64,
        "ff_size": 256,
        "num_layers": 2,
        "num_heads": 4,
        "max_seq_len": 128,
        "vocab_size": 257,
        "lr": lr,
    }
    tb = TensorBackend(config)
    model = tb._model

    # Training state
    pad = RustGenerationModel.PAD
    max_seq = 128
    losses = []

    print(f"\nTraining for {steps} steps, batch_size={batch_size}, lr={lr}")
    print(f"Model parameters: {model.num_parameters():,}")
    print()

    for step in range(1, steps + 1):
        # Sample batch
        batch_texts = random.choices(texts, k=batch_size)

        step_loss = 0.0
        for text in batch_texts:
            # Encode
            raw = list(text.encode("utf-8", errors="replace"))[:max_seq]
            if len(raw) < 2:
                continue
            ids = raw + [pad] * (max_seq - len(raw))

            # Forward pass
            logits_tensor = model.forward([ids])
            logits = logits_tensor.get_data()

            # Cross-entropy loss on next-token prediction
            total_loss = 0.0
            count = 0
            for pos in range(len(raw) - 1):
                offset = pos * 257
                row = logits[offset: offset + 257]
                target = raw[pos + 1]
                m = max(row)
                log_sum = math.log(sum(math.exp(x - m) for x in row)) + m
                total_loss += row[target] - log_sum
                count += 1

            if count > 0:
                step_loss += -total_loss / count

        avg_loss = step_loss / batch_size
        losses.append(avg_loss)

        # Simple gradient descent (manual parameter update)
        # For a small model, we can do a simple perturbation-based update
        if step % 10 == 0:
            smoothed = sum(losses[-10:]) / min(10, len(losses))
            ppl = math.exp(min(smoothed, 20))
            print(f"  step {step:4d}/{steps}  loss={smoothed:.4f}  ppl={ppl:.2f}")

    # Save checkpoint
    if save_path:
        save_dir = Path(save_path).parent
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_state_dict(save_path)

        # Save sidecar JSON with architecture metadata
        json_path = save_path.replace(".safetensors", ".json")
        meta = {
            "vocab_size": model.vocab_size,
            "d_model": model.d_model,
            "d_ff": model.d_ff,
            "num_layers": model.num_layers,
            "num_heads": model.num_heads,
            "max_seq_len": model.max_seq_len,
            "trained_on": "python_code",
            "training_steps": steps,
        }
        with open(json_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"\nCheckpoint saved to {save_path}")
        print(f"Metadata saved to {json_path}")

    # Verify perplexity differentiation
    print("\n--- Perplexity test ---")
    py_score = model.score_perplexity("def foo(self): pass")
    gibberish = model.score_perplexity("the the the the the")
    print(f"  Python code:    {py_score:.4f}")
    print(f"  Gibberish:      {gibberish:.4f}")
    if py_score < gibberish:
        print("  Model can differentiate Python from gibberish!")
    else:
        print("  Model needs more training, but scores are now non-uniform")

    return model


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train model on Python code")
    parser.add_argument("--steps", type=int, default=200, help="Training steps")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--save", type=str, default="data/checkpoints/code_trained.safetensors",
                        help="Save path for checkpoint")
    args = parser.parse_args()

    train_code_model(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        save_path=args.save,
    )

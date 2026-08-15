# Darwin Gödel Machine - Self-Referential AI Agent

A self-improving coding agent that iteratively modifies its own Python codebase, evaluates itself on benchmarks (SWE-bench, Polyglot), and maintains an open-ended archive of diverse agents for future evolution.

## Architecture

This project implements the **Darwin Gödel Machine** architecture described in arXiv:2505.22954v2 using [`sycomix/Tensor-Engine`](https://github.com/sycomix/Tensor-Engine) as a **PyTorch replacement**. Tensor-Engine is a Rust-based tensor runtime with PyO3 bindings that provides equivalent functionality to PyTorch (tensor ops, autograd, linear layers, transformers, optimizers).

### Core Components

1. **Self-Referential Agent** (`dgm_engine/src/agent.py`) - The agent that stores its own source code and generates self-modifications
2. **Archive Manager** (`dgm_engine/src/archive.py`) - Diversity-aware repository with fitness + novelty selection
3. **Evaluator** (`dgm_engine/src/evaluator.py`) - Benchmark harness for SWE-bench and Polyglot datasets
4. **Tensor Backend** (`dgm_engine/src/tensor_backend.py`) - Python wrapper for Tensor-Engine Rust bindings
5. **SWE-bench Inference** (`dgm_engine/SWE-bench/swebench/inference/`) - PyTorch → Tensor-Engine converted inference pipeline

### Tech Stack

- **Rust**: Tensor-Engine core with PyO3 bindings (thread-safe tensor operations, autograd)
- **Python**: Agent logic, archive management, benchmark evaluation
- **SafeTensors**: Model checkpoint serialization
- **Tensor-Engine**: PyTorch replacement for all tensor operations (inference pipeline converted from torch to te)

## Quick Start

### Prerequisites

- Python 3.9+
- Rust toolchain (for Tensor-Engine bindings)
- Cargo (Rust package manager)
- maturin (`pip install maturin`)

### Installation

```bash
# Navigate to the dgm_engine directory (IMPORTANT: not the parent folder)
cd dgm_engine

# Install Python dependencies in editable mode
pip install -e .

# Build Rust bindings from within the rust/ directory
cd rust
maturin develop --release
cd ..
```

> **Note:** The `pyproject.toml` is located at `dgm_engine/pyproject.toml`, not in the parent directory. Always run `pip install -e .` from inside the `dgm_engine/` folder.

### Running the Evolution Loop

```bash
# Basic usage
python main.py --generations 10 --parents 2 --benchmark-tasks 5

# With Rust backend (requires compiled bindings)
python main.py --backend rust --generations 20

# With fitness-based selection only
python main.py --selection-method fitness --generations 15

# With parallel server inference
python -m server.engine_server --port 8000 &
python main.py --server-url http://127.0.0.1:8000
```

### Command Line Options

- `--generations N`: Maximum evolution generations (default: 10)
- `--parents N`: Parents per generation (default: 2)
- `--benchmark-tasks N`: Tasks per evaluation (default: 5)
- `--selection-method`: open-ended|fitness|novelty (default: open-ended)
- `--backend`: rust|python (default: python)
- `--server-url`: Tensor-Engine HTTP server URL for parallel inference

## Project Structure

```
dgm_engine/
├── main.py                    # Entry point - evolution loop
├── pyproject.toml             # Python package config + maturin
├── src/
│   ├── agent.py               # Self-referential agent class
│   ├── archive.py             # Open-ended archive manager
│   ├── evaluator.py           # Benchmark harness
│   ├── tensor_backend.py      # Tensor-Engine wrapper (PyO3 bindings)
│   └── lib.rs                 # Rust bindings (duplicate for build)
├── rust/
│   ├── Cargo.toml             # Rust dependencies
│   └── src/lib.rs             # PyO3 bindings: PyTensor, PyLinear, PyAdam, etc.
├── server/
│   └── engine_server.py       # HTTP server launcher
├── SWE-bench/                 # SWE-bench inference pipeline
│   └── swebench/inference/
│       ├── llamao/
│       │   ├── modeling_flash_llama.py  # Tensor-Engine converted Llama model (no torch)
│       │   └── distributed_attention.py # Tensor-Engine distributed attention
│       └── run_llama.py         # Inference runner (te.Tensor instead of torch.Tensor)
├── data/
│   ├── archive/               # Agent evolution archive (agents.json with fitness/novelty scores)
│   ├── swe_bench/             # SWE-bench task samples (37 files, ~178KB)
│   │   ├── tasks_pvlib.jsonl  # GitHub PR patch data for pvlib task
│   │   ├── environments/      # Docker environment configs (12 configs)
│   │   └── harness/           # Evaluation harness scripts (grading.py, docker_build.py)
│   └── polyglot/              # Multi-language translation tasks (20 tasks)
├── models/                    # SafeTensors model checkpoints
└── README.md                  # This file
```

## Tensor-Engine: PyTorch Replacement

### SWE-bench Inference Pipeline Conversion

The SWE-bench inference pipeline (`SWE-bench/swebench/inference/`) has been **fully converted from PyTorch to Tensor-Engine**:

| PyTorch | Tensor-Engine | Notes |
|---------|---------------|-------|
| `torch.Tensor` | `te.Tensor` | Core tensor class |
| `torch.nn.Linear` | `te.nn.Linear` | Linear layers |
| `torch.nn.Module` | `te.nn.Module` | Base module class |
| `torch.arange()` | `te.arange()` | Array creation |
| `torch.no_grad()` | (built-in) | Inference mode |
| `torch.cuda.*` | `te.*` | GPU ops via Tensor-Engine |

### Converted Files

- **`modeling_flash_llama.py`**: Complete rewrite — all `nn.Module`, `torch.Tensor`, `torch.nn.functional` replaced with Tensor-Engine equivalents. Includes RMSNorm, FlashRotaryEmbedding, LlamaAttention, LlamaMLP, LlamaDecoderLayer, LlamaModel, LlamaForCausalLM
- **`distributed_attention.py`**: SeqAllToall and DistributedAttention converted to use `te.Tensor` operations
- **`run_llama.py`**: Inference runner uses `te.tensor()`, `te.long()` instead of `torch.tensor()`, `torch.long`

## Data Files

### SWE-bench Tasks (`data/swe_bench/`)

Contains real SWE-bench benchmark data for evaluation:

- **`tasks_pvlib.jsonl`**: GitHub PR patches for pvlib-python tasks (evaluation dataset)
- **`environments/`**: Docker environment configurations (12 configs for different task environments)
- **`harness/`**: Evaluation harness scripts (`grading.py`, `docker_build.py`, `docker_run.py`)
- **Task samples**: Django, Flask, and other Python project patches

### Polyglot Tasks (`data/polyglot/`)

Multi-language translation benchmarks:
- 20 translation tasks across Python, JavaScript, Rust, Go, C++
- Covers basic language constructs (variables, functions, control flow)
- Used for cross-language generalization evaluation

### Agent Archive (`data/archive/`)

Agent evolution history stored in `agents.json`:
```json
[
  {
    "agent_id": "gen_001",
    "generation": 1,
    "fitness_score": 0.45,
    "novelty_score": 0.82,
    "code_snapshot": "...",
    "timestamp": "2024-01-15T10:30:00Z"
  }
]
```

## Configuration

### Evolution Parameters

Edit `main.py` or pass CLI arguments to configure:

```python
config = {
    "max_generations": 10,           # Max evolution steps
    "parents_per_generation": 2,     # Parents for crossover
    "benchmark_tasks": 5,            # Tasks per eval
    "selection_method": "open-ended", # Selection strategy
    "prompt_template": "evolution_prompt_v1",
}
```

### Tensor-Engine Settings

Configure the ML backend in `src/tensor_backend.py`:

```python
config = {
    "num_layers": 12,
    "num_heads": 12,
    "hidden_size": 768,
    "max_tokens": 2048,
    "temperature": 0.7,
    "backend": "rust",  # or "python" for fallback
}
```

## How It Works

### Evolution Loop

1. **Select Parents**: Choose agents from archive using fitness + novelty scoring
2. **Self-Modify**: Agent generates diff to improve its own code via Tensor-Engine LLM
3. **Evaluate**: Run modified agent on benchmark tasks (SWE-bench, Polyglot)
4. **Archive**: Store successful agents with fitness/novelty metrics
5. **Repeat**: Continue until budget exhausted

### Selection Strategy

The archive uses a combination of:
- **Fitness**: Benchmark pass rate (performance)
- **Novelty**: Code diff distance from existing agents (diversity)

This prevents premature convergence while maintaining quality pressure.

### Safety Checks

Before committing self-modifications:
- Code size validation (< 500KB)
- Diff size limits (< 2000 chars per mutation)
- Syntax validation (Python compile check)
- Recursion depth limits

## Benchmark Integration

### SWE-bench

The evaluator integrates with SWE-bench tasks for real-world coding benchmarks:
- Task-based evaluation on software engineering problems (pvlib, django, flask)
- Pass@1 metric tracking
- Parallel execution via ThreadPoolExecutor
- **Tensor-Engine powered inference**: All model operations use `te.Tensor` instead of `torch.Tensor`

### Polyglot

Multi-language benchmark support:
- Translation tasks across Python, JavaScript, Rust, Go, C++
- Difficulty-weighted sampling
- Cross-language novelty measurement

## Development

### Building Rust Bindings

```bash
# Install maturin
pip install maturin

# Build and install bindings
cd rust
maturin develop --release
cd ..
```

### Running Tests

```bash
# Run Python tests
python -m pytest tests/

# Run with verbose output
python -m pytest tests/ -v
```

### Profiling

```python
from src.tensor_backend import TensorBackend

backend = TensorBackend()
result = backend.inference(messages=[...])
print(f"Latency: {result.latency_ms}ms")
```

## License

MIT

## References

- arXiv:2505.22954v2 - Darwin Gödel Machine paper
- [Tensor-Engine](https://github.com/sycomix/Tensor-Engine) - Rust-based ML runtime (PyTorch replacement)
- [SWE-bench](https://www.swebench.com/) - Software Engineering benchmark
- [Polyglot](https://github.com/google-research/polyglot) - Multi-language benchmark

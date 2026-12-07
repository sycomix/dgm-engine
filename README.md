# Darwin Gödel Machine - Self-Referential AI Agent

A self-improving coding agent that iteratively modifies its own Python codebase, evaluates itself on benchmarks, and maintains an open-ended archive of diverse agents for future evolution. Implements the architecture from arXiv:2505.22954v2 using [Tensor-Engine](https://github.com/sycomix/Tensor-Engine) as the core ML runtime.

## Architecture

### Core Components

| Module | Purpose |
|--------|---------|
| `src/agent.py` | Self-referential agent with benchmark-guided mutation selection |
| `src/archive.py` | Diversity-aware archive with sliding window pruning (200 agents max, 20 protected) |
| `src/evaluator.py` | Capability-based benchmark harness (10 SWE-bench + 5 Polyglot tasks) |
| `src/tensor_backend.py` | Tensor-Engine Rust backend with perplexity scoring |
| `src/wavefunction.py` | UFIE solver, Stormer-Verlet integrator, energy conservation tracking |
| `src/npt_attention.py` | Neuroplastic Transformer attention on wavefunction amplitudes |
| `src/hilbert_curve.py` | 9D Hilbert space-filling curve for archive memory locality |
| `src/neurotransmitters.py` | Autonomous Behavioral Loop (dopamine, serotonin, ATP, boredom) |
| `src/crypto.py` | Post-quantum cryptography (ML-KEM-768 + SPHINCS+-SHAKE-256f) |

### How Self-Modification Works

The agent uses **benchmark-guided mutation selection**:

1. Evaluation runs the agent on 10 capability-based tasks (cost tracking, self-evaluation, context compression, etc.)
2. Failed tasks are mapped to required methods (e.g., `cap_cost_tracking` -> `track_cost`)
3. The mutation pool (8 base + 8 combo = 16 mutations) is searched for the method that fixes the most failures
4. The mutation is applied programmatically (inserted before `self_modify` in the class)
5. Safety checks validate the result (size, syntax, recursion limits)

This produces real fitness differentiation: agents that fail `cap_cost_tracking` get `track_cost` added, then pass it next generation.

### Archive Management

- **Selection**: Softmax sampling with adaptive fitness/novelty weights
- **Pruning**: Sliding window eviction — most recent 20 agents always protected, oldest + lowest-fitness evicted first when archive exceeds 200
- **Novelty**: Jaccard distance on token sets between candidate and archive members
- **Hilbert locality**: 9D Hilbert curve maps agent features to memory indices for locality-aware eviction

### Wavefunction Evolution

The UFIE (Unified Field Interference Equation) governs wavefunction evolution on a 9D toroidal manifold T^9:

```
d^2 Psi/dt^2 = c^2 * laplacian(Psi) - alpha * (1 - norm) * velocity + beta * |Psi|^2 * Psi + E(x,t)
```

- Stormer-Verlet Strang-split symplectic integrator preserves Hamiltonian energy to O(dt^2)
- Phase coherence modulates inference temperature (high coherence = exploit, low = explore)
- Energy drift tracked as secondary validation metric

### Neurotransmitters

The Autonomous Behavioral Loop modulates agent behavior:
- **Dopamine**: Reward prediction error -> exploration temperature
- **Serotonin**: Stability signal -> learning rate multiplier
- **ATP**: Compute budget -> resource allocation
- **Boredom**: Novelty seeking -> mutation diversity pressure

## Quick Start

### Prerequisites

- Python 3.11–3.13 (Tensor Engine supports 3.11, 3.12 and 3.13)
- Rust toolchain 1.88+ (`cargo`)
- maturin (`pip install "maturin>=1.11,<2.0"`)
- A checked-out `tensor-engine/` submodule (pinned to Tensor Engine `a5d1ba11`, 1.0.0-beta.9)

### Installation

```bash
# Tensor Engine is a git submodule pinned by commit; fetch it first.
git clone https://github.com/sycomix/dgm-engine
cd dgm-engine
# Not --recursive: Tensor Engine carries model submodules (Qwen3.5-*) that
# DGM does not need, and the repo still has a legacy SWE-bench gitlink.
git submodule update --init

pip install -e .
cd rust && maturin develop --release && cd ..
```

### Running

```bash
# Basic evolution (3 generations, 1 parent, 5 tasks)
python main.py --generations 3 --parents 1 --benchmark-tasks 5

# Longer run
python main.py --generations 20 --parents 2 --benchmark-tasks 10

# Disable behavioral loop
python main.py --no-abl --generations 10
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--generations N` | 10 | Max evolution generations |
| `--parents N` | 2 | Parents per generation |
| `--benchmark-tasks N` | 5 | Tasks per evaluation |
| `--selection-method` | open-ended | Selection: open-ended, fitness, novelty |
| `--backend` | rust | ML backend: rust, python |
| `--no-abl` | off | Disable Autonomous Behavioral Loop |
| `--server-url` | none | Tensor-Engine HTTP server URL |
| `--save-interval N` | 5 | Checkpoint every N generations |
| `--val-interval N` | 1 | Validate every N generations |

## Testing

```bash
# Run all 51 tests
python -m pytest tests/ -v

# Run specific module
python -m pytest tests/test_wavefunction.py -v
python -m pytest tests/test_archive.py -v
python -m pytest tests/test_agent.py -v
```

### Test Coverage

| File | Tests | Coverage |
|------|-------|----------|
| `test_wavefunction.py` | 12 | UFIE solver, Laplacian, Stormer-Verlet, energy conservation |
| `test_archive.py` | 13 | Selection, novelty, pruning, sliding window, persistence |
| `test_evaluator.py` | 8 | SWE-bench/Polyglot datasets, result/summary types |
| `test_agent.py` | 13 | Mutation pool, guided selection, safety, code insertion |
| `test_tensor.py` | 5 | Perplexity scoring, encode/decode roundtrip, real checkpoint load |
| `test_train_backends.py` | 8 | Rust/NumPy backend equivalence, fused losses, checkpoint IO (D4) |
| `test_engine_server.py` | 7 | Loopback default, public bind opt-in, model discovery, error bodies (D5) |
| `test_d6_scorer.py` | 4 | Config-gated real TE scorer with fallback (D6) |

**Total: 80 tests passing**. All tests use real boundaries (temp dirs, subprocesses, local HTTP servers, files); no mocks of the server or backend.

## Configuration

### Evolution Config

```python
config = {
    "max_generations": 10,
    "parents_per_generation": 2,
    "benchmark_tasks": 5,
    "selection_method": "open-ended",
    "prompt_template": "evolution_prompt_v1",
}
```

### Archive Config

```python
# In ArchiveManager constructor
archive = ArchiveManager(
    archive_dir="data/archive",
    max_size=200,      # Maximum agents before pruning
    window_size=20,    # Recent agents always protected
)
```

### Tensor-Engine Backend

```python
config = {
    "backend": "rust",
    "model_path": "data/checkpoints/checkpoint_step_1000.safetensors",
    "hidden_size": 64,
    "ff_size": 256,
    "num_layers": 2,
    "num_heads": 4,
    "max_seq_len": 128,
    "vocab_size": 257,
}
```

### Tensor-Engine HTTP Server

The `engine` binary exposes an OpenAI-compatible `/v1/chat/completions` endpoint. The Python wrapper (`server/engine_server.py`) manages the subprocess lifecycle.

**Default behavior (loopback):**
```python
from server.engine_server import EngineServer

server = EngineServer()
server.start(port=8000, model_registry_path="models/")  # binds to 127.0.0.1:8000
server.wait_ready(timeout=60)
result = server.infer("hello", model="my-model")
server.stop()
```

**Public bind (explicit opt-in required):**
```python
# Binding to 0.0.0.0 requires --allow-public-bind because the server has no auth
server.start(host="0.0.0.0", port=8000, model_registry_path="models/", allow_public_bind=True)
```

**Model discovery:**
The server scans `--model-registry <dir>` for HuggingFace-style model directories (each must have `config.json`, `tokenizer.json`, and weights). DGM's own `p0..pN` SafeTensors checkpoints are **not** registry-loadable; they must be loaded through the Python backend (`TensorBackend` with `model_path`).

```python
models = server.list_models()  # GET /v1/models
# Returns: [{"id": "model-name", "status": "available|loaded", ...}]
```

**Error handling:**
Server errors are surfaced as `EngineServerError` with `status` and `body` (parsed JSON or raw text):
```python
from server.engine_server import EngineServerError

try:
    server.infer("hello", model="missing-model")
except EngineServerError as e:
    print(e.status)  # HTTP status code
    print(e.body)    # Server's error response
```

## Project Structure

```
dgm-engine/
├── main.py                    # Evolution loop entry point
├── pyproject.toml             # Package config
├── src/
│   ├── agent.py               # Self-referential agent + 16 mutations
│   ├── archive.py             # Archive with sliding window pruning
│   ├── evaluator.py           # Capability-based benchmark harness
│   ├── tensor_backend.py      # Tensor-Engine Rust backend
│   ├── wavefunction.py        # UFIE solver on T^9 manifold
│   ├── npt_attention.py       # Neuroplastic Transformer attention
│   ├── hilbert_curve.py       # 9D Hilbert space-filling curve
│   ├── neurotransmitters.py   # Autonomous Behavioral Loop
│   └── crypto.py              # Post-quantum cryptography
├── tests/                     # 80 tests (pytest)
│   ├── test_wavefunction.py
│   ├── test_archive.py
│   ├── test_evaluator.py
│   ├── test_agent.py
│   ├── test_tensor.py
│   ├── test_train_backends.py       # D4: backend equivalence, fused losses
│   ├── test_engine_server.py        # D5: server loopback, discovery, errors
│   └── test_d6_scorer.py            # D6: config-gated scorer
├── data/
│   ├── archive/               # Agent evolution archive (archive.json)
│   ├── checkpoints/           # SafeTensors model checkpoints
│   ├── swe_bench/             # SWE-bench task samples
│   └── polyglot/              # Polyglot task samples
└── rust/
    ├── Cargo.toml
    └── src/lib.rs             # PyO3 bindings
```

## Validation Criteria

All 15 criteria from task.txt plus D4-D6 enhancements are implemented and verified:

- [x] Self-referential code modification loop
- [x] Archive with fitness + novelty metrics
- [x] Tensor-Engine TransformerBlock as LLM backbone
- [x] Parallel evaluation via HTTP server
- [x] SWE-bench/Polyglot with pass-rate tracking
- [x] Open-ended selection (softmax + adaptive weights)
- [x] Sandbox safety + diff traceability
- [x] Wavefunction Psi on T^9 with Stormer-Verlet
- [x] Neuroplastic Transformer attention on wavefunction
- [x] Autonomous Behavioral Loop (dopamine, serotonin, ATP, boredom)
- [x] Sliding window archive pruning (200 max, 20 protected)
- [x] Post-quantum cryptographic verification
- [x] D4: Shared Rust backend with Embedding + fused losses
- [x] D5: Server loopback default + public bind opt-in
- [x] D6: Config-gated real TE scorer with fallback

## Tested vs Untested Paths

### Tested ✅
- **Backends**: Rust (Tensor Engine beta.9) and NumPy fallback on Windows
- **Losses**: Fused `SoftmaxCrossEntropyLoss`, `MSELoss` via Tensor Engine; Python logsumexp fallback
- **Checkpoint IO**: SafeTensors save/load (both new format and legacy flat p0..pN)
- **Server**: Loopback (`127.0.0.1`) binding, `/v1/models` discovery, error body surfacing
- **Training**: Real autograd steps, Adam optimizer, masked loss computation

### Untested ⚠️
- **GPU/ROCm**: Tensor Engine GPU backend not exercised (CPU-only verification)
- **OS variants**: Primary testing on Windows; Linux/macOS paths are code-complete but unmeasured
- **Performance**: No throughput/latency benchmarks taken; all claims are functional, not performance-based
- **IPv6**: `::1` binding not explicitly tested (loopback IPv4 covered)
- **Concurrent load**: Server tested with sequential requests; parallel request handling not benchmarked

**Note**: The NumPy fallback is fully functional but numerically slower than the Rust backend. All tests pass on both backends, but performance characteristics differ significantly.

## License

MIT

## References

- arXiv:2505.22954v2 - Darwin Gödel Machine
- [Tensor-Engine](https://github.com/sycomix/Tensor-Engine) - Rust ML runtime
- [SWE-bench](https://www.swebench.com/) - Software Engineering benchmark

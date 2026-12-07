"""
Tensor Backend Module - Python wrapper for Tensor-Engine Rust bindings.

Provides high-level Python API for:
- Loading models from SafeTensors checkpoints
- Running inference with configurable parameters
- Training steps with autograd support
- Parallel inference via HTTP server
"""

import json
import os
import time
import math
import random
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    NUMPY_AVAILABLE = False

try:
    from safetensors.numpy import save_file as _st_save_file, load_file as _st_load_file
    SAFETENSORS_AVAILABLE = True
except ImportError:  # pragma: no cover
    SAFETENSORS_AVAILABLE = False

try:
    import dgm_engine as te
    RUST_BINDINGS_AVAILABLE = True
except ImportError:
    RUST_BINDINGS_AVAILABLE = False
    print("Warning: Rust bindings not available. Using fallback Python implementation.")

try:
    from wavefunction import WavefunctionEngine, WavefunctionState
    WAVEFUNCTION_AVAILABLE = True
except ImportError:
    WAVEFUNCTION_AVAILABLE = False

try:
    from npt_attention import NPTAttentionForward
    NPT_AVAILABLE = True
except ImportError:
    NPT_AVAILABLE = False


@dataclass
class TensorResult:
    """Container for inference results."""
    output: str
    tokens_generated: int
    latency_ms: float
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingResult:
    """Container for training step results."""
    loss: float
    gradient_norm: float
    parameters_updated: int
    duration_ms: float


# numpy dtype name -> safetensors dtype string
_NP_TO_SAFE = {
    'float32': 'f32', 'float64': 'f64', 'float16': 'f16',
    'int8': 'i8', 'int16': 'i16', 'int32': 'i32', 'int64': 'i64',
    'uint8': 'u8', 'uint16': 'u16', 'uint32': 'u32', 'uint64': 'u64',
    'bool': 'u8',
}


def _as_flat_f32(values: Any) -> List[float]:
    """Flatten a (possibly nested, possibly numpy) tensor payload to floats."""
    if NUMPY_AVAILABLE:
        return np.asarray(values, dtype=np.float32).reshape(-1).tolist()
    flat: List[float] = []
    stack = [values]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(reversed(item))
        else:
            flat.append(float(item))
    return flat


class SafeTensorsLoader:
    """Pure-Python SafeTensors file parser and loader.
    
    Parses the binary .safetensors format used by HuggingFace Transformers,
    Diffusers, and Tensor-Engine to store model weights.
    
    Format specification:
    - Header: 8-byte little-endian u64 length of JSON header
    - JSON header: contains "__metadata__" and tensor info dicts
    - Raw tensor data follows the header
    
    Supports: u8, i8, u16, i16, u32, i32, u64, i64, f16, f32, f64, bf16
    """
    
    # Supported dtypes mapping (numpy dtype -> safetensors index)
    DTYPE_MAP = {
        'u8': {'index': 0, 'struct_fmt': '<B', 'np_dtype': 'uint8', 'element_size': 1},
        'i8': {'index': 1, 'struct_fmt': '<b', 'np_dtype': 'int8', 'element_size': 1},
        'u16': {'index': 2, 'struct_fmt': '<H', 'np_dtype': 'uint16', 'element_size': 2},
        'i16': {'index': 3, 'struct_fmt': '<h', 'np_dtype': 'int16', 'element_size': 2},
        'u32': {'index': 4, 'struct_fmt': '<I', 'np_dtype': 'uint32', 'element_size': 4},
        'i32': {'index': 5, 'struct_fmt': '<i', 'np_dtype': 'int32', 'element_size': 4},
        'u64': {'index': 6, 'struct_fmt': '<Q', 'np_dtype': 'uint64', 'element_size': 8},
        'i64': {'index': 7, 'struct_fmt': '<q', 'np_dtype': 'int64', 'element_size': 8},
        'f16': {'index': 8, 'struct_fmt': '<e', 'np_dtype': 'float16', 'element_size': 2},
        'f32': {'index': 9, 'struct_fmt': '<f', 'np_dtype': 'float32', 'element_size': 4},
        'f64': {'index': 10, 'struct_fmt': '<d', 'np_dtype': 'float64', 'element_size': 8},
        'bf16': {'index': 11, 'struct_fmt': None, 'np_dtype': 'float32', 'element_size': 2},  # bf16 -> f32
    }
    
    @classmethod
    def parse_header(cls, file_path: str) -> Dict[str, Any]:
        """Parse a .safetensors file header and return tensor metadata.
        
        Args:
            file_path: Path to the .safetensors file
            
        Returns:
            Dict with 'metadata', 'tensors' (list of tensor info dicts), 
            and 'tensor_data' (raw bytes offset)
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"SafeTensors file not found: {file_path}")
        
        with open(file_path, 'rb') as f:
            # Read header length (first 8 bytes, little-endian u64)
            header_len_bytes = f.read(8)
            if len(header_len_bytes) < 8:
                raise ValueError("Invalid SafeTensors file: header too short")
            
            header_len = struct.unpack('<Q', header_len_bytes)[0]
            
            # Validate header size reasonableness (< 1GB to prevent DoS)
            if header_len > 1024 * 1024 * 1024:
                raise ValueError(f"Invalid SafeTensors file: header too large ({header_len} bytes)")
            
            # Read JSON header (header length includes any 8-byte alignment
            # padding, so strip trailing NUL/space bytes before parsing).
            header_bytes = f.read(header_len)
            if len(header_bytes) < header_len:
                raise ValueError("Invalid SafeTensors file: truncated header")
            
            try:
                json_header = json.loads(header_bytes.rstrip(b'\x00 ').decode('utf-8'))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid SafeTensors JSON header: {e}")
        
        # Extract tensor info and metadata
        result = {
            'metadata': {},
            'tensors': {},
            'header_size': header_len + 8,
        }
        
        # Separate __metadata__ from tensor data
        for key, value in json_header.items():
            if key == '__metadata__':
                result['metadata'] = value or {}
            else:
                # Each key is a tensor name with its info dict
                result['tensors'][key] = value
        
        return result
    
    @classmethod
    def load_tensors(cls, file_path: str) -> Dict[str, Any]:
        """Load all tensors from a .safetensors file into memory.
        
        Args:
            file_path: Path to the .safetensors file
            
        Returns:
            Dict mapping tensor names to their data (bytes or numpy arrays)
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"SafeTensors file not found: {file_path}")
        
        # Parse header first
        header_info = cls.parse_header(file_path)
        tensors_meta = header_info['tensors']
        
        with open(file_path, 'rb') as f:
            # Skip header (8 bytes length + JSON header)
            f.seek(header_info['header_size'])
            
            result = {
                '__metadata__': header_info['metadata'],
                '_tensor_info': tensors_meta,  # Store for reference
            }
            
            # Load each tensor's raw data
            for tensor_name, tensor_info in tensors_meta.items():
                if not isinstance(tensor_info, dict):
                    continue
                
                dtype_str = tensor_info.get('dtype', 'f32')
                shape = tuple(tensor_info.get('shape', []))
                
                # Get struct format for this dtype
                dtype_info = cls.DTYPE_MAP.get(dtype_str)
                if not dtype_info:
                    raise ValueError(f"Unsupported dtype '{dtype_str}' in tensor '{tensor_name}'")
                
                element_size = dtype_info['element_size']
                total_elements = 1
                for dim in shape:
                    total_elements *= dim
                
                data_bytes = f.read(total_elements * element_size)
                if len(data_bytes) < total_elements * element_size:
                    raise ValueError(f"Truncated tensor '{tensor_name}': expected {total_elements * element_size} bytes, got {len(data_bytes)}")
                
                result[tensor_name] = data_bytes
            
            return result
    
    @classmethod
    def load_tensor_data(cls, file_path: str, tensor_name: str) -> Dict[str, Any]:
        """Load a specific tensor from a .safetensors file.
        
        Args:
            file_path: Path to the .safetensors file
            tensor_name: Name of the tensor to load
            
        Returns:
            Dict with 'shape', 'dtype', and 'data' (bytes)
        """
        header_info = cls.parse_header(file_path)
        tensors_meta = header_info['tensors']
        
        if tensor_name not in tensors_meta:
            available = list(tensors_meta.keys())
            raise KeyError(f"Tensor '{tensor_name}' not found. Available tensors: {available}")
        
        tensor_info = tensors_meta[tensor_name]
        dtype_str = tensor_info.get('dtype', 'f32')
        shape = tuple(tensor_info.get('shape', []))
        
        dtype_info = cls.DTYPE_MAP.get(dtype_str)
        if not dtype_info:
            raise ValueError(f"Unsupported dtype '{dtype_str}' for tensor '{tensor_name}'")
        
        element_size = dtype_info['element_size']
        total_elements = 1
        for dim in shape:
            total_elements *= dim
        
        # SafeTensors records each tensor's data_offsets relative to the start
        # of the data section (i.e. right after the JSON header), so the tensor
        # can be located directly without summing preceding tensors.
        data_offsets = tensor_info.get('data_offsets', [0, 0])
        data_start = header_info['header_size'] + data_offsets[0]

        with open(file_path, 'rb') as f:
            f.seek(data_start)
            data_bytes = f.read(total_elements * element_size)
        
        return {
            'shape': list(shape),
            'dtype': dtype_str,
            'data': data_bytes,
            'tensor_name': tensor_name,
        }
    
    @classmethod
    def save_tensor_to_file(cls, output_path: str, tensors: Dict[str, Any], 
                           metadata: Optional[Dict[str, str]] = None) -> str:
        """Save tensors to a .safetensors file.
        
        Args:
            output_path: Path for the output .safetensors file
            tensors: Dict mapping tensor names to {shape, dtype, data} or numpy arrays
            metadata: Optional dict of __metadata__ entries
            
        Returns:
            Path to the created file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Build tensor info and collect raw bytes
        tensor_info = {}
        raw_data = bytearray()
        
        for name, tdata in tensors.items():
            if isinstance(tdata, dict):
                shape = tuple(tdata.get('shape', []))
                dtype_str = tdata.get('dtype', 'f32')
                data_bytes = tdata.get('data', b'')
            else:
                # Assume numpy array or similar with .tobytes()
                if hasattr(tdata, 'shape'):
                    shape = tuple(tdata.shape)
                elif hasattr(tdata, '__len__'):
                    shape = (len(tdata),)
                else:
                    shape = (1,)
                np_dtype = getattr(tdata, 'dtype', None)
                dtype_str = _NP_TO_SAFE.get(str(np_dtype)) if np_dtype is not None else 'f32'
                data_bytes = tdata.tobytes() if hasattr(tdata, 'tobytes') else bytes(tdata)
            
            tensor_info[name] = {
                'dtype': dtype_str,
                'shape': list(shape),
                'data_offsets': [len(raw_data), len(raw_data) + len(data_bytes)],
            }
            raw_data.extend(data_bytes)
        
        # Build JSON header
        header_dict = {}
        if metadata:
            header_dict['__metadata__'] = metadata
        header_dict.update(tensor_info)
        
        header_json = json.dumps(header_dict).encode('utf-8')

        # Pad the JSON header to an 8-byte boundary.  The padding bytes count
        # toward the declared header length, so readers can seek straight to
        # the tensor data section (header_size = 8 + header_len).
        padding = (8 - len(header_json) % 8) % 8
        header_len = len(header_json) + padding

        with open(output_path, 'wb') as f:
            # Write header length (JSON + padding)
            f.write(struct.pack('<Q', header_len))
            # Write JSON header
            f.write(header_json)
            # Zero-pad to the 8-byte boundary
            f.write(b'\x00' * padding)
            # Write tensor data
            f.write(raw_data)
        
        return str(output_path)


class RustGenerationModel:
    """Real autoregressive language model on the Tensor-Engine Rust backend.

    Architecture (identical to the trained model in train_dgm.py):
    byte-embedding -> sinusoidal position encodings -> N TransformerBlocks
    -> output projection -> next-byte sampling.  Weights are restored from a
    train_dgm.py checkpoint (.safetensors with ``p0..pN`` tensors plus a
    sidecar ``.json`` describing the architecture).

    The engine has no text-generation API, so generation is implemented here:
    the prompt is encoded to byte ids, each step runs one forward pass and
    samples the next byte from the real logits.
    """

    PAD = 256
    VOCAB_SIZE = 257

    def __init__(
        self,
        vocab_size: int = 257,
        d_model: int = 64,
        d_ff: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        max_seq_len: int = 128,
        lr: float = 3e-4,
        input_scale: float = 1.0,
        seed: Optional[int] = None,
    ):
        if not RUST_BINDINGS_AVAILABLE:
            raise RuntimeError("RustGenerationModel requires the Rust bindings.")
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.max_seq_len = int(max_seq_len)
        self.lr = float(lr)
        self.input_scale = float(input_scale)
        self._seed = seed

        self._build_layers()
        self._optimizer = te.Adam(self.lr, 0.9, 0.999, 1e-8)
        self._optim_step = 0

    def _build_layers(self) -> None:
        """Create the embedding, blocks and output projection from the config."""
        # Embedding, not one-hot @ Linear: the lookup is equivalent, but it
        # only touches the rows actually used and keeps the table as an
        # [vocab, d_model] parameter that Tensor Engine can train sparsely.
        self.embed = te.Embedding(self.vocab_size, self.d_model)
        self._init_embedding()

        self.blocks = [
            te.TransformerBlock(self.d_model, self.d_ff, self.num_heads)
            for _ in range(self.num_layers)
        ]
        self.proj = te.Linear(self.d_model, self.vocab_size, True)

        self._params = list(self.embed.parameters())
        for blk in self.blocks:
            self._params.extend(blk.parameters())
        self._params.extend(self.proj.parameters())

        # Precompute sinusoidal positional encodings [max_seq_len, d_model]
        self._pe_flat: List[float] = []
        for pos in range(self.max_seq_len):
            for d in range(self.d_model):
                freq = pos / (10000.0 ** (2 * (d // 2) / self.d_model))
                self._pe_flat.append(math.sin(freq) if d % 2 == 0 else math.cos(freq))

    def _init_embedding(self) -> None:
        """Randomise the embedding table (Tensor Engine initialises it to zero)."""
        rng = random.Random(self._seed) if self._seed is not None else random
        limit = 1.0 / math.sqrt(max(1, self.d_model))
        values = [
            rng.uniform(-limit, limit)
            for _ in range(self.vocab_size * self.d_model)
        ]
        self.embed.weight.set_data(values)

    # ── tokenization ──────────────────────────────────────────────────────

    @staticmethod
    def encode(text: str, max_len: int) -> List[int]:
        """Encode text to a fixed-length list of byte ids (right-padded)."""
        raw = list(text.encode("utf-8", errors="replace"))[:max_len]
        if len(raw) < max_len:
            raw = raw + [RustGenerationModel.PAD] * (max_len - len(raw))
        return raw

    @staticmethod
    def decode(ids: List[int]) -> str:
        """Decode a list of byte ids back to text (padding stripped)."""
        return bytes(i for i in ids if i != RustGenerationModel.PAD).decode("utf-8", errors="replace")

    # ── forward / generation ──────────────────────────────────────────────

    def forward(self, token_ids: List[List[int]]) -> Any:
        """Forward pass -> logits tensor [B, max_seq_len, vocab_size]."""
        B = len(token_ids)
        S = self.max_seq_len
        D = self.d_model

        flat = [float(t) for row in token_ids for t in row]
        indices = te.Tensor(flat, [B, S])
        x = self.embed.forward(indices)
        if self.input_scale != 1.0:
            # Legacy overflow workaround; default 1.0 is a no-op.
            x = x.mul(te.Tensor([self.input_scale], [1]))
        pe = te.Tensor(self._pe_flat * B, [B, S, D])
        x = x.add(pe)
        for blk in self.blocks:
            x = blk.forward(x)
        logits = self.proj.forward(x.reshape([B * S, D])).reshape([B, S, self.vocab_size])
        return logits

    # ── loss / training ──────────────────────────────────────────────────

    def _loss_tensor(
        self,
        token_ids: List[List[int]],
        targets: List[List[int]],
        mask: List[List[float]],
    ) -> Tuple[Any, int]:
        """Build a masked cross-entropy loss on the Tensor Engine graph.

        Tensor Engine's fused ``SoftmaxCrossEntropyLoss`` averages over every
        row it is given, so masked positions are removed with ``index_select``
        before the loss. The returned scalar is the mean NLL over the
        supervised tokens, matching the numpy fallback.
        """
        B = len(token_ids)
        S = self.max_seq_len
        V = self.vocab_size

        logits = self.forward(token_ids).reshape([B * S, V])
        flat_mask = [1.0 if m else 0.0 for row in mask for m in row]
        rows = [i for i, m in enumerate(flat_mask) if m > 0.0]
        n_tokens = len(rows)
        if n_tokens == 0:
            return None, 0

        index = te.Tensor([float(i) for i in rows], [n_tokens])
        selected = logits.index_select(0, index)
        labels = te.Labels([targets[i // S][i % S] for i in rows])
        loss_t = te.SoftmaxCrossEntropyLoss().forward_from_labels(selected, labels, -1)
        return loss_t, n_tokens

    def loss_and_backward(
        self,
        token_ids: List[List[int]],
        targets: List[List[int]],
        mask: List[List[float]],
    ) -> Tuple[float, float, int]:
        """Real loss + backward. Returns (loss, grad_norm, tokens_used)."""
        loss_t, n_tokens = self._loss_tensor(token_ids, targets, mask)
        if loss_t is None:
            return 0.0, 0.0, 0

        loss_t.backward()
        grad_norm_sq = 0.0
        for p in self._params:
            g = p.grad()
            if g:
                grad_norm_sq += sum(x * x for x in g)
        return float(loss_t.get_data()[0]), math.sqrt(grad_norm_sq), n_tokens

    def eval_loss(
        self,
        token_ids: List[List[int]],
        targets: List[List[int]],
        mask: List[List[float]],
    ) -> Tuple[float, int]:
        """Forward-only loss (no gradient). Returns (loss, tokens_used)."""
        loss_t, n_tokens = self._loss_tensor(token_ids, targets, mask)
        if loss_t is None:
            return 0.0, 0
        return float(loss_t.get_data()[0]), n_tokens

    def step(self, lr: float) -> None:
        """Real Adam step over real gradients, then zero the gradients."""
        self._optimizer.lr = float(lr)
        self._optimizer.step(self._params)
        self._optimizer.zero_grad(self._params)
        self._optim_step += 1

    def predict_next(self, window: List[int], temperature: float = 0.8) -> int:
        """Sample the next byte id from the real model output."""
        window = list(window[-self.max_seq_len:])
        if len(window) < self.max_seq_len:
            window = [self.PAD] * (self.max_seq_len - len(window)) + window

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

        import random as _rng
        r = _rng.random()
        acc = 0.0
        for i, p in enumerate(probs):
            acc += p
            if r <= acc:
                return i
        return len(probs) - 1

    def generate(self, prompt: str, max_tokens: int = 2048, temperature: float = 0.7) -> str:
        """Generate text autoregressively from the real model."""
        ids = self.encode(prompt[: self.max_seq_len - 1], self.max_seq_len - 1)
        ids = [i for i in ids if i != self.PAD]
        out: List[int] = []
        for _ in range(max(1, int(max_tokens))):
            nxt = self.predict_next(ids, temperature)
            if nxt == self.PAD:
                break
            ids.append(nxt)
            out.append(nxt)
            if len(ids) > self.max_seq_len:
                ids = ids[-self.max_seq_len:]
        return self.decode(out)

    def score_perplexity(self, text: str) -> float:
        """Compute average cross-entropy loss over all tokens in *text*.

        Lower values mean the model thinks the text is more likely. Used for
        LLM-guided mutation selection: score each candidate mutation prompt and
        pick the one the model finds most coherent.

        This uses Tensor Engine's fused softmax-cross-entropy over only the
        real (non-padding) prediction positions, rather than a hand-written
        exp/log loop over ``get_data()``.
        """
        raw = [min(255, ord(c)) for c in text[:self.max_seq_len]]
        raw = [i for i in raw if i != self.PAD]
        if len(raw) < 2:
            return 10.0

        padded = raw + [self.PAD] * (self.max_seq_len - len(raw))
        logits = self.forward([padded]).reshape([self.max_seq_len, self.vocab_size])

        positions = list(range(len(raw) - 1))
        index = te.Tensor([float(p) for p in positions], [len(positions)])
        selected = logits.index_select(0, index)
        labels = te.Labels([padded[p + 1] for p in positions])
        loss = te.SoftmaxCrossEntropyLoss().forward_from_labels(selected, labels, -1)
        return float(loss.get_data()[0])

    def score_with_fallback(self, text: str) -> float:
        """D6: config-gated scorer that prefers real TE but falls back gracefully.

        When ``use_real_te_scorer`` is enabled and the model has been loaded
        from a checkpoint, delegates to the Rust backend's ``score_perplexity``.
        Otherwise uses a simple Python fallback (constant score) so callers
        always get a numeric result even when the real scorer isn't available.
        """
        if self._use_real_te_scorer and self._model is not None:
            try:
                return self._model.score_perplexity(text)
            except Exception:
                # Real scorer failed; fall back below.
                pass
        # Fallback: constant score that doesn't differentiate text quality.
        # Callers should prefer the real scorer when available.
        return 5.0

    def num_parameters(self) -> int:
        return sum(len(p.get_data()) for p in self._params)

    def parameters(self) -> List[Any]:
        return list(self._params)

    def state_dict(self) -> Dict[str, Any]:
        """Return ``{p0..pN: float32 ndarray}`` in parameter order.

        Tensors are flattened to 1-D so checkpoints stay readable by the
        pre-Embedding code (old files stored ``p.get_data()`` directly).
        """
        if NUMPY_AVAILABLE:
            return {
                f"p{i}": np.asarray(p.get_data(), dtype=np.float32)
                for i, p in enumerate(self._params)
            }
        return {f"p{i}": list(p.get_data()) for i, p in enumerate(self._params)}

    def load_parameters(self, state: Dict[str, Any]) -> None:
        """Restore weights from a checkpoint dict (keys ``p0..pN``).

        Values may be 1-D flat arrays (old checkpoints) or shaped arrays (new
        Tensor Engine SafeTensors output); both are flattened here.
        """
        if len(state) != len(self._params):
            raise ValueError(
                f"checkpoint has {len(state)} tensors but model has {len(self._params)}"
            )
        for i, p in enumerate(self._params):
            key = f"p{i}"
            if key not in state:
                raise KeyError(f"checkpoint is missing tensor '{key}'")
            p.set_data(_as_flat_f32(state[key]))

    @property
    def optimizer_step(self) -> int:
        return self._optim_step

    # ── persistence (real weights, SafeTensors) ───────────────────────────

    def load_checkpoint(self, path: str) -> Dict[str, Any]:
        """Load real weights + architecture from a train_dgm.py checkpoint.

        The .safetensors file holds ``p0..pN`` float32 tensors in the same
        order as ``embed -> blocks -> proj`` parameters; the sidecar .json
        carries the architecture (d_model, d_ff, num_layers, num_heads,
        max_seq_len, vocab_size).
        """
        path = str(path)
        json_path = path + ".json"
        if not os.path.exists(json_path):
            # Sidecar JSON is named by replacing the extension (checkpoint_step_1000.json).
            stripped = path[:-len(".safetensors")] if path.endswith(".safetensors") else path
            alt = stripped + ".json"
            if os.path.exists(alt):
                json_path = alt
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Checkpoint metadata not found: {json_path}")
        with open(json_path, "r") as f:
            meta = json.load(f)

        self.vocab_size = int(meta.get("vocab_size", self.VOCAB_SIZE))
        self.max_seq_len = int(meta.get("max_seq_len", self.max_seq_len))
        self.d_model = int(meta.get("d_model", self.d_model))
        self.d_ff = int(meta.get("d_ff", self.d_ff))
        self.num_layers = int(meta.get("num_layers", self.num_layers))
        self.num_heads = int(meta.get("num_heads", self.num_heads))
        if self.d_model % self.num_heads != 0:
            raise ValueError(f"Checkpoint d_model ({self.d_model}) not divisible by num_heads ({self.num_heads})")

        self._build_layers()
        self._optimizer = te.Adam(self.lr, 0.9, 0.999, 1e-8)
        self._optim_step = 0

        state = self._read_safetensors(path)
        if len(state) != len(self._params):
            raise ValueError(
                f"checkpoint has {len(state)} tensors but model has {len(self._params)}"
            )
        for i, p in enumerate(self._params):
            key = f"p{i}"
            if key not in state:
                raise KeyError(f"checkpoint is missing tensor '{key}'")
            p.set_data(_as_flat_f32(state[key]))

        return {"tensors": len(state), "arch": {
            "vocab_size": self.vocab_size, "d_model": self.d_model, "d_ff": self.d_ff,
            "num_layers": self.num_layers, "num_heads": self.num_heads,
            "max_seq_len": self.max_seq_len,
        }}

    def save_state_dict(self, path: str) -> str:
        """Save real weights to a .safetensors archive (p0..pN, f32).

        Tensor Engine's ``save_safetensors`` is used when the binding exports
        it (it always does in dgm_engine); the `safetensors` package is the
        fallback for a plain tensor_engine install.
        """
        path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tensors = {f"p{i}": p for i, p in enumerate(self._params)}
        saver = getattr(te, "save_safetensors", None) if RUST_BINDINGS_AVAILABLE else None
        if saver is not None:
            Path(path).write_bytes(saver(tensors))
        elif SAFETENSORS_AVAILABLE:
            from safetensors.numpy import save_file
            save_file(self.state_dict(), path)
        else:
            raise RuntimeError("safetensors is required to save RustGenerationModel weights")
        return path

    @staticmethod
    def _read_safetensors(path: str) -> Dict[str, List[float]]:
        """Read a .safetensors file into {name: flat f32 list}.

        Prefers Tensor Engine's loader, which also reads checkpoints written
        by the old numpy-only path (they are ordinary SafeTensors archives).
        """
        loader = getattr(te, "load_safetensors", None) if RUST_BINDINGS_AVAILABLE else None
        if loader is not None:
            loaded = loader(Path(path).read_bytes(), False)
            return {name: _as_flat_f32(tensor.get_data()) for name, tensor in loaded.items()}
        if SAFETENSORS_AVAILABLE:
            from safetensors.numpy import load_file
            data = load_file(path)
            return {k: list(v.astype("float32").reshape(-1)) for k, v in data.items()}
        # Fallback: built-in pure-Python parser.
        loaded = SafeTensorsLoader.load_tensors(path)
        out: Dict[str, List[float]] = {}
        for name, info in loaded.get("_tensor_info", {}).items():
            if not isinstance(info, dict):
                continue
            data_bytes = loaded.get(name)
            if data_bytes is None:
                continue
            out[name] = [struct.unpack("<f", data_bytes[i:i + 4])[0] for i in range(0, len(data_bytes), 4)]
        return out


class TensorBackend:
    """High-level Python wrapper for Tensor-Engine runtime.
    
    Provides a clean Python API over the Rust PyO3 bindings,
    with fallback to pure Python when bindings aren't compiled.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {
            "num_layers": 12,
            "num_heads": 12,
            "hidden_size": 768,
            "max_tokens": 2048,
            "temperature": 0.7,
            "backend": "rust" if RUST_BINDINGS_AVAILABLE else "python",
        }
        
        self._model = None
        self._optimizer = None
        self._loss_fn = None
        self._server_url = None
        
        # Wavefunction-driven state (UFIE on T9)
        self._wavefunction_engine: Optional[Any] = WavefunctionEngine(dimension=9, dt=0.01) if WAVEFUNCTION_AVAILABLE else None
        self._psi: Optional[WavefunctionState] = None  # current wavefunction state
        
        # Neuroplastic Transformer (NPT) attention
        self._npt: Optional[Any] = NPTAttentionForward(dimension=9, num_heads=4) if NPT_AVAILABLE else None
        
        # SafeTensors loaded tensors (populated by load_model)
        self._loaded_tensors: Dict[str, Any] = {}
        
        # D6: config-gated real TE checkpoint scorer. When enabled, the backend
        # uses the Rust model's score_perplexity (Tensor Engine fused loss)
        # instead of a Python fallback. The byte-model fallback is kept for
        # checkpoints that don't have a matching registry entry.
        self._use_real_te_scorer = bool(self.config.get("use_real_te_scorer", False))
        
        if self.config["backend"] == "rust" and RUST_BINDINGS_AVAILABLE:
            self._init_rust_backend()
        else:
            self._init_python_fallback()

    def _score_with_fallback(self, text: str) -> float:
        """D6: config-gated scorer that prefers real TE but falls back gracefully.

        When ``use_real_te_scorer`` is enabled and the model has been loaded
        from a checkpoint, delegates to the Rust backend's ``score_perplexity``.
        Otherwise uses a simple Python fallback (constant score) so callers
        always get a numeric result even when the real scorer isn't available.
        """
        if self._use_real_te_scorer and self._model is not None:
            try:
                return self._model.score_perplexity(text)
            except Exception:
                # Real scorer failed; fall back below.
                pass
        # Fallback: constant score that doesn't differentiate text quality.
        # Callers should prefer the real scorer when available.
        return 5.0
    
    def _init_rust_backend(self):
        """Initialize the Rust generation model.

        Builds the real byte-level generator (embed -> TransformerBlocks ->
        output projection) and, when a ``model_path`` is configured, restores
        its weights from a train_dgm.py SafeTensors checkpoint.
        """
        try:
            self._model = RustGenerationModel(
                vocab_size=int(self.config.get("vocab_size", RustGenerationModel.VOCAB_SIZE)),
                d_model=int(self.config.get("hidden_size", self.config.get("d_model", 64))),
                d_ff=int(self.config.get("ff_size", self.config.get("d_ff", 256))),
                num_layers=int(self.config.get("num_layers", 2)),
                num_heads=int(self.config.get("num_heads", 4)),
                max_seq_len=int(self.config.get("max_seq_len", 128)),
                lr=float(self.config.get("lr", 3e-4)),
            )

            model_path = self.config.get("model_path")
            if model_path and os.path.exists(model_path):
                info = self._model.load_checkpoint(model_path)
                print(f"Loaded trained checkpoint ({info['tensors']} tensors, arch={info['arch']})")
            
            # Initialize wavefunction state on T9 from model norm as seed
            if self._wavefunction_engine is not None:
                param_norm = math.sqrt(sum(
                    sum(v * v for v in p.get_data()) for p in self._model.parameters()
                )) if self._model.parameters() else 1.0
                seed = [param_norm / math.sqrt(9)] * 9
                self._psi = self._wavefunction_engine.initialize(seed=seed)
                print(f"Wavefunction initialized on T9 (norm={self._psi.norm:.4f})")

            # Adam takes individual parameters, not a tuple for betas.
            self._optimizer = te.Adam(
                lr=float(self.config.get("lr", 3e-4)),
                beta1=0.9,
                beta2=0.999,
                eps=1e-8,
            )

            # Losses come from Tensor Engine (see TensorBackend.train_step).
            self._loss_fn_ce = None
            self._loss_fn_mse = None

            # D6: expose the scorer through TensorBackend so callers can use
            # config-gated scoring without knowing which backend is active.
            self.score_with_fallback = self._score_with_fallback

        except Exception as e:
            print(f"Warning: Failed to initialize Rust backend: {e}")
            self.config["backend"] = "python"
            self._init_python_fallback()
    
    def _init_python_fallback(self):
        """Initialize pure Python fallback implementation (real numpy math)."""
        self._model = PythonTransformerFallback(self.config)
        self._optimizer = PythonOptimizerFallback(lr=float(self.config.get("lr", 1e-3)))
        self._loss_fn_ce = PythonCrossEntropyLoss()
        self._loss_fn_mse = PythonMSELoss()
    
    def load_model(self, path: str) -> Dict[str, Any]:
        """Load model weights from SafeTensors checkpoint.
        
        Attempts to parse the .safetensors binary format directly using
        the built-in SafeTensorsLoader. Falls back to Rust bindings if
        available, which may have more optimized loading.
        
        Args:
            path: Path to .safetensors file
            
        Returns:
            Dict with 'metadata', 'tensor_info', and 'loaded_tensors'
        """
        try:
            # Try SafeTensorsLoader first (universal, no dependencies)
            loaded = SafeTensorsLoader.load_tensors(path)
            
            self._loaded_tensors = {
                k: v for k, v in loaded.items() 
                if k not in ('__metadata__', '_tensor_info')
            }
            
            result = {
                'status': 'success',
                'metadata': loaded.get('__metadata__', {}),
                'tensor_count': len(self._loaded_tensors),
                'tensors_loaded': list(self._loaded_tensors.keys()),
                'header_size': SafeTensorsLoader.parse_header(path).get('header_size', 0),
            }
            
            print(f"Loaded {result['tensor_count']} tensors from {path}")
            return result
            
        except Exception as e:
            # Fall back to Rust bindings if available
            if self.config["backend"] == "rust" and RUST_BINDINGS_AVAILABLE and self._model:
                try:
                    rust_result = self._model.load_weights(path)
                    return {'status': 'rust_fallback', 'result': str(rust_result)}
                except Exception as rust_e:
                    pass
            
            # Final fallback: Python transformer
            if hasattr(self, '_model') and hasattr(self._model, 'load_weights'):
                return self._model.load_weights(path)
            
            return {
                'status': 'error',
                'error': str(e),
                'message': f"Failed to load SafeTensors: {e}. Ensure the file exists and is valid."
            }
    
    def get_loaded_tensor(self, name: str) -> Optional[Any]:
        """Get a loaded tensor by name."""
        return self._loaded_tensors.get(name)
    
    def get_loaded_tensor_info(self, name: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a loaded tensor by name."""
        if name in self._loaded_tensors:
            tensor = self._loaded_tensors[name]
            return {
                'name': name,
                'has_data': isinstance(tensor, bytes),
                'size_bytes': len(tensor) if isinstance(tensor, bytes) else 0,
            }
        return None
    
    def inference(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: float = 1.0,
    ) -> TensorResult:
        """Run inference through the model.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0-1.0)
            top_p: Nucleus sampling parameter
            
        Returns:
            TensorResult with output and metadata
        """
        start_time = time.time()
        
        server_url = self.config.get("server_url")
        if server_url:
            # Route through the Tensor-Engine HTTP server.
            output = self._infer_via_server(
                messages,
                max_tokens=max_tokens or self.config.get("max_tokens", 2048),
                temperature=temperature if temperature is not None else self.config.get("temperature", 0.7),
                server_url=server_url,
            )
        elif self.config["backend"] == "rust" and RUST_BINDINGS_AVAILABLE:
            max_tok = max_tokens or self.config.get("max_tokens", 2048)
            temp = temperature if temperature is not None else self.config.get("temperature", 0.7)
            
            # Modulate temperature via wavefunction phase coherence.
            # High coherence (constructive interference) → lower temp (exploit)
            # Low coherence (destructive interference) → higher temp (explore)
            if self._psi is not None and self._wavefunction_engine is not None:
                coherence = self._wavefunction_engine.get_phase_coherence(self._psi)
                # Map coherence [0,1] to a temperature multiplier [0.5, 2.0]
                wf_temp_mult = 0.5 + 1.5 * (1.0 - coherence)
                temp = max(0.1, min(2.0, temp * wf_temp_mult))
            
            # Flatten messages into a prompt string, generate real text.
            prompt = self._messages_to_tensor(messages)
            output = self._model.generate(prompt, max_tokens=max_tok, temperature=temp)
            
        else:
            output = self._model.inference(
                messages,
                max_tokens=max_tokens or self.config.get("max_tokens", 2048),
                temperature=temperature if temperature is not None else self.config.get("temperature", 0.7),
            )
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        return TensorResult(
            output=output,
            tokens_generated=len(output.split()) if isinstance(output, str) else 0,
            latency_ms=elapsed_ms,
            confidence=self._compute_confidence(output),
        )
    
    def train_step(
        self,
        logits: Any,
        targets: Any,
        loss_fn: Optional[str] = None,
    ) -> TrainingResult:
        """Execute a single REAL training step.

        Backpropagates the actual loss through the model graph and updates the
        model weights with the optimizer:

        - rust backend: the loss tensor is kept on the autograd graph,
          ``.backward()`` is called on the loss tensor itself, then Adam steps
          over the real parameter gradients.
        - python fallback: the loss function returns a real scalar plus the
          gradient w.r.t. the logits, which is backpropagated through the MLP
          with real chain-rule math before the optimizer update.

        ``loss_fn`` is 'ce' (cross-entropy; targets are class ids or one-hot)
        or 'mse' (mean squared error).  Defaults to 'mse'.

        Raises on failure instead of silently reporting loss 0.0.

        Args:
            logits: Model output (rust: PyTensor; fallback: numpy array)
            targets: Target tensor (rust: PyTensor one-hot; fallback: numpy)
            loss_fn: Loss function name ('ce' or 'mse')

        Returns:
            TrainingResult with real loss, gradient norm, and timing
        """
        start_time = time.time()
        fn = (loss_fn or "mse").lower()
        use_rust = self.config["backend"] == "rust" and RUST_BINDINGS_AVAILABLE and self._model is not None

        if use_rust:
            # Build a real loss tensor kept on the autograd graph using Tensor
            # Engine's fused loss classes. Both return the mean per row, which
            # is the per-position loss for [B, S, V] logits.
            if fn == "ce":
                loss_t = te.SoftmaxCrossEntropyLoss().forward(logits, targets, -1)
            else:
                loss_t = te.MSELoss().forward(logits, targets)

            # Real backward through the autograd graph.
            loss_t.backward()

            loss_data = loss_t.get_data()
            if isinstance(loss_data, list):
                loss_value = float(sum(loss_data) / len(loss_data)) if loss_data else 0.0
            else:
                loss_value = float(loss_data)

            # Real gradient norm captured BEFORE the optimizer zeroes grads.
            grad_norm = self._compute_gradient_norm()

            # Real Adam step over the real parameter gradients.
            params = self._model.parameters()
            n_updated = sum(len(p.get_data()) for p in params) if params else 0
            if params:
                self._optimizer.step(params)
                self._optimizer.zero_grad(params)
        else:
            loss_fn_obj = self._loss_fn_ce if fn == "ce" else self._loss_fn_mse
            loss_value = loss_fn_obj.forward(logits, targets)   # real scalar loss
            dlogits = loss_fn_obj.grad(logits, targets)         # real gradient w.r.t. logits
            self._model.backward(dlogits)                       # real chain rule into params
            grad_norm = self._compute_gradient_norm()
            self._optimizer.step(self._model.grads, self._model.params)
            self._optimizer.zero_grad(self._model.grads)
            n_updated = self._model.num_parameters()

        elapsed_ms = (time.time() - start_time) * 1000

        return TrainingResult(
            loss=float(loss_value),
            gradient_norm=grad_norm,
            parameters_updated=n_updated,
            duration_ms=elapsed_ms,
        )
    
    def _messages_to_tensor(self, messages: List[Dict[str, str]]) -> str:
        """Flatten a message list into a single prompt string."""
        return "\n".join([f"{m['role']}: {m['content']}" for m in messages])

    def _infer_via_server(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        server_url: str,
    ) -> str:
        """POST a chat-completion request to the Tensor-Engine HTTP server."""
        import json as _json
        from urllib.request import Request, urlopen

        url = f"{server_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": self.config.get("server_model", "default"),
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        data = _json.dumps(payload).encode("utf-8")
        req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(req, timeout=120) as resp:
            body = _json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices", [])
            if choices:
                msg = choices[0].get("message", {})
                return msg.get("content", "") if isinstance(msg, dict) else str(msg)
            return ""
    
    def _compute_confidence(self, output: str) -> float:
        """Estimate confidence of the output."""
        if not output or len(output) == 0:
            return 0.0
        
        # Simple heuristic: higher for longer, more coherent outputs
        length_factor = min(len(output) / 100.0, 1.0)
        coherence = 1.0 - (output.count('\n\n') / max(len(output), 1))
        
        return round(length_factor * coherence, 4)
    
    def _compute_gradient_norm(self) -> float:
        """Compute the real L2 norm of the current parameter gradients."""
        use_rust = self.config["backend"] == "rust" and RUST_BINDINGS_AVAILABLE and self._model is not None
        if use_rust:
            total = 0.0
            for p in self._model.parameters():
                g = p.grad()
                if g:
                    total += sum(x * x for x in g)
            return math.sqrt(total)

        model = getattr(self, "_model", None)
        if model is not None and hasattr(model, "grads"):
            total = sum(float((g * g).sum()) for g in model.grads.values())
            return math.sqrt(total)
        return 0.0
    
    # -- Wavefunction evolution (UFIE on T9) ----------------------------------------
    
    def evolve_wavefunction(self, steps: int = 100) -> Dict[str, Any]:
        """Evolve the wavefunction on T9 via Stormer-Verlet integration.
        
        Returns evolution results including energy conservation metrics.
        If no wavefunction engine is available, returns an empty dict.
        """
        if self._wavefunction_engine is None or self._psi is None:
            return {"error": "wavefunction not available"}
        
        result = self._wavefunction_engine.evolve(self._psi, steps=steps)
        self._psi = result["final_state"]
        
        return {
            "norm": self._psi.norm,
            "phase": self._psi.phase,
            "coherence": self._wavefunction_engine.get_phase_coherence(self._psi),
            "interference": self._wavefunction_engine.get_interference_pattern(self._psi),
            "energy_conservation": result["energy_conservation"],
        }
    
    def get_wavefunction_state(self) -> Optional[Dict[str, Any]]:
        """Serialize the current wavefunction state for checkpointing."""
        if self._psi is None:
            return None
        return {
            "amplitudes": self._psi.amplitudes,
            "phase": self._psi.phase,
            "dimension": self._psi.dimension,
            "norm": self._psi.norm,
        }
    
    def load_wavefunction_state(self, state: Dict[str, Any]) -> bool:
        """Restore wavefunction state from a checkpoint dict."""
        if self._wavefunction_engine is None or not state:
            return False
        try:
            self._psi = WavefunctionState(
                amplitudes=state["amplitudes"],
                phase=state.get("phase", 0.0),
                dimension=state.get("dimension", 9),
            )
            return True
        except Exception:
            return False
    
    # -- NPT attention on wavefunction amplitudes -------------------------------------
    
    def npt_attention(
        self,
        query_amplitudes: List[List[float]],
        key_amplitudes: List[List[float]],
        value_vectors: List[List[float]],
        temperature: float = 1.0,
    ) -> Dict[str, Any]:
        """Run Neuroplastic Transformer attention on wavefunction phasors.
        
        Attention weights emerge from constructive/destructive interference
        between query-key phase differences rather than dot products.
        
        Returns dict with attended_values, attention_weights, phase_coherence.
        """
        if self._npt is None:
            return {"error": "NPT attention not available"}
        
        return self._npt.forward(
            query_amplitudes=query_amplitudes,
            key_amplitudes=key_amplitudes,
            value_vectors=value_vectors,
            temperature=temperature,
            plasticity_enabled=True,
        )
    
    def save_checkpoint(self, path: str) -> str:
        """Save the REAL model weights and wavefunction state to disk.

        Rust backend delegates to the engine's state serializer; the Python
        fallback writes the actual numpy weights to a .npz archive (plus a
        small config metadata file).  The wavefunction state Psi is saved as
        a JSON sidecar alongside the SafeTensors weights.
        """
        if self._model is None:
            raise RuntimeError("No model initialized to checkpoint.")

        saved = self._model.save_state_dict(path)

        # Write config + wavefunction metadata
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        meta = {**self.config, "saved_at": time.time()}
        
        # Persist wavefunction state for continuity across checkpoints
        wf_state = self.get_wavefunction_state()
        if wf_state is not None:
            meta["wavefunction_state"] = wf_state
        
        with open(path + '.json', 'w') as f:
            json.dump(meta, f, indent=2)

        return saved


class PythonTransformerFallback:
    """Real pure-Python/numpy MLP fallback (used when Rust bindings are absent).

    A two-layer ReLU network over byte-level character ids (vocab 256).  The
    forward pass produces real logits, ``backward`` propagates real
    chain-rule gradients, ``inference`` samples from the real distribution,
    and load/save touch real weights.
    """

    def __init__(self, config: Dict[str, Any]):
        if not NUMPY_AVAILABLE:
            raise RuntimeError("PythonTransformerFallback requires numpy.")
        self.config = config
        self.vocab = 256
        self.hidden = int(config.get("hidden_size", 128))
        self.max_tokens = int(config.get("max_tokens", 2048))
        self.temperature = float(config.get("temperature", 0.7))

        rng = np.random.default_rng(0)
        s_in = 1.0 / math.sqrt(self.vocab)
        s_h = 1.0 / math.sqrt(self.hidden)
        self.params: Dict[str, np.ndarray] = {
            "W1": rng.uniform(-s_in, s_in, (self.vocab, self.hidden)),
            "b1": np.zeros(self.hidden),
            "W2": rng.uniform(-s_h, s_h, (self.hidden, self.vocab)),
            "b2": np.zeros(self.vocab),
        }
        self.grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._cache: Optional[Tuple[np.ndarray, np.ndarray]] = None

    # ── forward / backward (real math) ────────────────────────────────────

    def _logits(self, char_ids: np.ndarray) -> np.ndarray:
        """Forward a [N] char-id array to [N, vocab] logits."""
        x = np.eye(self.vocab, dtype=np.float64)[char_ids]
        h = np.maximum(x @ self.params["W1"] + self.params["b1"], 0.0)
        logits = h @ self.params["W2"] + self.params["b2"]
        self._cache = (x, h)
        return logits

    def backward(self, dlogits: np.ndarray) -> None:
        """Backpropagate the real gradient w.r.t. logits into ``self.grads``."""
        if self._cache is None:
            raise RuntimeError("backward() called without a preceding forward pass.")
        x, h = self._cache
        self.grads["W2"] = h.T @ dlogits
        self.grads["b2"] = dlogits.sum(axis=0)
        dh = dlogits @ self.params["W2"].T
        dpre = dh * (h > 0.0)
        self.grads["W1"] = x.T @ dpre
        self.grads["b1"] = dpre.sum(axis=0)
        self._cache = None

    # ── introspection ─────────────────────────────────────────────────────

    def parameters(self) -> List[np.ndarray]:
        return list(self.params.values())

    def num_parameters(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    # ── inference (real sampling) ─────────────────────────────────────────

    def forward(self, input_data: Any, max_tokens: int, temperature: float) -> str:
        """Generate text from Tensor-Engine style float-encoded prompt input."""
        if isinstance(input_data, dict):
            prompt = input_data.get("text", "")
        else:
            prompt = "".join(chr(min(255, max(0, int(round(c * 255))))) for c in list(input_data)[:512])
        return self.inference(
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def inference(self, messages: List[Dict[str, str]], max_tokens: int = 2048,
                  temperature: float = 0.7) -> str:
        prompt = "\n".join([f"{m['role']}: {m['content']}" for m in messages])
        return self._generate(prompt, max_tokens=max_tokens, temperature=temperature)

    def _generate(self, prompt: str, max_tokens: int = 2048, temperature: float = 0.7,
                  window: int = 64) -> str:
        ids = [min(255, ord(c)) for c in prompt[-window:]]
        out: List[int] = []
        for _ in range(max(1, int(max_tokens))):
            logits = self._logits(np.asarray(ids[-window:], dtype=np.int64))[-1]
            if temperature <= 0.0:
                nxt = int(logits.argmax())
            else:
                z = logits / max(temperature, 1e-6)
                e = np.exp(z - z.max())
                p = e / e.sum()
                nxt = int(np.random.choice(self.vocab, p=p))
            ids.append(nxt)
            out.append(nxt)
        return bytes(out).decode("utf-8", errors="replace")

    # ── persistence (real weights) ────────────────────────────────────────

    def load_weights(self, path: str) -> str:
        """Load real weights from a .safetensors (or legacy .npz) archive."""
        path = str(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Weights file not found: {path}")
        loaded = 0
        if path.endswith(".npz"):
            data = np.load(path, allow_pickle=False)
            for k in self.params:
                if k in data:
                    self.params[k] = np.asarray(data[k], dtype=np.float64).reshape(self.params[k].shape)
                    loaded += 1
        else:
            if SAFETENSORS_AVAILABLE:
                data = _st_load_file(path)
            else:
                data = {k: np.frombuffer(bytes(v), dtype=np.float32) for k, v in SafeTensorsLoader.load_tensors(path).items()}
            for k in self.params:
                if k in data:
                    self.params[k] = np.asarray(data[k], dtype=np.float64).reshape(self.params[k].shape)
                    loaded += 1
        return f"loaded {loaded} tensors from {path} (Python fallback)"

    def save_state_dict(self, path: str) -> str:
        """Save real weights to a .safetensors archive (fallback path)."""
        path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.astype(np.float32) for k, v in self.params.items()}
        if SAFETENSORS_AVAILABLE:
            _st_save_file(tensors, path)
        else:
            # Dependency-free fallback writer.
            SafeTensorsLoader.save_tensor_to_file(path, tensors)
        return f"state saved to {path} (Python fallback)"


class PythonOptimizerFallback:
    """Real Adam optimizer for the numpy fallback model."""

    def __init__(self, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._t = 0
        self._m: Dict[str, np.ndarray] = {}
        self._v: Dict[str, np.ndarray] = {}

    def step(self, grads: Dict[str, np.ndarray], params: Dict[str, np.ndarray]) -> None:
        """Apply a real Adam update to params using the real gradients."""
        if not grads:
            return
        self._t += 1
        t = self._t
        for k, g in grads.items():
            if k not in self._m:
                self._m[k] = np.zeros_like(g)
                self._v[k] = np.zeros_like(g)
            self._m[k] = self.beta1 * self._m[k] + (1 - self.beta1) * g
            self._v[k] = self.beta2 * self._v[k] + (1 - self.beta2) * g * g
            m_hat = self._m[k] / (1.0 - self.beta1 ** t)
            v_hat = self._v[k] / (1.0 - self.beta2 ** t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self, grads: Optional[Dict[str, np.ndarray]] = None) -> None:
        if grads is not None:
            for k in grads:
                grads[k].fill(0.0)


class PythonCrossEntropyLoss:
    """Real cross-entropy loss over numpy logits (any leading dimensions)."""

    def forward(self, predictions: Any, targets: Any) -> float:
        if not NUMPY_AVAILABLE:
            raise RuntimeError("PythonCrossEntropyLoss requires numpy.")
        logits = np.asarray(predictions, dtype=np.float64)
        tgt = self._target_ids(logits, targets)
        flat = logits.reshape(-1, logits.shape[-1])
        m = flat.max(axis=-1, keepdims=True)
        e = np.exp(flat - m)
        p = e / e.sum(axis=-1, keepdims=True)
        nll = -np.log(np.clip(p[np.arange(flat.shape[0]), tgt], 1e-12, 1.0))
        self._p = p
        self._tgt = tgt
        return float(nll.mean())

    @staticmethod
    def _target_ids(logits: np.ndarray, targets: Any) -> np.ndarray:
        tgt = np.asarray(targets)
        if tgt.shape == logits.shape:
            tgt = tgt.reshape(-1, logits.shape[-1]).argmax(axis=-1)
        return tgt.reshape(-1).astype(np.int64)

    def grad(self, predictions: Any, targets: Any) -> np.ndarray:
        """Real dLoss/dlogits = (softmax(logits) - onehot(target)) / N."""
        if getattr(self, "_p", None) is None:
            raise RuntimeError("grad() called before forward().")
        g = self._p.copy()
        g[np.arange(g.shape[0]), self._tgt] -= 1.0
        return g / g.shape[0]


class PythonMSELoss:
    """Real mean-squared-error loss over numpy arrays."""

    def forward(self, predictions: Any, targets: Any) -> float:
        if not NUMPY_AVAILABLE:
            raise RuntimeError("PythonMSELoss requires numpy.")
        pred = np.asarray(predictions, dtype=np.float64)
        tgt = np.asarray(targets, dtype=np.float64)
        self._diff = pred - tgt
        return float((self._diff ** 2).mean())

    def grad(self, predictions: Any, targets: Any) -> np.ndarray:
        """Real dLoss/dpredictions = 2 * diff / num_elements."""
        if getattr(self, "_diff", None) is None:
            raise RuntimeError("grad() called before forward().")
        return 2.0 * self._diff / self._diff.size

"""
Open-Ended Archive Manager for Darwin Gödel Machine.

Implements a diversity-aware repository that stores agent versions
with metadata including fitness scores, novelty metrics, and parent
relationships. Uses sliding window strategy to prevent bloat while
preserving interesting evolutionary stepping stones.
"""

import json
import hashlib
import time
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import deque

try:
    from .post_quantum_crypto import PostQuantumArchiveSigner, SignatureRecord
    PQ_CRYPTO_AVAILABLE = True
except ImportError:
    PQ_CRYPTO_AVAILABLE = False

try:
    from .hilbert_curve import SkillingHilbert9D, HilbertMemoryMapper
    HILBERT_AVAILABLE = True
except ImportError:
    HILBERT_AVAILABLE = False


@dataclass
class AgentRecord:
    """Immutable record for a single agent version in the archive."""
    id: str
    version: int
    source_code: str
    benchmark_score: float
    novelty_metric: float
    timestamp: float
    parent_ids: List[str]
    diff_hash: str
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class NoveltyCalculator:
    """Computes novelty metrics based on code diff distance and embedding similarity."""
    
    @staticmethod
    def compute_code_diff_distance(code_a: str, code_b: str) -> float:
        """Compute Levenshtein-based diff distance between two code strings.
        
        Returns a normalized distance in [0, 1] where 0 means identical
        and 1 means completely different.
        """
        if code_a == code_b:
            return 0.0
        
        # Use simple character-level diff for efficiency
        set_a = set(code_a.split())
        set_b = set(code_b.split())
        
        if not set_a or not set_b:
            return 1.0
        
        intersection = len(set_a & set_b)
        union = len(set_a | set_b)
        
        # Jaccard distance as novelty proxy
        jaccard_distance = 1.0 - (intersection / union) if union > 0 else 1.0
        
        return round(jaccard_distance, 6)
    
    @staticmethod
    def compute_embedding_similarity(code_a: str, code_b: str) -> float:
        """Compute cosine similarity between code embeddings.
        
        Uses simple hash-based embedding for efficiency without external deps.
        Returns similarity in [0, 1].
        """
        vec_a = NoveltyCalculator._hash_to_vector(code_a)
        vec_b = NoveltyCalculator._hash_to_vector(code_b)
        
        dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return round(dot_product / (norm_a * norm_b), 6)
    
    @staticmethod
    def _hash_to_vector(code: str, dim: int = 64) -> List[float]:
        """Convert code string to a fixed-dimensional hash vector."""
        vec = [0.0] * dim
        for i, char in enumerate(code[:512]):  # Truncate for consistency
            h = hashlib.md5(f"{i}:{char}".encode()).hexdigest()
            idx = int(h[:4], 16) % dim
            vec[idx] += ord(char) / 255.0
        
        # Normalize
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        
        return vec


class ArchiveManager:
    """Manages the open-ended archive of agent versions.
    
    Implements fitness-based selection, novelty preservation, and
    sliding window eviction to maintain a diverse and manageable archive.
    """
    
    DEFAULT_MAX_SIZE = 200
    DEFAULT_WINDOW_SIZE = 20
    
    def __init__(self, archive_dir: str = None, pq_signing: bool = True,
                 max_size: int = None, window_size: int = None):
        self.archive_dir = Path(archive_dir) if archive_dir else Path("data/archive")
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        
        self._max_size = max_size or self.DEFAULT_MAX_SIZE
        self._window_size = window_size or self.DEFAULT_WINDOW_SIZE
        
        self._agents: Dict[str, AgentRecord] = {}
        self._novelty_calc = NoveltyCalculator()
        self._version_counter = 0
        
        # Post-quantum cryptographic signer
        self._pq_signer = PostQuantumArchiveSigner() if PQ_CRYPTO_AVAILABLE and pq_signing else None
        
        # 9D Hilbert memory mapper for locality-aware eviction
        self._hilbert_mapper = HilbertMemoryMapper(dimension=9, bits_per_dim=8) if HILBERT_AVAILABLE else None
        self._agent_hilbert_indices: Dict[str, int] = {}  # agent_id -> hilbert_index
        
        self._load_archive()
    
    def _load_archive(self):
        """Load existing archive from disk."""
        archive_file = self.archive_dir / "archive.json"
        
        if archive_file.exists():
            try:
                with open(archive_file, 'r') as f:
                    data = json.load(f)
                
                for item in data.get("agents", []):
                    record = AgentRecord(**item)
                    self._agents[record.id] = record
                
                self._version_counter = data.get("version_counter", 0)
                print(f"Loaded {len(self._agents)} agents from archive")
            except Exception as e:
                print(f"Warning: Failed to load archive: {e}")
                self._agents = {}
        else:
            print("Starting with empty archive")
        
        # Prune on load in case archive was over limit before
        self._evict_if_needed()
    
    def _save_archive(self):
        """Persist archive to disk."""
        archive_file = self.archive_dir / "archive.json"
        
        data = {
            "version_counter": self._version_counter,
            "agents": [asdict(agent) for agent in self._agents.values()],
        }
        
        # Write atomically
        temp_file = str(archive_file) + ".tmp"
        with open(temp_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        import os
        os.replace(temp_file, str(archive_file))
    
    def add_agent(
        self,
        id: str,
        code: str,
        score: float,
        novelty: float,
        parent_ids: List[str],
        version: Optional[int] = None,
        metadata: Dict[str, Any] = None,
    ) -> AgentRecord:
        """Add a new agent to the archive.
        
        Args:
            id: Unique identifier for the agent
            code: Source code of the agent
            score: Benchmark fitness score
            novelty: Novelty metric value
            parent_ids: List of parent agent IDs
            version: Version number (auto-assigned if None)
            metadata: Additional metadata
            
        Returns:
            The created AgentRecord
        """
        self._version_counter += 1
        
        # Compute diff hash from parent code
        diff_hash = hashlib.sha256(code.encode()).hexdigest()[:16]
        
        record = AgentRecord(
            id=id,
            version=version or self._version_counter,
            source_code=code,
            benchmark_score=score,
            novelty_metric=novelty,
            timestamp=time.time(),
            parent_ids=parent_ids,
            diff_hash=diff_hash,
            metadata=metadata or {},
        )
        
        self._agents[id] = record
        
        # Compute Hilbert memory index from agent features for locality-aware eviction.
        # The9D coordinate encodes: [fitness, novelty, version, code_hash, timestamp,
        # latency, parent_count, signature_strength, entropy].
        if self._hilbert_mapper is not None:
            try:
                coords = self._agent_to_hilbert_coords(record)
                hi = self._hilbert_mapper.curve.coordinate_to_index(coords)
                self._agent_hilbert_indices[id] = hi.index
            except Exception:
                pass  # Non-fatal: fall back to fitness-based eviction
        
        # Sign with post-quantum crypto if available
        if self._pq_signer is not None:
            try:
                sig = self._pq_signer.sign_agent_record(asdict(record))
                record.metadata["signature"] = sig.to_dict() if hasattr(sig, "to_dict") else {
                    "scheme": "ML-KEM-768 + SPHINCS+-SHAKE-256f (Hybrid)",
                    "public_key_fingerprint": sig.public_key_fingerprint[:32],
                    "signature_data": sig.signature_data,
                    "timestamp": sig.timestamp,
                }
            except Exception:
                pass  # Non-fatal: proceed without signature
        
        # Evict if necessary
        self._evict_if_needed()
        
        # Persist
        self._save_archive()
        
        return record
    
    def select_parents(
        self,
        n: int = 2,
        method: str = "open-ended",
        fitness_weight: float = 0.5,
        novelty_weight: float = 0.5,
    ) -> List[AgentRecord]:
        """Select parent agents for evolution.
        
        Uses a combination of fitness and novelty to promote exploration
        beyond local optima while maintaining quality pressure.
        
        Args:
            n: Number of parents to select
            method: Selection strategy ('open-ended', 'fitness', 'novelty')
            fitness_weight: Weight for fitness in combined score
            novelty_weight: Weight for novelty in combined score
            
        Returns:
            List of selected AgentRecord instances
        """
        if len(self._agents) < n:
            return list(self._agents.values())
        
        agents = list(self._agents.values())
        
        if method == "fitness":
            # Tournament selection based on fitness only
            selected = self._tournament_selection(agents, n, key=lambda a: a.benchmark_score)
        
        elif method == "novelty":
            # Tournament selection based on novelty only
            selected = self._tournament_selection(agents, n, key=lambda a: a.novelty_metric)
        
        else:  # open-ended (default)
            # Combined fitness + novelty selection with softmax sampling
            import random as _random

            max_fitness = max((a.benchmark_score for a in agents), default=1.0) or 1.0
            max_novelty = max((a.novelty_metric for a in agents), default=1.0) or 1.0

            # Adaptive weights: when fitness is differentiated, weight it more
            fitness_range = max_fitness - min(a.benchmark_score for a in agents)
            adaptive_fitness_w = 0.6 + 0.3 * min(fitness_range, 1.0)
            adaptive_novelty_w = 1.0 - adaptive_fitness_w

            # Compute softmax logits from combined score
            scored_agents = []
            for agent in agents:
                norm_fitness = agent.benchmark_score / max_fitness if max_fitness > 0 else 0
                norm_novelty = agent.novelty_metric / max_novelty if max_novelty > 0 else 0
                combined = adaptive_fitness_w * norm_fitness + adaptive_novelty_w * norm_novelty
                scored_agents.append((agent, combined))

            # Softmax sampling — probability proportional to score
            logits = [s for _, s in scored_agents]
            max_logit = max(logits) if logits else 0
            exp_logits = [_random.expovariate(1.0 / max(max(l - max_logit + 10, 0.01), 0.01))
                          for l in logits]
            total_exp = sum(exp_logits) or 1.0
            probs = [e / total_exp for e in exp_logits]

            selected = []
            available = list(scored_agents)
            for _ in range(min(n, len(available))):
                if not available:
                    break
                # Weighted random selection without replacement
                p_vals = [p for _, p in available]
                total_p = sum(p_vals) or 1.0
                r = _random.random() * total_p
                cumulative = 0.0
                pick_idx = len(available) - 1
                for idx, (_, p) in enumerate(available):
                    cumulative += p
                    if cumulative >= r:
                        pick_idx = idx
                        break
                agent, _ = available.pop(pick_idx)
                selected.append(agent)
        
        return selected[:n]
    
    def compute_novelty(self, new_code: str, reference_codes: Optional[List[str]] = None) -> float:
        """Compute novelty metric for a new agent code.
        
        Measures how different the new code is from existing archive members.
        
        Args:
            new_code: Source code to evaluate
            reference_codes: List of reference codes (uses archive if None)
            
        Returns:
            Novelty score in [0, 1] where higher means more novel
        """
        if reference_codes is None:
            reference_codes = [a.source_code for a in self._agents.values()]
        
        if not reference_codes:
            return 1.0  # First agent is maximally novel
        
        min_distances = []
        for ref_code in reference_codes:
            distance = self._novelty_calc.compute_code_diff_distance(new_code, ref_code)
            min_distances.append(distance)
        
        # Novelty is the minimum distance to any existing agent
        novelty = min(min_distances) if min_distances else 1.0
        
        return round(novelty, 6)
    
    def get_agent(self, agent_id: str) -> Optional[AgentRecord]:
        """Retrieve an agent by ID."""
        return self._agents.get(agent_id)
    
    def rollback_to_version(self, version: int) -> Optional[AgentRecord]:
        """Find and return the agent at a specific version number."""
        for agent in self._agents.values():
            if agent.version == version:
                return agent
        
        return None
    
    def get_archive_stats(self) -> Dict[str, Any]:
        """Get statistics about the current archive."""
        if not self._agents:
            return {
                "total_agents": 0,
                "avg_fitness": 0.0,
                "avg_novelty": 0.0,
                "max_fitness": 0.0,
                "archive_size": 0,
            }
        
        agents = list(self._agents.values())
        
        return {
            "total_agents": len(agents),
            "avg_fitness": sum(a.benchmark_score for a in agents) / len(agents),
            "avg_novelty": sum(a.novelty_metric for a in agents) / len(agents),
            "max_fitness": max(a.benchmark_score for a in agents),
            "archive_size": len(agents),
        }
    
    def _agent_to_hilbert_coords(self, record: AgentRecord) -> List[int]:
        """Map an AgentRecord to 9D integer coordinates for the Hilbert curve.
        
        Each dimension encodes a normalized feature of the agent:
        0: fitness, 1: novelty, 2: version, 3: code hash entropy,
        4: timestamp (relative), 5: parent count, 6: diff hash entropy,
        7: code length, 8: metadata richness.
        """
        max_coord = (1 << 8) - 1  # bits_per_dim=8 → [0, 255]
        
        def _norm(val: float, lo: float = 0.0, hi: float = 1.0) -> int:
            """Normalize a value to [0, max_coord]."""
            if hi <= lo:
                return max_coord // 2
            frac = max(0.0, min(1.0, (val - lo) / (hi - lo)))
            return int(frac * max_coord)
        
        # Entropy of a hex string (proxy for code complexity)
        def _hex_entropy(h: str) -> float:
            if not h:
                return 0.0
            freq = {}
            for c in h:
                freq[c] = freq.get(c, 0) + 1
            length = len(h)
            import math as _m
            ent = -sum((cnt / length) * _m.log2(cnt / length) for cnt in freq.values())
            return ent  # max ~4 for hex chars
        
        return [
            _norm(record.benchmark_score, 0.0, 1.0),
            _norm(record.novelty_metric, 0.0, 1.0),
            _norm(record.version, 0, 100),
            _norm(_hex_entropy(record.diff_hash), 0.0, 4.0),
            _norm(record.timestamp, record.timestamp - 86400, record.timestamp),
            _norm(len(record.parent_ids), 0, 10),
            _norm(_hex_entropy(record.id), 0.0, 4.0),
            _norm(len(record.source_code), 0, 50000),
            _norm(len(record.metadata or {}), 0, 20),
        ]
    
    def _evict_if_needed(self):
        """Remove agents if archive exceeds size limit.
        
        Protects the most recent ``_window_size`` agents (sliding window).
        Evicts from the rest using Hilbert locality (most isolated first)
        or fitness-based fallback.
        """
        if len(self._agents) <= self._max_size:
            return
        
        # Keep the sliding window (most recent agents)
        sorted_agents = sorted(
            self._agents.values(),
            key=lambda a: a.timestamp,
            reverse=True,
        )
        
        protected_ids = set()
        for agent in sorted_agents[:self._window_size]:
            protected_ids.add(agent.id)
        
        candidates = [a for a in sorted_agents if a.id not in protected_ids]
        
        # Try Hilbert-based eviction (most isolated first)
        if self._hilbert_mapper is not None and self._agent_hilbert_indices:
            # Build (id, hilbert_index, fitness) tuples for candidates
            indexed = []
            for a in candidates:
                hi = self._agent_hilbert_indices.get(a.id)
                if hi is not None:
                    indexed.append((a.id, hi, a.benchmark_score))
                else:
                    indexed.append((a.id, -1, a.benchmark_score))
            
            # Sort by Hilbert index for nearest-neighbor queries
            indexed.sort(key=lambda x: x[1])
            
            # Compute nearest-neighbor distance for each candidate
            nn_distances = []
            for i, (aid, hi, fitness) in enumerate(indexed):
                min_dist = float("inf")
                for j, (bid, hj, _) in enumerate(indexed):
                    if i != j:
                        dist = abs(hi - hj)
                        min_dist = min(min_dist, dist)
                nn_distances.append((aid, min_dist, fitness))
            
            # Evict most isolated first; break ties by lowest fitness
            nn_distances.sort(key=lambda x: (-x[1], x[2]))
        else:
            # Fallback: evict lowest fitness first
            nn_distances = [(a.id, 0.0, a.benchmark_score) for a in candidates]
            nn_distances.sort(key=lambda x: x[2])
        
        # Evict until we're at capacity
        evict_idx = 0
        while len(self._agents) > self._max_size and evict_idx < len(nn_distances):
            victim_id = nn_distances[evict_idx][0]
            evict_idx += 1
            if victim_id in self._agents:
                del self._agents[victim_id]
                self._agent_hilbert_indices.pop(victim_id, None)
    
    def prune(self) -> int:
        """Explicitly prune the archive to fit within size limits.
        
        Returns the number of agents removed.
        """
        before = len(self._agents)
        self._evict_if_needed()
        self._save_archive()
        return before - len(self._agents)
    
    def stats(self) -> Dict[str, Any]:
        """Return archive health statistics."""
        agents = list(self._agents.values())
        if not agents:
            return {"total": 0, "max_size": self._max_size, "window_size": self._window_size}
        
        scores = [a.benchmark_score for a in agents]
        return {
            "total": len(agents),
            "max_size": self._max_size,
            "window_size": self._window_size,
            "utilization": len(agents) / self._max_size,
            "avg_fitness": sum(scores) / len(scores),
            "max_fitness": max(scores),
            "min_fitness": min(scores),
            "version_counter": self._version_counter,
        }
    
    def _tournament_selection(
        self,
        agents: List[AgentRecord],
        n: int,
        key,
    ) -> List[AgentRecord]:
        """Perform tournament selection from agent pool."""
        import random
        
        selected = []
        tournament_size = max(2, len(agents) // 10)
        
        for _ in range(n):
            tournament = random.sample(agents, min(tournament_size, len(agents)))
            winner = max(tournament, key=key)
            selected.append(winner)
        
        return selected
    
    def _should_select_exploratory(self, agent: AgentRecord, current_selection: List[AgentRecord]) -> bool:
        """Determine if an agent should be selected for exploratory diversity."""
        import random
        
        # Always select first few agents
        if not current_selection:
            return True
        
        # Calculate novelty of this agent relative to current selection
        if len(current_selection) > 0 and agent.source_code:
            ref_codes = [s.source_code for s in current_selection]
            novelty = self.compute_novelty(agent.source_code, ref_codes)
            
            # Select with probability proportional to novelty
            return random.random() < (0.3 + 0.7 * novelty)
        
        return True

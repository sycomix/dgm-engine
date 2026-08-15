"""
Neuroplastic Transformer (NPT) attention operating on wavefunction amplitudes.

Attention weights emerge from constructive/destructive interference patterns 
between query-key pairs, rather than fixed dot-product matrices. The phase 
difference Δθ = θ_q - θ_k modulates the attention score:
    A[q,k] = |cos(Δθ/2)|² · softmax(|cos(Δθ/2)|² / τ)

This allows attention to dynamically adjust interference patterns based on 
context, implementing neuroplasticity at the architectural level.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class NPTAttentionHead:
    """Single attention head operating on wavefunction phasors."""
    
    # Query and key are represented as complex phasors (amplitude × phase)
    query_amplitudes: List[List[float]]  # [seq_len][dim] → [[real, imag], ...]
    key_amplitudes: List[List[float]]    # Same structure
    value_amplitudes: List[List[float]]  # Value is a real vector per position
    
    def compute_interference_score(self, q_idx: int, k_idx: int) -> float:
        """Compute interference score between query and key phasors.
        
        The attention weight emerges from wave interference:
            A[q,k] = |cos(Δθ/2)|² where Δθ = θ_q - θ_k
        
        This is equivalent to the quantum mechanical transition probability
        |⟨q|k⟩|² for two states with different phases.
        
        Returns a score in [0, 1].
        """
        q_real = self.query_amplitudes[q_idx][0]
        q_imag = self.query_amplitudes[q_idx][1]
        k_real = self.key_amplitudes[k_idx][0]
        k_imag = self.key_amplitudes[k_idx][1]
        
        # Compute phase angles from arctan2
        theta_q = math.atan2(q_imag, q_real)
        theta_k = math.atan2(k_imag, k_real)
        
        delta_theta = theta_q - theta_k
        
        # Interference score: |cos(Δθ/2)|² — constructive when Δθ ≈ 0
        interference = math.cos(delta_theta / 2.0) ** 2
        
        return interference
    
    def compute_attention_weights(self, temperature: float = 1.0) -> List[List[float]]:
        """Compute full attention weight matrix via wave interference.
        
        Applies softmax over interference scores to get normalized 
        attention distribution that sums to 1 per row.
        """
        seq_len = len(self.query_amplitudes)
        weights = [[0.0] * seq_len for _ in range(seq_len)]
        
        # Compute all pairwise interference scores
        scores = [[self.compute_interference_score(i, j) for j in range(seq_len)] for i in range(seq_len)]
        
        # Apply softmax with temperature scaling
        for i in range(seq_len):
            max_score = max(scores[i])
            exp_scores = [math.exp((s - max_score) / temperature) for s in scores[i]]
            total = sum(exp_scores)
            
            if total > 0:
                weights[i] = [e / total for e in exp_scores]
            else:
                # Uniform attention if all scores are zero
                weights[i] = [1.0 / seq_len] * seq_len
        
        return weights
    
    def apply_attention(self, temperature: float = 1.0) -> List[List[float]]:
        """Apply attention to values using interference-weighted mixture.
        
        Returns the attended value for each position as a weighted sum of values,
        where weights are computed from wave interference patterns.
        """
        weights = self.compute_attention_weights(temperature)
        seq_len = len(self.query_amplitudes)
        dim = len(self.value_amplitudes[0]) if self.value_amplitudes else 0
        
        attended = [[0.0] * dim for _ in range(seq_len)]
        
        for i in range(seq_len):
            for j in range(seq_len):
                weight = weights[i][j]
                if weight > 1e-10:  # Skip negligible contributions
                    for d in range(dim):
                        attended[i][d] += weight * self.value_amplitudes[j][d]
        
        return attended


class NeuroplasticTransformerBlock:
    """Complete NPT attention layer with neuroplastic adaptation.
    
    After each forward pass, the phase offsets between query and key are 
    adjusted based on the attention outcome — stronger connections get 
    reinforced (Hebbian learning), weaker ones decay. This implements 
    synaptic plasticity at the architectural level.
    """
    
    def __init__(self, dimension: int = 9, num_heads: int = 12):
        self.dimension = dimension
        self.num_heads = num_heads
        
        # Store phase adaptation rates for neuroplasticity
        self.plasticity_rate = 0.01  # How much phases adjust per step
        self._phase_history: List[float] = []  # Track phase coherence over time
        
    def compute_attention_with_plasticity(
        self, 
        query: List[List[float]], 
        keys: List[List[float]], 
        values: List[List[float]],
        temperature: float = 1.0,
        plasticity_enabled: bool = True
    ) -> Dict[str, Any]:
        """Compute NPT attention with neuroplastic phase adaptation.
        
        Args:
            query: Query phasors [seq_len][dim] where each is [real, imag]
            keys: Key phasors in the same format
            values: Value vectors [seq_len][dim] as real floats
            temperature: Softmax temperature for attention distribution
            plasticity_enabled: Whether to adjust phases after attention
            
        Returns:
            Dict with attended values, phase shifts, and coherence metric.
        """
        seq_len = len(query)
        
        # Compute interference-based attention weights
        attention_weights = [[0.0] * seq_len for _ in range(seq_len)]
        total_attention = [[0.0]] * seq_len
        
        for i in range(seq_len):
            row_sum = 0.0
            for j in range(seq_len):
                q_real, q_imag = query[i][0], query[i][1]
                k_real, k_imag = keys[j][0], keys[j][1]
                
                theta_q = math.atan2(q_imag, q_real)
                theta_k = math.atan2(k_imag, k_real)
                delta_theta = theta_q - theta_k
                
                interference = math.cos(delta_theta / 2.0) ** 2
                attention_weights[i].append(interference)
                row_sum += interference
            
            # Normalize row
            if row_sum > 0:
                for j in range(seq_len):
                    attention_weights[i][j] /= row_sum
            else:
                for j in range(seq_len):
                    attention_weights[i][j] = 1.0 / seq_len
        
        # Apply attention to values
        attended_values = [[0.0] * len(values[0]) if values else [] for _ in range(seq_len)]
        for i in range(seq_len):
            for d in range(len(values[0])):
                total = 0.0
                for j in range(seq_len):
                    total += attention_weights[i][j] * values[j][d]
                attended_values[i].append(total)
        
        # Compute phase coherence metric (global ordering parameter)
        avg_coherence = self._compute_coherence(query, keys)
        
        # Apply neuroplasticity: adjust phases based on attention strength
        if plasticity_enabled and seq_len > 1:
            phase_shifts = []
            for i in range(seq_len):
                max_attention_idx = attention_weights[i].index(max(attention_weights[i]))
                
                # Get current phase difference
                theta_q = math.atan2(query[i][1], query[i][0])
                theta_k = math.atan2(keys[max_attention_idx][1], keys[max_attention_idx][0])
                delta_theta = theta_q - theta_k
                
                # Reinforce strong connections: shift q toward k proportionally to attention
                attention_strength = attention_weights[i][max_attention_idx]
                phase_adjustment = self.plasticity_rate * attention_strength * delta_theta / 2.0
                
                phase_shifts.append(phase_adjustment)
                
                # Update query phase (plasticity)
                new_theta_q = theta_q - phase_adjustment
                mag = math.sqrt(query[i][0] ** 2 + query[i][1] ** 2)
                query[i][0] = mag * math.cos(new_theta_q)
                query[i][1] = mag * math.sin(new_theta_q)
            
            self._phase_history.append(avg_coherence)
        else:
            phase_shifts = [0.0] * seq_len
        
        return {
            "attended_values": attended_values,
            "attention_weights": attention_weights,
            "phase_coherence": avg_coherence,
            "phase_shifts": phase_shifts,
        }
    
    def _compute_coherence(self, query: List[List[float]], keys: List[List[float]]) -> float:
        """Compute global phase coherence across all queries and keys.
        
        Returns a value in [0, 1] where higher means more synchronized phases.
        """
        if not query or not keys:
            return 0.0
        
        # Average absolute phase difference
        total_diff = 0.0
        count = 0
        
        for i in range(min(len(query), len(keys))):
            theta_q = math.atan2(query[i][1], query[i][0])
            theta_k = math.atan2(keys[i][1], keys[i][0])
            
            delta = abs(theta_q - theta_k) % (2 * math.pi)
            # Normalize to [0, π]
            delta = min(delta, 2 * math.pi - delta)
            
            total_diff += delta
            count += 1
        
        avg_diff = total_diff / max(count, 1)
        coherence = math.cos(avg_diff / 2.0) ** 2  # Convert to [0, 1]
        
        return min(1.0, max(0.0, coherence))


class NPTAttentionForward:
    """Convenience wrapper for running NPT attention on raw inputs."""
    
    def __init__(self, dimension: int = 9, num_heads: int = 12):
        self.block = NeuroplasticTransformerBlock(dimension=dimension, num_heads=num_heads)
        
    def forward(
        self, 
        query_amplitudes: List[List[float]],
        key_amplitudes: List[List[float]],
        value_vectors: List[List[float]],
        temperature: float = 1.0,
        plasticity_enabled: bool = True
    ) -> Dict[str, Any]:
        """Run a single forward pass through the NPT attention layer.
        
        Args:
            query_amplitudes: Query phasors [seq_len][dim] → [[real, imag], ...]
            key_amplitudes: Key phasors [seq_len][dim] → [[real, imag], ...]
            value_vectors: Value vectors [seq_len][dim] as real floats
            temperature: Softmax temperature for attention distribution
            plasticity_enabled: Whether to adjust query phases after attention
            
        Returns:
            Dict with attended_values, attention_weights, phase_coherence, phase_shifts
        """
        return self.block.compute_attention_with_plasticity(
            query=query_amplitudes,
            keys=key_amplitudes,
            values=value_vectors,
            temperature=temperature,
            plasticity_enabled=plasticity_enabled,
        )

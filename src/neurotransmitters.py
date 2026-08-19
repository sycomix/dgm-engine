"""
Neurotransmitter modulators for the Autonomous Behavioral Loop.

Implements dopamine (reward prediction error), serotonin (stability),
ATP metabolism (compute budget), and boredom (novelty-seeking) that
dynamically adjust temperature, learning_rate, and exploration rate.
"""

import time
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Neurostate:
    """Current state of all behavioral neurotransmitters."""
    
    dopamine: float = 0.0       # Reward prediction error (rPE): drives learning rate
    serotonin: float = 0.5      # Stability index (0=chaotic, 1=calm)
    atp: float = 1.0            # Compute budget remaining (0=exhausted, 1=full)
    boredom: float = 0.0        # Novelty-seeking drive (0=bored, 1=critical curiosity)


class DopamineModulator:
    """Computes dopamine (reward prediction error) from benchmark results.
    
    Dopamine = expected_reward - actual_reward when outcome <= expectation,
    or actual_reward - expected_reward when outcome > expectation.
    This asymmetric rPE drives Hebbian-style learning rate adjustment.
    """
    
    BASELINE_DECAY = 0.95   # Exponential moving average decay
    
    def __init__(self, baseline_window: int = 20):
        self.baseline_window = baseline_window
        self._reward_history: List[float] = []
        self._baseline: float = 0.0
        
    def update(self, reward: float) -> Tuple[float, float]:
        """Compute dopamine = rPE and new learning_rate factor.
        
        Args:
            reward: Immediate benchmark reward (pass rate or fitness score).
            
        Returns:
            (dopamine_value, lr_multiplier): 
                dopamine in [-1, 1], lr_multiplier in [0.5, 2.0]
        """
        self._reward_history.append(reward)
        if len(self._reward_history) > self.baseline_window:
            self._reward_history.pop(0)
        
        # Exponential moving average baseline
        alpha = 1.0 / self.baseline_window
        self._baseline = (1 - alpha) * self._baseline + alpha * reward
        
        rpe = reward - self._baseline   # Prediction error
        dopamine = max(-1.0, min(1.0, rpe))  # Clip to [-1, 1]
        
        # LR multiplier: positive rPE → explore more (higher lr), 
        # negative rPE → exploit more (lower lr)
        lr_multiplier = 1.0 + dopamine * 0.5  # range [0.5, 1.5]
        
        return dopamine, max(0.1, min(2.0, lr_multiplier))


class SerotoninModulator:
    """Computes serotonin from outcome variance over a window.
    
    High variance → low serotonin (instability) → dampen learning rate.
    Low variance → high serotonin (stability) → allow more aggressive updates.
    """
    
    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self._outcomes: List[float] = []
        
    def update(self, outcome: float) -> Tuple[float, float]:
        """Compute serotonin level and stability multiplier.
        
        Args:
            outcome: Benchmark pass/fail or score (0.0-1.0).
            
        Returns:
            (serotonin_value, stability_multiplier): 
                serotonin in [0, 1], multiplier in [0.3, 1.0]
        """
        self._outcomes.append(outcome)
        if len(self._outcomes) > self.window_size:
            self._outcomes.pop(0)
        
        # Serotonin = inverse of outcome variance (more stable → more serotonin)
        if len(self._outcomes) < 2:
            serotonin = 0.5
        else:
            mean = sum(self._outcomes) / len(self._outcomes)
            var = sum((x - mean) ** 2 for x in self._outcomes) / len(self._outcomes)
            # Map variance [0, 0.25] → serotonin [1.0, 0.0]
            serotonin = max(0.0, min(1.0, 1.0 - var / 0.25))
        
        # Stability multiplier: high serotonin allows more aggressive changes
        stability_multiplier = 0.3 + 0.7 * serotonin  # range [0.3, 1.0]
        
        return serotonin, max(0.1, stability_multiplier)


class ATPMetabolism:
    """Simulates ATP metabolism for compute budget management.
    
    Each inference/evaluation step consumes ATP proportional to token count.
    ATP regenerates slowly; when depleted, temperature increases (more exploration).
    When ATP is full, learning rate decreases (exploitation mode).
    """
    
    def __init__(self, initial_atp: float = 1000.0, max_atp: float = 1000.0,
                 regen_rate: float = 1.0, cost_per_token: float = 0.1):
        self.MAX_ATP = max_atp
        self.REGEN_RATE = regen_rate
        self.COST_PER_TOKEN = cost_per_token
        self.atp = max(0.0, min(self.MAX_ATP, initial_atp))
        
    def consume(self, tokens: int) -> float:
        """Consume ATP for token processing. Returns fraction of budget used."""
        cost = self.COST_PER_TOKEN * tokens
        self.atp = max(0.0, self.atp - cost)
        return min(1.0, cost / (self.MAX_ATP * 0.1))  # normalize to budget slice
        
    def regenerate(self, ticks: int = 1) -> float:
        """Regenerate ATP over simulation ticks. Returns amount restored."""
        restored = self.REGEN_RATE * ticks
        old_atp = self.atp
        self.atp = min(self.MAX_ATP, self.atp + restored)
        return self.atp - old_atp
        
    def compute_multiplier(self) -> float:
        """ATP fraction → temperature multiplier.
        
        Low ATP → high temp (explore aggressively with little budget).
        High ATP → low temp (exploit carefully with surplus budget).
        """
        fraction = self.atp / self.MAX_ATP  # [0, 1]
        # Invert: 0% ATP → multiplier 2.0 (max exploration), 100% ATP → 0.5
        return max(0.1, 2.0 - 1.7 * fraction)


class BoredomModule:
    """Tracks novelty-driven boredom to modulate exploration rate.
    
    When the agent keeps receiving similar rewards from similar code regions,
    boredom increases, pushing temperature up and forcing diverse mutations.
    When novelty is high, boredom decreases toward baseline.
    """
    
    def __init__(self, novelty_window: int = 15):
        self.novelty_window = novelty_window
        self._novelty_history: List[float] = []
        
    def update(self, novelty_score: float) -> Tuple[float, float]:
        """Compute boredom level from recent novelty trend.
        
        Args:
            novelty_score: Current code diff distance or embedding novelty (0-1).
            
        Returns:
            (boredom_level, exploration_multiplier):
                boredom in [0, 1], multiplier in [0.5, 2.0]
        """
        self._novelty_history.append(novelty_score)
        if len(self._novelty_history) > self.novelty_window:
            self._novelty_history.pop(0)
        
        # Boredom = inverse of novelty trend (low/negative slope → high boredom)
        if len(self._novelty_history) < 3:
            boredom = 0.0
        else:
            recent = self._novelty_history[-5:]
            avg_recent = sum(recent) / len(recent)
            older = self._novelty_history[:-5] if len(self._novelty_history) > 5 else self._novelty_history
            avg_older = sum(older) / len(older) if older else avg_recent
            
            # Positive trend (getting more novel) → low boredom
            # Flat/negative trend → high boredom
            trend = (avg_recent - avg_older) / max(avg_older, 0.01)
            boredom = max(0.0, min(1.0, -trend + 0.5))  # invert and clamp
        
        exploration_multiplier = 0.5 + 1.5 * boredom  # range [0.5, 2.0]
        
        return boredom, max(0.1, exploration_multiplier)


class AutonomousBehavioralLoop:
    """Orchestrates all neurotransmitter modulators for the agent's behavioral loop.
    
    Combines dopamine (rPE), serotonin (stability), ATP (compute budget), 
    and boredom (novelty-seeking) into unified temperature and learning_rate
    multipliers that are applied during inference and training steps.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.dopamine_mod = DopamineModulator(
            baseline_window=self.config.get("baseline_window", 20)
        )
        self.serotonin_mod = SerotoninModulator(
            window_size=self.config.get("serotonin_window", 30)
        )
        self.atp = ATPMetabolism(
            initial_atp=self.config.get("initial_atp", 1000.0),
            max_atp=self.config.get("max_atp", 1000.0),
            regen_rate=self.config.get("regen_rate", 1.0),
            cost_per_token=self.config.get("cost_per_token", 0.1),
        )
        self.boredom = BoredomModule(
            novelty_window=self.config.get("boredom_window", 15)
        )
        self._neurostate = Neurostate()
        
    def on_reward(self, reward: float, expected: float = 0.0) -> Dict[str, float]:
        """Process a benchmark reward and update all modulators.
        
        Args:
            reward: Actual reward received (pass rate 0-1).
            expected: Expected reward / baseline prediction (used for dopamine rPE).
            
        Returns:
            Dict with keys: temperature_mult, lr_mult, stability, atp_fraction, dopamine, boredom
        """
        # Dopamine from reward prediction error
        dopamine, lr_factor = self.dopamine_mod.update(reward)
        
        # Serotonin from outcome variance
        serotonin, stab_factor = self.serotonin_mod.update(reward)
        
        # ATP fraction remaining
        atp_fraction = self.atp.atp / self.atp.MAX_ATP
        
        # Use the boredom module's update for consistency
        # Feed current reward as a proxy for novelty (low reward = low novelty)
        boredom, boredom_mult = self.boredom.update(reward)
        
        # Combine into unified multipliers
        # ATP: low budget → higher temperature (explore with caution)
        # Boredom: high boredom → higher temperature (seek novelty)
        atp_temp_mult = self.atp.compute_multiplier()  # 0.5 (full) to 2.0 (empty)
        temperature_mult = atp_temp_mult * boredom_mult
        
        # LR: dopamine rPE × stability × boredom
        lr_multiplier = lr_factor * stab_factor * boredom_mult
        
        self._neurostate.dopamine = dopamine
        self._neurostate.serotonin = serotonin
        self._neurostate.atp = atp_fraction
        self._neurostate.boredom = boredom
        
        return {
            "temperature_mult": max(0.1, min(2.0, temperature_mult)),
            "lr_multiplier": max(0.05, min(3.0, lr_multiplier)),
            "stability": serotonin,
            "atp_fraction": atp_fraction,
            "dopamine": dopamine,
            "boredom": boredom,
        }
    
    def on_novelty(self, novelty_score: float) -> Dict[str, float]:
        """Update boredom module with new novelty observation.
        
        Args:
            novelty_score: Code diff distance or embedding-based novelty (0-1).
            
        Returns:
            Dict with boredom and exploration multiplier updates.
        """
        boredom, exp_mult = self.boredom.update(novelty_score)
        self._neurostate.boredom = boredom
        
        # Also regenerate ATP on each tick
        self.atp.regenerate()
        
        return {
            "boredom": boredom,
            "exploration_multiplier": max(0.1, exp_mult),
            "atp_fraction": self.atp.atp / self.atp.MAX_ATP,
        }
    
    def on_inference(self, tokens_generated: int) -> Dict[str, float]:
        """Process an inference step -- consume ATP, regenerate."""
        consumed = self.atp.consume(tokens_generated)
        regenerated = self.atp.regenerate()
        
        return {
            "atp_remaining": self.atp.atp / self.atp.MAX_ATP,
            "tokens_consumed": tokens_generated,
            "cost_fraction": consumed,
            "regenerated": regenerated,
        }
    
    def get_temperature(self, base_temp: float) -> float:
        """Apply all modifiers to get effective temperature."""
        atp_mult = self.atp.compute_multiplier()
        boredom_mult = 0.5 + 1.5 * self._neurostate.boredom
        return max(0.1, min(2.0, base_temp * atp_mult * boredom_mult))
    
    def get_learning_rate(self, base_lr: float) -> float:
        """Apply dopamine and serotonin modifiers to learning rate."""
        stab_factor = max(0.3, self._neurostate.serotonin)
        
        # Dopamine positive → increase lr; negative → decrease lr
        doped_lr = base_lr * (1.0 + self._neurostate.dopamine * 0.5)
        return max(1e-6, min(base_lr * 3, doped_lr * stab_factor))

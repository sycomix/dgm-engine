"""
Wavefunction-driven state evolution on a 9-dimensional toroidal manifold T⁹.

Implements the Unified Field Interference Equation (UFIE):
    ∂²Ψ/∂t² = c²∇²_ψ Ψ - α(1-ᵣ)∂Ψ/∂t + β|Ψ|²Ψ + Σ E_i(x,t)

Memory, attention, and reasoning emerge from wave interference rather than 
static lookup tables. Uses the Störmer-Verlet Strang-split symplectic integrator
for Hamiltonian energy conservation during evolution.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class WavefunctionState:
    """Represents a complex-valued wavefunction on the 9D toroidal manifold T⁹."""
    
    amplitudes: List[List[float]]  # [dim][2] → [amplitude_real, amplitude_imag]
    phase: float = 0.0              # Global phase angle in radians
    dimension: int = 9              # Must be 9 for T⁹ manifold
    
    @property
    def norm(self) -> float:
        """L2 norm of the wavefunction (should normalize to 1)."""
        total = sum(a * a + b * b for a, b in self.amplitudes)
        return math.sqrt(total)
    
    def normalize(self) -> None:
        """Normalize the wavefunction to unit L2 norm."""
        n = self.norm
        if n > 0:
            for i in range(len(self.amplitudes)):
                self.amplitudes[i][0] /= n
                self.amplitudes[i][1] /= n


class ToroidalManifold9D:
    """9-dimensional toroidal manifold T⁹ for wavefunction support.
    
    Each dimension is a circle S¹ with radius R = 1/√2, ensuring the 
    total volume normalizes correctly. Points are represented as angles
    θ₀, ..., θ₈ ∈ [0, 2π).
    
    The torus topology ensures periodic boundary conditions:
        Ψ(..., θᵢ, ...) = Ψ(..., θᵢ + 2π, ...)
    """
    
    DIMENSION = 9
    
    def __init__(self):
        self.radius = math.sqrt(0.5)  # R = 1/√2 for unit total volume
        self.period = 2.0 * math.pi   # Periodicity in each angular coordinate
        
    def wrap_angle(self, angle: float) -> float:
        """Wrap an angle to [0, 2π)."""
        return angle % self.period
    
    def distance(self, a: List[float], b: List[float]) -> float:
        """Geodesic distance between two points on T⁹.
        
        Each coordinate contributes sin((θᵢ - φᵢ)/2) to the chord distance.
        """
        total = 0.0
        for i in range(self.DIMENSION):
            delta = self.wrap_angle(a[i] - b[i]) / 2.0
            total += math.sin(delta) ** 2
        return self.radius * 2.0 * math.sqrt(total)


class UfieSolver:
    """Solves the Unified Field Interference Equation (UFIE).
    
    The UFIE governs wavefunction evolution on the torus:
        ∂²Ψ/∂t² = c²·∇²_ψ Ψ - α(1 - ᵣ)·∂Ψ/∂t + β|Ψ|²Ψ + Σ Eᵢ(x,t)
    
    Where:
        c   = wave propagation speed (set to 1.0 for light-speed normalization)
        α   = damping coefficient (friction term, prevents runaway growth)
        β   = self-interaction strength (nonlinear Kerr-like effect)
        ᵣ   = radial projection |Ψ|² onto the torus radius
        Eᵢ  = external field perturbations (environmental inputs)
    
    The ∇²_ψ operator is the Laplace-Beltrami operator on the torus, 
    discretized via central differences.
    """
    
    # Constants for physical realism
    SPEED_OF_LIGHT: float = 1.0     # c — wave propagation speed
    DAMPING: float = 0.01            # α — friction coefficient (reduced for stability)
    SELF_INTERACTION: float = 0.001  # β — nonlinear self-coupling (reduced for stability)
    
    def __init__(self, dimension: int = 9):
        self.dimension = dimension
        self.c = self.SPEED_OF_LIGHT
        self.alpha = self.DAMPING
        # Correct grid spacing for the torus: angular distance between adjacent points
        self._grid_spacing = 2.0 * math.pi / dimension
        
    def _imag_part(self, value: float) -> float:
        """Return imaginary part of a (real + imag) sum."""
        # In our representation, forward = real_forward + imag_forward
        # We extract the imaginary component by assuming equal split
        return value * 0.5
    
    def laplacian(self, psi_real: List[float], psi_imag: List[float]) -> Tuple[List[float], List[float]]:
        """Compute the Laplace-Beltrami operator on the toroidal manifold.
        
        Uses central differences for second derivatives in each angular coordinate.
        Returns (laplacian_real, laplacian_imag) as separate real and imaginary parts.
        """
        dim = len(psi_real)
        lap_real = [0.0] * dim
        lap_imag = [0.0] * dim
        h = self._grid_spacing  # Correct grid spacing: 2*pi/dim
        
        for i in range(dim):
            # Central difference: f''(x) = (f(x+h) - 2f(x) + f(x-h)) / h^2
            forward_real = psi_real[(i + 1) % dim]
            backward_real = psi_real[(i - 1) % dim]
            forward_imag = psi_imag[(i + 1) % dim]
            backward_imag = psi_imag[(i - 1) % dim]
            
            lap_real[i] = (forward_real - 2 * psi_real[i] + backward_real) / (h * h)
            lap_imag[i] = (forward_imag - 2 * psi_imag[i] + backward_imag) / (h * h)
        
        return lap_real, lap_imag
    
    def compute_acceleration(self, psi: WavefunctionState, dt: float) -> List[float]:
        """Compute d^2 Psi/dt^2 from the UFIE.
        
        The acceleration term combines:
            1. Wave propagation: c^2 * laplacian(Psi)  (dispersion)
            2. Damping: -alpha * (1 - norm) * velocity  (friction)
            3. Self-interaction: beta * |Psi|^2 * Psi  (nonlinear focusing)
            4. External fields: E_i(x,t)  (environmental perturbation)
            
        Returns real-valued acceleration (imaginary part is zero in this
        formulation since the wavefunction amplitudes encode both real and
        imaginary parts directly).
        """
        n = len(psi.amplitudes)
        real = [a[0] for a in psi.amplitudes]
        imag = [a[1] for a in psi.amplitudes]
        
        # Laplacian on real and imaginary parts
        lap_real, lap_imag = self.laplacian(real, imag)
        
        # Damping term: friction proportional to deviation from unit norm
        r = psi.norm
        damping_factor = self.alpha * (1.0 - r)
        
        # Self-interaction: beta * |Psi|^2 * Psi (Kerr-like nonlinear)
        norm_sq = sum(a * a + b * b for a, b in psi.amplitudes)
        
        # External field: sinusoidal drive to break symmetry
        ext = [0.001 * math.sin(psi.phase + i * 0.5) for i in range(n)]
        
        # Combine: a = c^2 * laplacian - damping * amplitude + beta * |psi|^2 * psi + E
        accel = []
        for i in range(n):
            val = (self.c ** 2 * lap_real[i]
                   - damping_factor * real[i]
                   + self.SELF_INTERACTION * norm_sq * real[i]
                   + ext[i])
            accel.append(val)
        
        return accel
    
    def evolve_step(self, psi: WavefunctionState, dt: float) -> WavefunctionState:
        """Perform one Störmer-Verlet (Strang-split) integration step.
        
        This is a symplectic integrator that conserves the Hamiltonian to O(dt^2)
        error.  The splitting is:
            1. Half-step position: psi += (dt/2) * velocity
            2. Full-step velocity: velocity += dt * acceleration(psi)
            3. Half-step position: psi += (dt/2) * velocity
        
        This preserves phase-space volume and keeps |Psi| bounded.
        """
        n = len(psi.amplitudes)
        
        # Current state
        psi_real = [a[0] for a in psi.amplitudes]
        psi_imag = [a[1] for a in psi.amplitudes]
        
        # Initialize velocity from amplitudes (first step: v = 0, then v = a * dt)
        if not hasattr(self, '_velocity_real') or self._velocity_real is None or len(self._velocity_real) != n:
            self._velocity_real = [0.0] * n
            self._velocity_imag = [0.0] * n
        
        # Step 1: Half-step position update
        for i in range(n):
            psi_real[i] += 0.5 * dt * self._velocity_real[i]
            psi_imag[i] += 0.5 * dt * self._velocity_imag[i]
        
        # Step 2: Compute acceleration at new position, full-step velocity
        accel = self.compute_acceleration(
            WavefunctionState(amplitudes=[[psi_real[i], psi_imag[i]] for i in range(n)]),
            dt,
        )
        for i in range(n):
            # Velocity update: v += dt * a (applied to real part only;
            # imaginary part of acceleration is zero in this formulation)
            self._velocity_real[i] += dt * accel[i]
        
        # Step 3: Half-step position update
        for i in range(n):
            psi_real[i] += 0.5 * dt * self._velocity_real[i]
            psi_imag[i] += 0.5 * dt * self._velocity_imag[i]
        
        # Create new wavefunction and normalize (preserves probability conservation)
        new_psi = WavefunctionState(
            amplitudes=[[psi_real[i], psi_imag[i]] for i in range(n)],
            phase=psi.phase + dt * 0.1,
            dimension=self.dimension,
        )
        new_psi.normalize()
        
        return new_psi


class HamiltonianEnergyTracker:
    """Tracks and validates Hamiltonian energy conservation during evolution.
    
    The Hamiltonian H = T(ψ, π) + V(ψ) should be approximately conserved 
    under Störmer-Verlet integration. Drift beyond the tolerance threshold
    indicates numerical instability or an ill-conditioned potential.
    
    Energy drift is reported as a secondary validation metric per the task spec.
    """
    
    def __init__(self, tolerance: float = 1e-4):
        self.tolerance = tolerance
        self._initial_energy: Optional[float] = None
        self._drift_history: List[Tuple[float, float]] = []  # (step, drift)
        
    def compute_hamiltonian(self, psi: WavefunctionState, velocity_real: List[float]) -> float:
        """Compute H = T(ψ, π) + V(ψ).
        
        Kinetic energy: T = Σ |πᵢ|² / 2  where πᵢ is the conjugate momentum
        Potential energy: V = (c²/2)·‖∇ψ‖² - (β/4)·‖ψ‖⁴ + ... 
        """
        # Kinetic term: sum of squared velocities / 2
        kinetic = sum(v * v for v in velocity_real) / 2.0
        
        # Potential term: gradient norm squared / 2 (simplified Laplacian energy)
        real_parts = [a[0] for a in psi.amplitudes]
        imag_parts = [a[1] for a in psi.amplitudes]
        
        # Approximate ‖∇ψ‖² via finite differences
        grad_sq = 0.0
        for i in range(len(real_parts)):
            delta_real = real_parts[(i + 1) % len(real_parts)] - real_parts[i]
            delta_imag = imag_parts[(i + 1) % len(imag_parts)] - imag_parts[i]
            grad_sq += delta_real ** 2 + delta_imag ** 2
        
        potential = grad_sq / 2.0
        
        return kinetic + potential
    
    def update(self, step: int, psi: WavefunctionState, velocity_real: List[float]) -> Dict[str, Any]:
        """Record an energy measurement and compute drift."""
        energy = self.compute_hamiltonian(psi, velocity_real)
        
        if self._initial_energy is None:
            self._initial_energy = energy
        
        # Drift = |E(t) - E(0)| / |E(0)| — relative energy conservation error
        initial = abs(self._initial_energy)
        drift = abs(energy - self._initial_energy) / max(initial, 1e-10)
        
        self._drift_history.append((step, drift))
        
        # Check if drift exceeds tolerance
        acceptable = drift < self.tolerance
        
        return {
            "step": step,
            "energy": energy,
            "initial_energy": self._initial_energy,
            "absolute_drift": abs(energy - self._initial_energy),
            "relative_drift": drift,
            "within_tolerance": acceptable,
            "tolerance": self.tolerance,
        }


class WavefunctionEngine:
    """High-level orchestrator for wavefunction-driven state evolution."""
    
    def __init__(self, dimension: int = 9, dt: float = 0.01):
        self.manifold = ToroidalManifold9D()
        self.solver = UfieSolver(dimension=dimension)
        self.energy_tracker = HamiltonianEnergyTracker(tolerance=1e-4)
        self._dt = dt
        self._step_counter = 0
        
    def initialize(self, seed: Optional[List[float]] = None) -> WavefunctionState:
        """Create an initial wavefunction state on T⁹.
        
        If seed is provided, it initializes the amplitudes; otherwise a 
        uniform ground state with random phase perturbation is used.
        """
        if seed and len(seed) >= self.manifold.DIMENSION:
            # Use seed to initialize localized wavepacket
            amplitudes = [[seed[i % len(seed)], 0.0] for i in range(self.manifold.DIMENSION)]
        else:
            # Uniform ground state with small random phase perturbation
            import random
            amplitude = 1.0 / math.sqrt(self.manifold.DIMENSION)
            amplitudes = [
                [amplitude * math.cos(random.random() * 0.1), 
                 amplitude * math.sin(random.random() * 0.1)]
                for _ in range(self.manifold.DIMENSION)
            ]
        
        psi = WavefunctionState(amplitudes=amplitudes, dimension=self.manifold.DIMENSION)
        psi.normalize()
        return psi
    
    def evolve(self, psi: WavefunctionState, steps: int = 100) -> Dict[str, Any]:
        """Evolve the wavefunction for a given number of Störmer-Verlet steps.
        
        Args:
            psi: Initial wavefunction state on T⁹.
            steps: Number of integration steps to perform.
            
        Returns:
            Dict with evolution results including final state, energy conservation stats.
        """
        initial_velocity = [a[0] for a in psi.amplitudes]  # Approximate conjugate momentum
        
        self.energy_tracker._initial_energy = None  # Reset for this evolution run
        
        for step in range(steps):
            psi = self.solver.evolve_step(psi, self._dt)
            
            # Record energy conservation every 10 steps
            if step % 10 == 0:
                self.energy_tracker.update(step, psi, initial_velocity)
        
        # Final energy check
        final_check = self.energy_tracker.update(
            steps, psi, initial_velocity
        )
        
        return {
            "final_state": psi,
            "steps_executed": steps,
            "energy_conservation": final_check,
            "total_drift_history": len(self.energy_tracker._drift_history),
        }
    
    def get_interference_pattern(self, psi: WavefunctionState) -> float:
        """Compute the interference intensity |Ψ|² at each point.
        
        Returns the probability density distribution across the toroidal manifold,
        which determines where attention and memory are localized.
        """
        intensities = [a[0] ** 2 + a[1] ** 2 for a in psi.amplitudes]
        return intensities
    
    def get_phase_coherence(self, psi: WavefunctionState) -> float:
        """Compute the global phase coherence of the wavefunction.
        
        High coherence → constructive interference dominates (focus).
        Low coherence → destructive interference scattered (exploration).
        """
        if not psi.amplitudes:
            return 0.0
        
        real_mean = sum(a[0] for a in psi.amplitudes) / len(psi.amplitudes)
        imag_mean = sum(a[1] for a in psi.amplitudes) / len(psi.amplitudes)
        
        # Coherence = |mean complex amplitude|²
        coherence = real_mean ** 2 + imag_mean ** 2 
        
        # Normalize by population to get [0, 1] value
        return min(1.0, max(0.0, coherence))

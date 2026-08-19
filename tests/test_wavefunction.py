"""Tests for wavefunction evolution on T9 manifold."""
import math
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from wavefunction import (
    WavefunctionState,
    ToroidalManifold9D,
    UfieSolver,
    HamiltonianEnergyTracker,
    WavefunctionEngine,
)


class TestWavefunctionState:
    def test_norm_uniform(self):
        amp = [[1.0 / 3.0, 0.0]] * 9
        psi = WavefunctionState(amplitudes=amp)
        assert abs(psi.norm - 1.0) < 1e-10

    def test_norm_zero(self):
        psi = WavefunctionState(amplitudes=[[0.0, 0.0]] * 9)
        assert psi.norm == 0.0

    def test_normalize(self):
        psi = WavefunctionState(amplitudes=[[3.0, 4.0]] + [[0.0, 0.0]] * 8)
        psi.normalize()
        assert abs(psi.norm - 1.0) < 1e-10


class TestToroidalManifold9D:
    def test_wrap_angle(self):
        m = ToroidalManifold9D()
        assert abs(m.wrap_angle(0.0) - 0.0) < 1e-12
        assert abs(m.wrap_angle(2 * math.pi) - 0.0) < 1e-12
        assert abs(m.wrap_angle(3 * math.pi) - math.pi) < 1e-12

    def test_distance_zero(self):
        m = ToroidalManifold9D()
        pt = [1.0] * 9
        assert abs(m.distance(pt, pt)) < 1e-10

    def test_distance_positive(self):
        m = ToroidalManifold9D()
        a = [0.0] * 9
        b = [1.0] * 9
        assert m.distance(a, b) > 0.0


class TestUfieSolver:
    def test_laplacian_constant(self):
        solver = UfieSolver(dimension=9)
        psi_r = [1.0] * 9
        psi_i = [0.0] * 9
        lap_r, lap_i = solver.laplacian(psi_r, psi_i)
        for v in lap_r:
            assert abs(v) < 1e-10, f"Laplacian of constant should be ~0, got {v}"

    def test_laplacian_sine(self):
        solver = UfieSolver(dimension=9)
        h = 2 * math.pi / 9
        psi_r = [math.sin(i * h) for i in range(9)]
        psi_i = [0.0] * 9
        lap_r, _ = solver.laplacian(psi_r, psi_i)
        for i in range(9):
            expected = -math.sin(i * h)
            assert abs(lap_r[i] - expected) < 0.5, (
                f"Sine Laplacian should approximate -sin, got {lap_r[i]}"
            )

    def test_evolve_step_bounded(self):
        solver = UfieSolver(dimension=9)
        psi = WavefunctionState(
            amplitudes=[[0.33, 0.0]] * 9,
            phase=0.0,
        )
        psi.normalize()
        for _ in range(10):
            psi = solver.evolve_step(psi, dt=0.01)
        assert psi.norm > 0.0
        assert psi.norm < 5.0, f"Norm blew up: {psi.norm}"


class TestHamiltonianEnergyTracker:
    def test_conservation_initial(self):
        tracker = HamiltonianEnergyTracker(tolerance=1e-2)
        psi = WavefunctionState(amplitudes=[[0.33, 0.0]] * 9)
        vel = [0.0] * 9
        r1 = tracker.update(0, psi, vel)
        r2 = tracker.update(1, psi, vel)
        assert r1["within_tolerance"]
        assert r2["within_tolerance"]

    def test_drift_detected(self):
        tracker = HamiltonianEnergyTracker(tolerance=1e-6)
        psi0 = WavefunctionState(amplitudes=[[0.33, 0.0]] * 9)
        vel_big = [10.0] * 9
        vel_zero = [0.0] * 9
        tracker.update(0, psi0, vel_zero)
        r = tracker.update(1, psi0, vel_big)
        assert r["relative_drift"] > 0.0


class TestWavefunctionEngine:
    def test_initialize(self):
        engine = WavefunctionEngine(dimension=9, dt=0.01)
        psi = engine.initialize(seed=[0.1] * 9)
        assert isinstance(psi, WavefunctionState)
        assert psi.norm > 0.0

    def test_get_phase_coherence(self):
        engine = WavefunctionEngine(dimension=9)
        psi = engine.initialize(seed=[1.0 / 3.0] * 9)
        coherence = engine.get_phase_coherence(psi)
        assert 0.0 <= coherence <= 1.0

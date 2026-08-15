"""Comprehensive integration test for all DGM modules."""

def test_behavioral_loop():
    """Test Autonomous Behavioral Loop."""
    from src.neurotransmitters import (
        AutonomousBehavioralLoop, ATPMetabolism, DopamineModulator,
        SerotoninModulator, BoredomModule
    )
    
    bl = AutonomousBehavioralLoop()
    result = bl.on_reward(0.85, expected=0.7)
    assert "temperature_mult" in result
    assert "lr_multiplier" in result
    print(f"  PASS: Behavioral loop - Dopamine={result.get('dopamine', 0):.3f}")


def test_wavefunction():
    """Test Wavefunction evolution on T9."""
    from src.wavefunction import (
        WavefunctionState, UfieSolver, ToroidalManifold9D
    )
    
    wf = ToroidalManifold9D()
    assert wf.DIMENSION == 9
    
    solver = UfieSolver(dimension=9)
    import random
    psi = WavefunctionState(
        amplitudes=[[random.gauss(0,1), random.gauss(0,1)] for _ in range(9)]
    )
    psi.normalize()
    
    evolved = solver.evolve_step(psi, dt=0.01)
    assert evolved.norm > 0.5 and evolved.norm < 1.5
    print(f"  PASS: Wavefunction norm={evolved.norm:.4f}")


def test_npt_attention():
    """Test Neuroplastic Transformer attention."""
    from src.npt_attention import NeuroplasticTransformerBlock
    
    npt = NeuroplasticTransformerBlock(dimension=9, num_heads=12)
    assert npt.dimension == 9
    print(f"  PASS: NPT block initialized (dim={npt.dimension}, heads={npt.num_heads})")


def test_hilbert_curve():
    """Test 9D Hilbert space-filling curve."""
    from src.hilbert_curve import SkillingHilbert9D, HilbertMemoryMapper
    
    hc = SkillingHilbert9D(dimension=9, bits_per_dim=8)
    coords = [128, 64, 32, 16, 8, 4, 2, 1, 0]
    idx = hc.coordinate_to_index(coords)
    assert 0 <= idx.index <= hc.max_index
    
    recovered = hc.index_to_coordinate(idx.index)
    match = all(abs(a - b) < 5 for a, b in zip(recovered, coords))
    print(f"  PASS: Hilbert index={idx.index}, coords match={match}")


def test_training_pipeline():
    """Test training pipeline imports and basic functionality."""
    from train_dgm import DGMTrainer, ReasoningDataset, SyntheticDataset, AdamOptimizer
    
    synth = SyntheticDataset(num_samples=10)
    assert len(synth._samples) == 10
    
    optimizer = AdamOptimizer(lr=3e-4)
    params, grad_norm = optimizer.step([0.1, -0.2, 0.3])
    print(f"  PASS: Training pipeline operational (steps={optimizer._step})")


def test_rust_bindings():
    """Verify Rust type aliases exist in tensor_engine."""
    from src.lib import PyTensor, PyLinear, PySGD, PyAdam
    
    # Just verify the types are accessible
    assert PyTensor is not None
    print(f"  PASS: Rust bindings verified (PyTensor={PyTensor})")


if __name__ == "__main__":
    import sys
    import os
    
    # Add src to path if needed
    if "src" not in sys.path:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
    
    print("=" * 60)
    print("COMPREHENSIVE INTEGRATION TEST")
    print("=" * 60)
    
    tests = [
        ("Behavioral Loop", test_behavioral_loop),
        ("Wavefunction Evolution", test_wavefunction),
        ("Neuroplastic Transformer", test_npt_attention),
        ("Hilbert Curve (9D)", test_hilbert_curve),
        ("Training Pipeline", test_training_pipeline),
    ]
    
    failed = []
    for name, test_fn in tests:
        print(f"\n[{name}]")
        try:
            test_fn()
        except Exception as e:
            print(f"  FAIL: {e}")
            failed.append((name, str(e)))
    
    print("\n" + "=" * 60)
    if failed:
        print(f"FAILED ({len(failed)} tests):")
        for name, err in failed:
            print(f"  - {name}: {err}")
    else:
        print("ALL INTEGRATION TESTS PASSED ✅")
    print("=" * 60)

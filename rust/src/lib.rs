//! Darwin Gödel Machine - Rust Core Library
//!
//! Re-exports Tensor-Engine PyO3 bindings (Tensor, TransformerBlock, Adam, etc.)
//! and adds DGM-specific classes: EvolutionStep, CrossEntropyLoss, MSELoss.

use pyo3::prelude::*;

// Import specific types from tensor_engine's python_bindings to avoid name conflict
use tensor_engine::python_bindings::{PyTensor, PyLinear, PySGD, PyAdam, PyTransformerBlock, PyTokenizer};

/// One evolution step recorded by DGM.
#[pyclass]
struct EvolutionStep {
    generation: usize,
    fitness: f64,
    delta: String,
}

#[pymethods]
impl EvolutionStep {
    #[new]
    fn new(generation: usize, fitness: f64, delta: String) -> Self {
        EvolutionStep {
            generation,
            fitness,
            delta,
        }
    }

    #[getter]
    fn generation(&self) -> usize {
        self.generation
    }

    #[getter]
    fn fitness(&self) -> f64 {
        self.fitness
    }

    #[getter]
    fn delta(&self) -> &str {
        &self.delta
    }

    pub fn __repr__(&self) -> String {
        format!(
            "EvolutionStep(gen={}, fitness={:.6}, delta=\"{}\")",
            self.generation, self.fitness, self.delta
        )
    }
}

/// CrossEntropyLoss – computes softmax + NLL loss.
#[pyclass]
struct CrossEntropyLoss {}

#[pymethods]
impl CrossEntropyLoss {
    #[new]
    fn new() -> Self {
        CrossEntropyLoss {}
    }

    /// Forward pass: logits (Tensor) and targets (Tensor) → f32 loss.
    fn forward(&self, logits: &PyTensor, targets: &PyTensor) -> PyResult<f64> {
        // inner is already Arc<Mutex<TensorData>> — Tensor struct itself
        let log_tensor = &logits.inner;
        let target_tensor = &targets.inner;

        // softmax over axis 0
        let softmax_out = log_tensor.softmax(0);
        let log_prob = softmax_out.log_softmax(0);

        // loss = - mean(target * log_prob) — scalar via sum
        let loss_val = target_tensor.mul(&log_prob).sum();
        Ok(-(loss_val.to_vec()[0] as f64))
    }
}

/// MSELoss – computes mean-squared error.
#[pyclass]
struct MSELoss {}

#[pymethods]
impl MSELoss {
    #[new]
    fn new() -> Self {
        MSELoss {}
    }

    /// Forward pass: predictions (Tensor) and targets (Tensor) → f32 loss.
    fn forward(&self, predictions: &PyTensor, targets: &PyTensor) -> PyResult<f64> {
        // inner is already Arc<Mutex<TensorData>> — Tensor struct itself
        let pred = &predictions.inner;
        let tgt = &targets.inner;

        let diff = pred.sub(tgt);
        let mse_tensor = diff.pow(2.0);
        let sum_val: f32 = mse_tensor.sum().to_vec()[0];
        Ok(sum_val as f64)
    }
}

/// Initialize the PyO3 module — re-exports + DGM-specific classes.
#[pymodule]
fn dgm_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Re-export all tensor-engine Python-bindings into this namespace
    m.add_class::<PyTensor>()?;
    m.add_class::<PyLinear>()?;
    m.add_class::<PySGD>()?;
    m.add_class::<PyAdam>()?;
    m.add_class::<PyTransformerBlock>()?;
    m.add_class::<PyTokenizer>()?;

    // DGM-specific classes
    m.add_class::<EvolutionStep>()?;
    m.add_class::<CrossEntropyLoss>()?;
    m.add_class::<MSELoss>()?;

    Ok(())
}

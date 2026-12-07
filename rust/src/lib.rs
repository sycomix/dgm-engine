//! Darwin Gödel Machine — PyO3 surface over Tensor Engine 1.0.0-beta.9.
//!
//! This module re-exports the Tensor Engine classes DGM uses and adds:
//! - `EvolutionStep`, a small DGM-specific evolution record.
//! - `load_safetensors` / `save_safetensors`, which exchange
//!   `{name: Tensor}` dictionaries with Python without a Python-side parser.
//!
//! Everything numeric (layers, losses, optimizers, numpy interop) comes from
//! Tensor Engine; DGM intentionally keeps no duplicate implementations.

use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use safetensors::tensor::{Dtype, TensorView};

// Re-export the Tensor Engine Python classes. `PyLabels` backs the
// `forward_from_labels` loss paths; `PyEmbedding` replaces the one-hot
// `Linear` input in the DGM byte model.
use tensor_engine::python_bindings::{
    PyAdam, PyCrossEntropyLogitsLoss, PyCrossEntropyLoss, PyEmbedding, PyLabels, PyLinear,
    PyMSELoss, PyNLLLoss, PySGD, PySoftmaxCrossEntropyLoss, PyTensor, PyTokenizer,
    PyTransformerBlock,
};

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

/// Load a SafeTensors byte buffer into a `{name: Tensor}` dictionary.
///
/// `transpose` follows Tensor Engine's loader semantics: two-dimensional
/// weights are transposed to the engine's `[in, out]` layout.
#[pyfunction]
#[pyo3(signature = (data, transpose=false))]
fn load_safetensors(py: Python<'_>, data: &[u8], transpose: bool) -> PyResult<Py<PyDict>> {
    let tensors =
        tensor_engine::io::safetensors_loader::load_safetensors_from_bytes(data, transpose)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let dict = PyDict::new(py);
    for (name, tensor) in tensors {
        // Internal layout marker, not a model tensor.
        if name == tensor_engine::io::WEIGHT_LAYOUT_KEY {
            continue;
        }
        dict.set_item(name, Py::new(py, PyTensor { inner: tensor })?)?;
    }
    Ok(dict.unbind())
}

/// Serialize a `{name: Tensor}` dictionary into SafeTensors bytes.
///
/// DGM tensors are float32. Values are written little-endian, which is the
/// SafeTensors representation on all supported platforms.
#[pyfunction]
#[pyo3(signature = (tensors, metadata=None))]
fn save_safetensors(
    tensors: &Bound<'_, PyDict>,
    metadata: Option<HashMap<String, String>>,
) -> PyResult<Vec<u8>> {
    // Own every payload first: TensorView borrows the bytes, so the buffers
    // must outlive the views built in the second pass.
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(tensors.len());
    for (key, value) in tensors.iter() {
        let name: String = key.extract()?;
        let tensor: PyRef<'_, PyTensor> = value.extract().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "save_safetensors values must be Tensor objects (key '{name}')"
            ))
        })?;
        let shape = tensor.inner.shape();
        let flat = tensor.inner.to_vec();
        let mut bytes = Vec::with_capacity(flat.len() * 4);
        for value in flat {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        owned.push((name, shape, bytes));
    }

    let views: Vec<(String, TensorView<'_>)> = owned
        .iter()
        .map(|(name, shape, data)| {
            TensorView::new(Dtype::F32, shape.clone(), data)
                .map(|view| (name.clone(), view))
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
        })
        .collect::<PyResult<_>>()?;

    safetensors::serialize(views, metadata)
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
}

/// Initialize the DGM Engine PyO3 module — Tensor Engine re-exports plus the
/// DGM-specific record and SafeTensors helpers.
#[pymodule]
fn dgm_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Core Tensor Engine surface (unchanged).
    m.add_class::<PyTensor>()?;
    m.add_class::<PyLinear>()?;
    m.add_class::<PySGD>()?;
    m.add_class::<PyAdam>()?;
    m.add_class::<PyTransformerBlock>()?;
    m.add_class::<PyTokenizer>()?;

    // Widened surface: embedding + real loss classes.
    m.add_class::<PyEmbedding>()?;
    m.add_class::<PyLabels>()?;
    m.add_class::<PyMSELoss>()?;
    m.add_class::<PyCrossEntropyLoss>()?;
    m.add_class::<PySoftmaxCrossEntropyLoss>()?;
    m.add_class::<PyCrossEntropyLogitsLoss>()?;
    m.add_class::<PyNLLLoss>()?;

    // SafeTensors IO.
    m.add_function(wrap_pyfunction!(load_safetensors, m)?)?;
    m.add_function(wrap_pyfunction!(save_safetensors, m)?)?;

    // DGM-specific records.
    m.add_class::<EvolutionStep>()?;

    Ok(())
}

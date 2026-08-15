//! Darwin Gödel Machine - PyO3 Bindings for Tensor-Engine
//!
//! Re-exports all Tensor-Engine classes and adds DGM-specific functionality:
//! - Agent state management
//! - Evolution loop coordination
//! - Archive serialization

use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

// Re-export all Tensor-Engine classes for direct use
pub use tensor_engine::python_bindings::{PyTensor as Tensor, PyLinear as Linear, PySGD as SGD, PyAdam as Adam, PyTransformerBlock as TransformerBlock, PyTokenizer as Tokenizer};

// Re-export Tensor-Engine modules
pub use tensor_engine::{autograd, nn, optim, tensor, tokenizer, training};

/// DGM-specific: Agent state that wraps a TransformerBlock with evolution metadata
#[pyclass]
struct DGMAgent {
    /// The LLM backbone (TransformerBlock from Tensor-Engine)
    model: Arc<Mutex<TransformerBlock>>,
    /// Optimizer for meta-training
    optimizer: Option<Arc<Mutex<Adam>>>,
    /// Agent version number
    version: usize,
    /// Benchmark score
    benchmark_score: f32,
    /// Novelty metric (0-1)
    novelty_metric: f32,
    /// Parent agent IDs
    parent_ids: Vec<String>,
    /// Source code snapshot
    source_code: String,
}

#[pymethods]
impl DGMAgent {
    /// Create a new DGM agent with a TransformerBlock backbone.
    #[new]
    #[pyo3(signature = (d_model, d_ff, num_heads, kv_heads=None, use_rope=false, llama_style=false, llama_bias=true))]
    fn new(
        d_model: usize,
        d_ff: usize,
        num_heads: usize,
        kv_heads: Option<usize>,
        use_rope: bool,
        llama_style: bool,
        llama_bias: bool,
    ) -> PyResult<Self> {
        let block = TransformerBlock::new(
            d_model,
            d_ff,
            num_heads,
            kv_heads,
            use_rope,
            llama_style,
            llama_bias,
            None::<&str>,
            None::<f32>,
        )?;
        
        Ok(DGMAgent {
            model: Arc::new(Mutex::new(block)),
            optimizer: None,
            version: 1,
            benchmark_score: 0.0,
            novelty_metric: 1.0, // First agent is maximally novel
            parent_ids: vec![],
            source_code: String::new(),
        })
    }

    /// Load weights from a safetensors file.
    fn load_weights(&self, path: &str) -> PyResult<String> {
        use tensor_engine::io::safetensors_loader;
        let data = std::fs::read(path).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let block = self.model.lock().unwrap();
        safetensors_loader::apply_kronos_bytes_to_module_bytes(&data, &block)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(format!("loaded {} bytes from {}", data.len(), path))
    }

    /// Save state dict to a safetensors file.
    fn save_state_dict(&self, path: &str) -> PyResult<String> {
        use tensor_engine::io::safetensors_loader;
        let block = self.model.lock().unwrap();
        let params = block.parameters();
        safetensors_loader::save_state_dict_to_path(&params, path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(format!("state saved to {}", path))
    }

    /// Run a forward pass through the agent's model.
    fn forward(&self, input: &Tensor) -> PyResult<Tensor> {
        let block = self.model.lock().unwrap();
        Ok(block.forward(input))
    }

    /// Run forward pass with distance bias (NL-OOB style).
    fn forward_with_distance(&self, input: &Tensor, dist: &Tensor) -> PyResult<Tensor> {
        let block = self.model.lock().unwrap();
        Ok(block.forward_with_distance(input, dist))
    }

    /// Get all trainable parameters from the model.
    fn parameters(&self) -> PyResult<Vec<Tensor>> {
        let block = self.model.lock().unwrap();
        Ok(block.parameters())
    }

    /// Create an optimizer for this agent's parameters.
    #[pyfunction]
    fn create_optimizer(lr: f32, beta1: f32, beta2: f32, eps: f32) -> PyResult<Adam> {
        Ok(Adam::new(lr, beta1, beta2, eps))
    }

    /// Get agent metadata as a dictionary.
    fn get_metadata(&self) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            let dict = PyDict::new(py);
            dict.set_item("version", self.version)?;
            dict.set_item("benchmark_score", self.benchmark_score)?;
            dict.set_item("novelty_metric", self.novelty_metric)?;
            dict.set_item("parent_ids", &self.parent_ids)?;
            Ok(dict.into())
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "DGMAgent(version={}, score={:.4}, novelty={:.4})",
            self.version, self.benchmark_score, self.novelty_metric
        )
    }
}

/// DGM-specific: Evolution step coordinator
#[pyclass]
struct EvolutionStep {
    /// Parent agents for crossover
    parents: Vec<String>,
    /// Mutation type (e.g., "self_modify", "crossover", "mutation")
    mutation_type: String,
    /// Whether the step was successful
    success: bool,
    /// Fitness improvement delta
    fitness_delta: f32,
}

#[pymethods]
impl EvolutionStep {
    #[new]
    fn new(parents: Vec<String>, mutation_type: String) -> Self {
        EvolutionStep {
            parents,
            mutation_type,
            success: false,
            fitness_delta: 0.0,
        }
    }

    fn mark_success(&mut self, fitness_delta: f32) {
        self.success = true;
        self.fitness_delta = fitness_delta;
    }

    fn get_summary(&self) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            let dict = PyDict::new(py);
            dict.set_item("parents", &self.parents)?;
            dict.set_item("mutation_type", &self.mutation_type)?;
            dict.set_item("success", self.success)?;
            dict.set_item("fitness_delta", self.fitness_delta)?;
            Ok(dict.into())
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "EvolutionStep(parents={}, type={}, success={})",
            self.parents.len(),
            self.mutation_type,
            self.success
        )
    }
}

/// Initialize the DGM Engine PyO3 module.
#[pymodule]
fn dgm_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Re-export all Tensor-Engine classes
    m.add_class::<Tensor>()?;
    m.add_class::<Linear>()?;
    m.add_class::<SGD>()?;
    m.add_class::<Adam>()?;
    m.add_class::<TransformerBlock>()?;
    m.add_class::<Tokenizer>()?;

    // Add DGM-specific classes
    m.add_class::<DGMAgent>()?;
    m.add_class::<EvolutionStep>()?;

    // Convenience functions
    #[pyfunction]
    fn build_engine_server(host: &str, port: u16) -> PyResult<String> {
        let addr = format!("{}:{}", host, port);
        tensor_engine::server::start_server(addr.clone())
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(format!("Tensor-Engine server started on {}", addr))
    }

    #[pyfunction]
    fn create_dgm_agent(
        d_model: usize,
        d_ff: usize,
        num_heads: usize,
        kv_heads: Option<usize>,
        use_rope: bool,
        llama_style: bool,
        llama_bias: bool,
    ) -> PyResult<DGMAgent> {
        DGMAgent::new(d_model, d_ff, num_heads, kv_heads, use_rope, llama_style, llama_bias)
    }

    m.add_function(wrap_pyfunction!(build_engine_server, m)?)?;
    m.add_function(wrap_pyfunction!(create_dgm_agent, m)?)?;

    Ok(())
}

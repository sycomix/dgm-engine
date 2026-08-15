//! Engine binary - launches Tensor-Engine HTTP server
//! 
//! This is a thin wrapper that starts the server and blocks.

fn main() {
    println!("Starting Tensor-Engine HTTP server...");
    
    // Initialize tracing/logging
    #[cfg(feature = "server")]
    {
        if let Err(e) = tensor_engine::server::run_server("0.0.0.0:8000".to_string()) {
            eprintln!("Failed to start server: {}", e);
            std::process::exit(1);
        }
    }
    
    #[cfg(not(feature = "server"))]
    {
        println!("Server feature not enabled. Enable with: --features server");
    }
}

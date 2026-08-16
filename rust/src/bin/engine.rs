//! Engine binary - launches Tensor-Engine HTTP server
//! 
//! This is a thin wrapper that starts the server and blocks.

#[tokio::main]
async fn main() {
    println!("Starting Tensor-Engine HTTP server...");
    
    // Initialize tracing/logging
    #[cfg(feature = "server")]
    {
        let config = tensor_engine::server::ServerConfig {
            host: "0.0.0.0".to_string(),
            port: 8000,
            ..Default::default()
        };
        
        if let Err(e) = tensor_engine::server::serve(config).await {
            eprintln!("Failed to start server: {}", e);
            std::process::exit(1);
        }
    }
    
    #[cfg(not(feature = "server"))]
    {
        println!("Server feature not enabled. Enable with: --features server");
    }
}

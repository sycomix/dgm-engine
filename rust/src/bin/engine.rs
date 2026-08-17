//! Engine binary - launches Tensor-Engine HTTP server
//!
//! Accepts CLI flags and delegates to ``tensor_engine::server::serve``.

fn parse_arg(args: &[String], flag: &str, default: &str) -> String {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| default.to_string())
}

fn parse_u16(args: &[String], flag: &str, default: u16) -> u16 {
    parse_arg(args, flag, &default.to_string())
        .parse()
        .unwrap_or(default)
}

fn parse_usize(args: &[String], flag: &str, default: usize) -> usize {
    parse_arg(args, flag, &default.to_string())
        .parse()
        .unwrap_or(default)
}

#[tokio::main]
async fn main() {
    println!("Starting Tensor-Engine HTTP server...");

    // The tensor_engine dependency always compiles the server module
    // (features = ["server"] in Cargo.toml).  Parse CLI flags and start.
    let args: Vec<String> = std::env::args().collect();

    let host = parse_arg(&args, "--host", "0.0.0.0");
    let port = parse_u16(&args, "--port", 8000);
    let max_concurrent = parse_usize(&args, "--max-concurrent", 10);
    let timeout_secs = parse_usize(&args, "--timeout", 30);
    let model_registry_path = {
        let v = parse_arg(&args, "--model-registry", "");
        if v.is_empty() { None } else { Some(v) }
    };

    let config = tensor_engine::server::ServerConfig {
        host,
        port,
        max_concurrent_requests: max_concurrent,
        request_timeout: std::time::Duration::from_secs(timeout_secs as u64),
        model_registry_path,
        ..Default::default()
    };

    if let Err(e) = tensor_engine::server::serve(config).await {
        eprintln!("Failed to start server: {}", e);
        std::process::exit(1);
    }
}

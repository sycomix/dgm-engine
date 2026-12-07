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

    let host = parse_arg(&args, "--host", "127.0.0.1");
    let port = parse_u16(&args, "--port", 8000);
    let max_concurrent = parse_usize(&args, "--max-concurrent", 10);
    let timeout_secs = parse_usize(&args, "--timeout", 30);
    let model_registry_path = {
        let v = parse_arg(&args, "--model-registry", "");
        if v.is_empty() { None } else { Some(v) }
    };

    // Binding to a non-loopback address exposes the server on the network with
    // no authentication. Require an explicit opt-in so the default stays local.
    if host != "127.0.0.1" && host != "localhost" && host != "::1" {
        let allow_public = args.iter().any(|arg| arg == "--allow-public-bind");
        if !allow_public {
            eprintln!(
                "Refusing to bind to {host}: the server has no authentication.\n\
                 Use --host 127.0.0.1 (default) for local use, or pass\n\
                 --allow-public-bind to acknowledge the network exposure."
            );
            std::process::exit(2);
        }
    }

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

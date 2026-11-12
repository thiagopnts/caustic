//! What the examples share: logging, Ctrl-C, the chain every input session
//! runs, and MoQ endpoints.

#![allow(dead_code)]

use caustic::broadcast::Publisher;
use caustic::runtime::Shutdown;
use caustic::ts::framing::TsDemux;
use tracing_subscriber::{EnvFilter, filter::LevelFilter};

/// Logs to stderr at `warn`, or as `RUST_LOG` says.
pub fn init_logging() {
    let directives = std::env::var(EnvFilter::DEFAULT_ENV).unwrap_or_default();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::builder()
                .with_default_directive(LevelFilter::WARN.into())
                .parse_lossy(directives),
        )
        .with_writer(std::io::stderr)
        .init();
}

/// A shutdown that Ctrl-C triggers.
pub fn shutdown_on_ctrl_c() -> Shutdown {
    let shutdown = Shutdown::new();
    let trigger = shutdown.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            trigger.trigger();
        }
    });
    shutdown
}

/// The chain each input session runs: a TS demux that continues the tracks
/// its broadcast already lists, so a reconnect keeps their readers.
pub fn demux(publisher: &Publisher) -> TsDemux {
    TsDemux::new().continuing(publisher.tracks())
}

/// The command line's `n`th argument, or `default`.
pub fn arg(n: usize, default: &str) -> String {
    std::env::args()
        .nth(n)
        .unwrap_or_else(|| default.to_owned())
}

/// A MoQ server on `bind`, with a certificate of its own for `localhost`.
/// Browsers pin its fingerprint, which `RUST_LOG=info` logs.
#[cfg(feature = "moq")]
pub fn moq_server(
    bind: &str,
) -> Result<caustic::moq::moq_tokio::Server, Box<dyn std::error::Error>> {
    let mut listen = caustic::moq::moq_tokio::listen::Config::default();
    listen.bind = Some(bind.parse()?);
    listen.tls.generate = vec!["localhost".into()];
    let server = listen.init(Default::default())?;
    log::info!(
        "MoQ on {}, certificate fingerprints {:?}",
        server.local_addr()?,
        server.certificates().fingerprints()
    );
    Ok(server)
}

/// A MoQ client that trusts the platform's certificate roots.
#[cfg(feature = "moq")]
pub fn moq_client() -> Result<caustic::moq::moq_tokio::Client, Box<dyn std::error::Error>>
{
    Ok(caustic::moq::moq_tokio::connect::Config::default().init(Default::default())?)
}

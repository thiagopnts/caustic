use tracing_subscriber::{EnvFilter, filter::LevelFilter, fmt::format::FmtSpan};

pub fn init_logging() {
    let directives = std::env::var(EnvFilter::DEFAULT_ENV).ok();

    tracing_subscriber::fmt()
        .with_env_filter(log_filter(directives.as_deref()))
        .with_span_events(FmtSpan::CLOSE)
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();
}

fn log_filter(directives: Option<&str>) -> EnvFilter {
    EnvFilter::builder()
        .with_default_directive(LevelFilter::WARN.into())
        .parse_lossy(directives.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracing::Level;
    use tracing_subscriber::prelude::*;

    fn with_filter(directives: Option<&str>, check: impl FnOnce()) {
        let subscriber = tracing_subscriber::registry().with(log_filter(directives));
        tracing::subscriber::with_default(subscriber, check);
    }

    fn assert_libsrt_rs_trace_and_other_warn() {
        assert!(tracing::enabled!(target: "libsrt_rs", Level::WARN));
        assert!(tracing::enabled!(target: "libsrt_rs", Level::DEBUG));
        assert!(tracing::enabled!(target: "libsrt_rs", Level::TRACE));
        assert!(tracing::enabled!(target: "other", Level::WARN));
        assert!(!tracing::enabled!(target: "other", Level::INFO));
        assert!(!tracing::enabled!(target: "other", Level::TRACE));
    }

    #[test]
    fn defaults_to_warn() {
        for directives in [None, Some(""), Some("libsrt_rs=invalid")] {
            with_filter(directives, || {
                assert!(tracing::enabled!(target: "libsrt_rs", Level::ERROR));
                assert!(tracing::enabled!(target: "libsrt_rs", Level::WARN));
                assert!(!tracing::enabled!(target: "libsrt_rs", Level::INFO));
                assert!(!tracing::enabled!(target: "libsrt_rs", Level::DEBUG));
                assert!(!tracing::enabled!(target: "libsrt_rs", Level::TRACE));
                assert!(tracing::enabled!(target: "other", Level::WARN));
                assert!(!tracing::enabled!(target: "other", Level::INFO));
                assert!(!tracing::enabled!(target: "other", Level::TRACE));
            });
        }
    }

    #[test]
    fn accepts_targeted_trace_override() {
        with_filter(
            Some("warn,libsrt_rs=trace"),
            assert_libsrt_rs_trace_and_other_warn,
        );
    }

    #[test]
    fn keeps_valid_directives_when_another_is_invalid() {
        with_filter(
            Some("warn,libsrt_rs=trace,bench=invalid"),
            assert_libsrt_rs_trace_and_other_warn,
        );
    }
}

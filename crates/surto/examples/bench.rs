//! `bench` — measures surto SRT throughput, latency, and loss.
//!
//! Run sender and receiver as separate OS processes for
//! accurate numbers; loopback mode shares CPU and understates throughput.
//!
//! Modes:
//!   loopback — listener + caller in one process (quick smoke test)
//!   sender   — dial a listening peer and push data
//!   receiver — listen, accept one connection, read and discard
//!
//! Output: one JSON object on stdout, diagnostics on stderr.
//!
//! Run: `cargo run --release --example bench -- -mode=loopback -type=live`

mod support;

use std::collections::HashMap;
use std::io::{self, Write};
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use surto::config::TransType;
use surto::conn::Stats;
use surto::{Listener, default_config, dial};
use tokio::net::UdpSocket;
use tokio::time::timeout;

// ---------------------------------------------------------------------------
// Benchmark result.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct BenchResult {
    role: &'static str,
    trans_type: String,
    duration_s: f64,
    bytes: u64,
    packets: u64,
    mbps_send: f64,
    mbps_recv: f64,
    rtt_ms: f64,
    rttvar_ms: f64,
    loss_pct: f64,
    retransmits: u64,
    drops: u64,
}

impl BenchResult {
    fn to_json(&self) -> String {
        format!(
            "{{\n  \"role\": \"{}\",\n  \"trans_type\": \"{}\",\n  \"duration_s\": {:.3},\n  \
             \"bytes\": {},\n  \"packets\": {},\n  \"mbps_send\": {:.1},\n  \"mbps_recv\": {:.1},\n  \
             \"rtt_ms\": {:.3},\n  \"rttvar_ms\": {:.3},\n  \"loss_pct\": {:.3},\n  \
             \"retransmits\": {},\n  \"drops\": {}\n}}",
            self.role,
            self.trans_type,
            self.duration_s,
            self.bytes,
            self.packets,
            self.mbps_send,
            self.mbps_recv,
            self.rtt_ms,
            self.rttvar_ms,
            self.loss_pct,
            self.retransmits,
            self.drops,
        )
    }
}

// ---------------------------------------------------------------------------
// SRT configuration.
// ---------------------------------------------------------------------------

fn make_cfg(trans_type: &str) -> surto::Config {
    let mut cfg = default_config();
    cfg.latency = Duration::from_millis(120);
    // BENCH_MAXBW_MBPS env overrides the send rate cap (diagnostic).
    cfg.max_bw = match std::env::var("BENCH_MAXBW_MBPS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
    {
        Some(mbps) => (mbps * 1_000_000 / 8) as i64,
        None => 10_000_000_000 / 8, // 10 Gbps (effectively uncapped)
    };
    cfg.conn_timeout = Duration::from_secs(5);
    cfg.fc = 25600;
    cfg.send_buf_size = 8192;
    cfg.recv_buf_size = 8192;
    if trans_type == "file" {
        cfg.trans_type = TransType::File;
    }
    // BENCH_STREAMID advertises an SRT streamid on dial — needed to push into a
    // funil SrtListener, which rejects empty-streamid publishers.
    if let Ok(sid) = std::env::var("BENCH_STREAMID") {
        cfg.stream_id = sid;
    }
    cfg
}

fn payload_size(trans_type: &str) -> usize {
    if trans_type == "file" {
        1456
    } else {
        1316 // SRT_LIVE_DEF_PLSIZE
    }
}

fn make_payload(size: usize) -> Vec<u8> {
    (0..size).map(|i| (i % 256) as u8).collect()
}

fn mbps(bytes: u64, d: Duration) -> f64 {
    if d.as_secs_f64() <= 0.0 {
        return 0.0;
    }
    bytes as f64 * 8.0 / 1e6 / d.as_secs_f64()
}

/// Sender loss rate, percent (NAK-reported losses over packets sent).
fn send_loss_pct(s: &Stats) -> f64 {
    if s.sent_packets == 0 {
        return 0.0;
    }
    s.lost_packets as f64 * 100.0 / s.sent_packets as f64
}

/// Receiver loss rate, percent (gap-detected losses over packets that should
/// have arrived).
fn recv_loss_pct(s: &Stats) -> f64 {
    let expected = s.recv_packets + s.recv_loss;
    if expected == 0 {
        return 0.0;
    }
    s.recv_loss as f64 * 100.0 / expected as f64
}

fn drops(s: &Stats) -> u64 {
    s.sent_dropped + s.recv_dropped
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() {
    support::init_logging();
    // The runtime flavour is selectable so we can separate runtime overhead
    // (work-stealing, cross-thread wakeups) from protocol/syscall cost when
    // comparing I/O backends. See `build_runtime`.
    let rt = build_runtime();
    rt.block_on(run());
}

/// Builds the tokio runtime per the `BENCH_RT` env var:
///   `current`   — current-thread runtime (single reactor, no work-stealing)
///   `multi:N`   — multi-thread runtime pinned to N worker threads
///   `multi` / unset — multi-thread with tokio's default worker count.
fn build_runtime() -> tokio::runtime::Runtime {
    use tokio::runtime::Builder;
    match std::env::var("BENCH_RT").ok().as_deref() {
        Some("current") => Builder::new_current_thread().enable_all().build().unwrap(),
        Some(other) if other.starts_with("multi") => {
            let mut b = Builder::new_multi_thread();
            if let Some(n) = other
                .strip_prefix("multi:")
                .and_then(|s| s.parse::<usize>().ok())
            {
                b.worker_threads(n);
            }
            b.enable_all().build().unwrap()
        }
        _ => Builder::new_multi_thread().enable_all().build().unwrap(),
    }
}

async fn run() {
    let args = parse_args();
    let mode = args
        .get("mode")
        .cloned()
        .unwrap_or_else(|| "loopback".into());
    let addr = args
        .get("addr")
        .cloned()
        .unwrap_or_else(|| "127.0.0.1:9001".into());
    let dur = parse_duration(args.get("duration").map(String::as_str).unwrap_or("10s"));
    let tt = args.get("type").cloned().unwrap_or_else(|| "live".into());

    let result = match mode.as_str() {
        "loopback" => {
            if tt == "file" {
                log::warn!(
                    "loopback shares CPU between tasks; use separate receiver and sender processes for file-mode measurements"
                );
            }
            run_loopback(dur, &tt).await
        }
        "sender" => run_sender(&addr, dur, &tt).await,
        "receiver" => run_receiver(&addr, dur, &tt).await,
        other => {
            log::error!("unknown mode: {other}");
            std::process::exit(1);
        }
    };

    if let Err(error) = writeln!(io::stdout().lock(), "{}", result.to_json()) {
        log::error!("failed to write benchmark result: {error}");
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Loopback — listener + dialer in one process
// ---------------------------------------------------------------------------

async fn run_loopback(dur: Duration, trans_type: &str) -> BenchResult {
    let cfg = make_cfg(trans_type);
    let p_size = payload_size(trans_type);

    let lsock = UdpSocket::bind("127.0.0.1:0").await.expect("bind listener");
    let mut listener = Listener::bind(lsock, cfg.clone()).expect("listen");
    let server_addr = listener.local_addr();

    let tt_owned = trans_type.to_string();
    let recv_task = tokio::spawn(async move {
        let conn = listener.accept().await.expect("accept");
        let (bytes, pkts, _elapsed) = recv_loop(&conn, dur).await;
        let stats = conn.stats().await.unwrap_or_default();
        (bytes, pkts, stats)
    });

    let csock = UdpSocket::bind("127.0.0.1:0").await.expect("bind caller");
    let conn = dial(csock, server_addr, &cfg).await.expect("dial");
    tokio::time::sleep(Duration::from_millis(20)).await; // let receiver settle

    let chunk = make_payload(p_size);
    let start = Instant::now();
    let deadline = start + dur;
    let mut total_sent = 0u64;
    let mut pkts_sent = 0u64;
    let mut last_log = start;

    while Instant::now() < deadline {
        match conn.write(&chunk).await {
            Ok(n) => {
                total_sent += n as u64;
                pkts_sent += 1;
                log_progress(&mut last_log, start, total_sent, pkts_sent);
            }
            Err(_) => break,
        }
    }
    let elapsed = start.elapsed();
    let snd_stats = conn.stats().await.unwrap_or_default();
    // Throughput excludes the graceful-close linger; CPU measurements include it.
    conn.close().await;

    let (recv_bytes, _recv_pkts, _recv_stats) = recv_task.await.expect("recv task");

    let send_mbps = mbps(total_sent, elapsed);
    let recv_mbps = mbps(recv_bytes, elapsed);
    log::info!(
        "Done: {:.1} Mbps send, {:.1} Mbps recv, RTT={:.2}ms, loss={:.3}%",
        send_mbps,
        recv_mbps,
        snd_stats.rtt_us as f64 / 1000.0,
        send_loss_pct(&snd_stats),
    );

    BenchResult {
        role: "loopback",
        trans_type: tt_owned,
        duration_s: elapsed.as_secs_f64(),
        bytes: total_sent,
        packets: pkts_sent,
        mbps_send: send_mbps,
        mbps_recv: recv_mbps,
        rtt_ms: snd_stats.rtt_us as f64 / 1000.0,
        rttvar_ms: snd_stats.rtt_var_us as f64 / 1000.0,
        loss_pct: send_loss_pct(&snd_stats),
        retransmits: snd_stats.retrans_packets,
        drops: drops(&snd_stats),
    }
}

// ---------------------------------------------------------------------------
// Sender — dial and push data
// ---------------------------------------------------------------------------

async fn run_sender(addr: &str, dur: Duration, trans_type: &str) -> BenchResult {
    let cfg = make_cfg(trans_type);
    let p_size = payload_size(trans_type);
    let remote: SocketAddr = addr.parse().expect("parse addr");

    log::info!("Connecting to {addr} ({trans_type})...");
    let sock = UdpSocket::bind("0.0.0.0:0").await.expect("bind");
    let conn = std::sync::Arc::new(dial(sock, remote, &cfg).await.expect("dial"));
    log::info!("Connected.");
    tokio::time::sleep(Duration::from_millis(20)).await;

    // Diagnostic: BENCH_PIPELINE>1 drives the connection from N concurrent
    // writer tasks instead of a single synchronous write loop.
    let pipeline: usize = std::env::var("BENCH_PIPELINE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);

    let start = Instant::now();
    let deadline = start + dur;
    let total = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let pkts = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));

    // Diagnostic: BENCH_CC_DBG samples the sender's congestion-control state every
    // 500ms — distinguishes pacing-limited (snd_period) from window-limited
    // (flow_window) throughput and shows what link capacity / delivery rate the
    // receiver advertises back.
    if log::log_enabled!(log::Level::Debug) && std::env::var("BENCH_CC_DBG").is_ok() {
        let c = conn.clone();
        tokio::spawn(async move {
            while Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(500)).await;
                if let Some(s) = c.stats().await {
                    log::debug!(
                        "CC t+{:>4.1}s sndPeriod={:>5}us (~{:>6} pkt/s) flowWin={:>6} flight={:>6} smoothBW={:>7} smoothDR={:>7} rtt={}us recvACK={} recvNAK={}",
                        start.elapsed().as_secs_f64(),
                        s.pkt_send_period_us,
                        if s.pkt_send_period_us > 0 {
                            1_000_000 / s.pkt_send_period_us
                        } else {
                            0
                        },
                        s.flow_window,
                        s.flight_size,
                        s.smooth_bw,
                        s.smooth_delivery,
                        s.rtt_us,
                        s.recv_acks,
                        s.recv_naks,
                    );
                }
            }
        });
    }

    let mut writers = Vec::new();
    for _ in 0..pipeline {
        let c = conn.clone();
        let total = total.clone();
        let pkts = pkts.clone();
        let chunk = make_payload(p_size);
        writers.push(tokio::spawn(async move {
            while Instant::now() < deadline {
                match c.write(&chunk).await {
                    Ok(n) => {
                        total.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
                        pkts.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    Err(_) => break,
                }
            }
        }));
    }
    for w in writers {
        let _ = w.await;
    }

    let total_sent = total.load(std::sync::atomic::Ordering::Relaxed);
    let pkts_sent = pkts.load(std::sync::atomic::Ordering::Relaxed);
    let elapsed = start.elapsed();
    let stats = conn.stats().await.unwrap_or_default();
    let send_mbps = mbps(total_sent, elapsed);
    log::info!(
        "Sender done: {:.1} Mbps, RTT={:.2}ms, loss={:.3}%",
        send_mbps,
        stats.rtt_us as f64 / 1000.0,
        send_loss_pct(&stats),
    );
    // Throughput excludes the graceful-close linger; CPU measurements include it.
    conn.close().await;

    BenchResult {
        role: "sender",
        trans_type: trans_type.to_string(),
        duration_s: elapsed.as_secs_f64(),
        bytes: total_sent,
        packets: pkts_sent,
        mbps_send: send_mbps,
        mbps_recv: 0.0,
        rtt_ms: stats.rtt_us as f64 / 1000.0,
        rttvar_ms: stats.rtt_var_us as f64 / 1000.0,
        loss_pct: send_loss_pct(&stats),
        retransmits: stats.retrans_packets,
        drops: drops(&stats),
    }
}

// ---------------------------------------------------------------------------
// Receiver — listen, accept, read
// ---------------------------------------------------------------------------

async fn run_receiver(addr: &str, dur: Duration, trans_type: &str) -> BenchResult {
    let cfg = make_cfg(trans_type);
    let bind: SocketAddr = addr.parse().expect("parse addr");

    log::info!("Listening on {addr} ({trans_type})...");
    let sock = UdpSocket::bind(bind).await.expect("bind");
    let mut listener = Listener::bind(sock, cfg).expect("listen");
    log::info!(target: "surto::bench::ready", "READY");

    let conn = listener.accept().await.expect("accept");
    log::info!("Accepted connection.");

    let (total_recv, pkts, elapsed) = recv_loop(&conn, dur).await;
    let stats = conn.stats().await.unwrap_or_default();
    let recv_mbps = mbps(total_recv, elapsed);
    log::info!("Receiver done: {recv_mbps:.1} Mbps, {pkts} packets");

    BenchResult {
        role: "receiver",
        trans_type: trans_type.to_string(),
        duration_s: elapsed.as_secs_f64(),
        bytes: total_recv,
        packets: pkts,
        mbps_send: 0.0,
        mbps_recv: recv_mbps,
        rtt_ms: stats.rtt_us as f64 / 1000.0,
        rttvar_ms: stats.rtt_var_us as f64 / 1000.0,
        loss_pct: recv_loss_pct(&stats),
        retransmits: stats.retrans_packets,
        drops: drops(&stats),
    }
}

/// Reads until the stream closes or stalls. Returns (bytes, packets, elapsed)
/// where `elapsed` spans from the first read attempt to the last byte received —
/// the active receive window, independent of how the peer tears the link down.
async fn recv_loop(conn: &surto::Conn, dur: Duration) -> (u64, u64, Duration) {
    // Inactivity gap that ends the measurement: long enough never to trip on
    // pacing jitter at multi-Gbps, short enough to finish promptly after the
    // sender stops. Bounded by an overall safety ceiling.
    let idle_gap = Duration::from_secs(2);
    let hard_deadline = Instant::now() + dur + Duration::from_secs(30);

    let start = Instant::now();
    let mut last = start;
    let mut total = 0u64;
    let mut pkts = 0u64;
    let mut last_log = start;

    loop {
        if Instant::now() >= hard_deadline {
            break;
        }
        match timeout(idle_gap, conn.read()).await {
            Ok(Some(msg)) => {
                total += msg.len() as u64;
                pkts += 1;
                last = Instant::now();
                log_progress(&mut last_log, start, total, pkts);
            }
            Ok(None) => break, // clean EOF
            Err(_) => break,   // inactivity — sender finished
        }
    }
    let elapsed = last.saturating_duration_since(start);
    (total, pkts, elapsed)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn log_progress(last_log: &mut Instant, start: Instant, bytes: u64, pkts: u64) {
    if !log::log_enabled!(log::Level::Info) {
        return;
    }
    let now = Instant::now();
    if now.duration_since(*last_log) < Duration::from_secs(2) {
        return;
    }
    let elapsed = now.duration_since(start).as_secs_f64();
    if elapsed > 0.0 {
        log::info!(
            "  [{:.0}s] {:.1} Mbps ({} pkts)",
            elapsed,
            bytes as f64 * 8.0 / 1e6 / elapsed,
            pkts
        );
    }
    *last_log = now;
}

/// Parses `-key=value`, `--key=value`, and `-key value` style flags.
fn parse_args() -> HashMap<String, String> {
    let mut map = HashMap::new();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let a = &argv[i];
        if let Some(stripped) = a.strip_prefix('-').map(|s| s.trim_start_matches('-')) {
            if let Some((k, v)) = stripped.split_once('=') {
                map.insert(k.to_string(), v.to_string());
            } else if i + 1 < argv.len() && !argv[i + 1].starts_with('-') {
                map.insert(stripped.to_string(), argv[i + 1].clone());
                i += 1;
            } else {
                map.insert(stripped.to_string(), String::new());
            }
        }
        i += 1;
    }
    map
}

/// Parses `10s`, `500ms`, or a bare number of seconds.
fn parse_duration(s: &str) -> Duration {
    let s = s.trim();
    if let Some(ms) = s.strip_suffix("ms") {
        Duration::from_secs_f64(ms.trim().parse::<f64>().unwrap_or(10.0) / 1000.0)
    } else if let Some(sec) = s.strip_suffix('s') {
        Duration::from_secs_f64(sec.trim().parse::<f64>().unwrap_or(10.0))
    } else {
        Duration::from_secs_f64(s.parse::<f64>().unwrap_or(10.0))
    }
}

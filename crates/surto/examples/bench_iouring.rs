//! `bench_iouring` — a single-connection io_uring-vs-readiness micro-benchmark
//! for surto's **sans-io core**, deliberately stripped of the production io edge.
//!
//! Why this exists: the standard `bench` (over the `Mux` + per-connection driver
//! task + mpsc channels, on whatever tokio runtime it is launched with) mixes
//! several costs — per-datagram syscalls, two mpsc channel hops per packet, the
//! `Mutex<HashMap>` demux, three allocations per packet, and the tokio runtime
//! flavour. To answer "does io_uring help?" we must isolate the *I/O mechanism*
//! from all of that. So this binary runs the protocol state machine INLINE on a
//! single thread with NO Mux and NO channels, and swaps only the datagram
//! backend:
//!
//!   -backend poll   readiness model: std UDP send/recv (one syscall per
//!                   datagram) + libc::poll to block — the epoll-equivalent.
//!   -backend uring  completion model: raw io_uring with batched submit/reap
//!                   (many datagrams per io_uring_enter) — the true io_uring
//!                   ceiling (tokio-uring 0.5 cannot batch, so it is not used).
//!
//! Decomposition: (uring − poll) isolates io_uring's contribution; (poll −
//! `bench` current_thread) isolates the channel-hop/dispatch cost. Validate the
//! run by checking delivered ≈ offered in the JSON.
//!
//! No handshake: the TSBPD time base is `Timestamp(0)` regardless of handshake
//! (it only negotiates the *delay*, supplied here via `ConnConfig`), so a
//! pre-negotiated config (fixed socket IDs / ISN / ports) is faithful for
//! throughput/CPU — exactly as the in-repo io tests construct `Connection::new`
//! directly. Receiver binds `-addr`; sender binds `addr.port + 1`; each
//! `connect()`s to the other, so the hot path uses addr-less send/recv.
//!
//! Linux-only; gated behind the `io-uring-bench` feature; never built by default
//! and not part of any shipped artifact.
//!
//! Run (separate processes):
//!   cargo run --release --features io-uring-bench --example bench_iouring -- \
//!     -mode receiver -backend uring -addr 127.0.0.1:9501 -duration 10s -type live
//!   cargo run --release --features io-uring-bench --example bench_iouring -- \
//!     -mode sender   -backend uring -addr 127.0.0.1:9501 -duration 10s -type live

mod support;

use std::collections::{HashMap, VecDeque};
use std::io::{self, Write};
use std::net::{SocketAddr, UdpSocket};
use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

use io_uring::{IoUring, opcode, types};

use surto::clock::{Clock, Microseconds, RealClock};
use surto::config::CongestionType;
use surto::conn::{ConnConfig, Connection, Error, Event};
use surto::packet::{Packet, PacketEncryption};
use surto::seq::Number;

// --- pre-negotiated parameters (both processes must agree) -------------------
const MSS: usize = 1500;
const SND_ID: u32 = 0x1111_1111;
const RCV_ID: u32 = 0x2222_2222;
const ISN: u32 = 100_000;

// --- inline driver budgets (mirror io/conn.rs) ------------------------------
const FLUSH_BUDGET: usize = 1024;
const WRITE_BUDGET: usize = 1024;

// --- io_uring sizing --------------------------------------------------------
// RECV_RING must comfortably exceed the worst-case datagrams that pile up
// between two reaps; exhausting the armed buffers makes the kernel drop
// datagrams (loss → retransmits). Both are env-tunable for sweeping. Kept well
// under the kernel's 32768 CQ-entry ceiling (CQ defaults to 2x SQ).
const RING_ENTRIES: u32 = 16384;
const SEND_TAG: u64 = 1 << 32; // user_data tag distinguishing send from recv

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

const LINGER: Duration = Duration::from_millis(500);
const IDLE_GAP: Duration = Duration::from_secs(2);

// ---------------------------------------------------------------------------
// Result — JSON schema shared with examples/bench.rs.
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

fn payload_size(tt: &str) -> usize {
    if tt == "file" { 1456 } else { 1316 }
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

fn max_bw() -> i64 {
    match std::env::var("BENCH_MAXBW_MBPS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
    {
        Some(mbps) => (mbps * 1_000_000 / 8) as i64,
        None => 10_000_000_000 / 8,
    }
}

/// Builds the pre-negotiated connection config (the values `build_conn_config`
/// would produce after a handshake with the bench's SRT settings).
fn build_cfg(tt: &str, own_id: u32, peer_id: u32, peer: SocketAddr) -> ConnConfig {
    let live = tt != "file";
    ConnConfig {
        socket_id: own_id,
        remote_addr: Some(peer),
        peer_socket_id: peer_id,
        send_isn: Number::new(ISN),
        recv_isn: Number::new(ISN),
        send_buf_size: 8192,
        recv_buf_size: 8192,
        tsbpd_delay: if live {
            Microseconds(120_000)
        } else {
            Microseconds(0)
        },
        peer_nak_report: true,
        nak_report: true,
        retransmit_algo: 1,
        peer_idle_timeout: Microseconds(5_000_000),
        fc: 25600,
        payload_size: payload_size(tt),
        max_bw: max_bw(),
        congestion: if live {
            CongestionType::Live
        } else {
            CongestionType::File
        },
        message_api: live,
        snd_ts_base: 0,
        crypto: None,
        active_key: PacketEncryption::None,
        packet_filter: String::new(),
        peer_start_time: 0,
        peer_srt_version: 0,
        peer_tsbpd_delay: Microseconds(0),
        snd_drop_delay: 0,
        drift_tracer: true,
        passphrase: String::new(),
        km_refresh_rate: 0,
        km_pre_announce: 0,
        loss_max_ttl: 0,
        max_rexmit_bw: 0,
        input_bw: 0,
        min_input_bw: 0,
        overhead_bw: 25,
        is_server: false,
        enforced_encryption: false,
        group_connect: false,
        group_id: 0,
        peer_group_id: 0,
        group_type: 0,
        group_weight: 0,
        hs_version: 0,
        is_initiator: false,
        min_version: 0,
        linger: Duration::from_millis(500),
    }
}

/// Roles/addresses, derived so the two processes agree without a handshake.
struct Wiring {
    bind: SocketAddr,
    peer: SocketAddr,
    own_id: u32,
    peer_id: u32,
}

fn wiring(mode: &str, addr: SocketAddr) -> Wiring {
    let mut snd = addr;
    snd.set_port(addr.port() + 1);
    match mode {
        "sender" => Wiring {
            bind: snd,
            peer: addr,
            own_id: SND_ID,
            peer_id: RCV_ID,
        },
        _ => Wiring {
            bind: addr,
            peer: snd,
            own_id: RCV_ID,
            peer_id: SND_ID,
        },
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
fn main() {
    support::init_logging();
    let args = parse_args();
    let mode = args
        .get("mode")
        .cloned()
        .unwrap_or_else(|| "receiver".into());
    let backend = args
        .get("backend")
        .cloned()
        .unwrap_or_else(|| "uring".into());
    let addr: SocketAddr = args
        .get("addr")
        .cloned()
        .unwrap_or_else(|| "127.0.0.1:9501".into())
        .parse()
        .expect("parse addr");
    let dur = parse_duration(args.get("duration").map(String::as_str).unwrap_or("10s"));
    let tt = args.get("type").cloned().unwrap_or_else(|| "live".into());

    let w = wiring(&mode, addr);
    let cfg = build_cfg(&tt, w.own_id, w.peer_id, w.peer);
    let sock = UdpSocket::bind(w.bind).expect("bind");
    sock.connect(w.peer).expect("connect");

    log::info!(target: "surto::bench::ready",
        "bench_iouring: mode={mode} backend={backend} type={tt} bind={} peer={} (READY)",
        w.bind, w.peer
    );

    let sender = mode == "sender";
    let result = match backend.as_str() {
        "poll" | "epoll" => run_poll(sock, cfg, sender, &tt, dur),
        "uring" | "iouring" => run_uring(sock, cfg, sender, &tt, dur),
        other => {
            log::error!("unknown backend: {other} (want poll|uring)");
            std::process::exit(1);
        }
    };
    if let Err(error) = writeln!(io::stdout().lock(), "{}", result.to_json()) {
        log::error!("failed to write benchmark result: {error}");
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Shared bookkeeping for both backends.
// ---------------------------------------------------------------------------
struct Run {
    conn: Connection,
    clk: RealClock,
    sender: bool,
    tt: String,
    chunk: Vec<u8>,
    // counters
    offered: u64,
    offered_pkts: u64,
    delivered: u64,
    // timing
    start: Instant,
    deadline: Instant,
    first_data: Option<Instant>,
    last_data: Instant,
    // next periodic-timer deadline, in clock microseconds (the SRT SYN tick)
    tick_us: i64,
    // state
    closing: bool,
    linger_deadline: Option<Instant>,
    done: bool,
}

/// SRT SYN interval — the periodic maintenance tick (matches io/conn.rs::TICK).
const TICK_US: i64 = 10_000;

impl Run {
    fn new(conn: Connection, sender: bool, tt: &str, dur: Duration) -> Run {
        let now = Instant::now();
        let p = payload_size(tt);
        Run {
            conn,
            clk: RealClock::new(),
            sender,
            tt: tt.to_string(),
            chunk: make_payload(p),
            offered: 0,
            offered_pkts: 0,
            delivered: 0,
            start: now,
            deadline: now + dur,
            first_data: None,
            last_data: now,
            tick_us: 0,
            closing: false,
            linger_deadline: None,
            done: false,
        }
    }

    /// Fires the periodic protocol timer (ACK cadence, congestion-window growth,
    /// retransmit/keepalive timers) on a ~10ms cadence, like the real driver's
    /// `tick`. Without it the connection window-locks at the initial cwnd.
    fn maybe_tick(&mut self, now: surto::clock::Timestamp) {
        if now.0 >= self.tick_us {
            self.conn.handle_timeout(now);
            self.tick_us = now.0 + TICK_US; // MissedTickBehavior::Delay
        }
    }

    /// Fills the send buffer with payload up to the write budget (sender only),
    /// until the deadline or WouldBlock.
    fn fill(&mut self, now: surto::clock::Timestamp) {
        if !self.sender || self.closing {
            return;
        }
        if Instant::now() >= self.deadline {
            self.closing = true;
            return;
        }
        let mut n = 0;
        while n < WRITE_BUDGET {
            match self.conn.write(now, &self.chunk) {
                Ok(w) => {
                    self.offered += w as u64;
                    self.offered_pkts += 1;
                    n += 1;
                }
                Err(Error::WouldBlock) => break,
                Err(_) => {
                    self.done = true;
                    break;
                }
            }
        }
    }

    /// Delivers readable application data into the byte counter (receiver).
    fn drain_reads(&mut self, now: surto::clock::Timestamp) {
        while let Some(d) = self.conn.read(now) {
            if self.first_data.is_none() {
                self.first_data = Some(Instant::now());
            }
            self.delivered += d.len() as u64;
            self.last_data = Instant::now();
        }
    }

    /// Surfaces terminal events; returns true if the connection has closed.
    fn check_events(&mut self) {
        while let Some(ev) = self.conn.poll_event() {
            if ev == Event::Closed {
                self.done = true;
            }
        }
    }

    /// Drives the close handshake once `closing`: when the send buffer is fully
    /// drained or the linger deadline passes, queue SHUTDOWN and finish.
    fn maybe_finish_close(&mut self, now: surto::clock::Timestamp) {
        if !self.closing {
            return;
        }
        let dl = *self
            .linger_deadline
            .get_or_insert_with(|| Instant::now() + LINGER);
        if self.conn.send_buffer_empty() || Instant::now() >= dl {
            self.conn.queue_shutdown(now);
            self.done = true; // caller flushes remaining poll_transmit before exit
        }
    }

    /// Receiver idle detection: end the measurement once data has flowed and
    /// then stalled for IDLE_GAP (the sender finished), bounded by a ceiling.
    fn receiver_idle(&self) -> bool {
        !self.sender && self.first_data.is_some() && self.last_data.elapsed() > IDLE_GAP
    }

    fn into_result(mut self) -> BenchResult {
        let now = self.clk.now();
        let stats = self.conn.stats(now, false);
        if self.sender {
            let elapsed = self.deadline.saturating_duration_since(self.start);
            let send_mbps = mbps(self.offered, elapsed);
            log::info!(
                "sender done: {:.1} Mbps offered, rtt={:.2}ms, loss={:.3}%",
                send_mbps,
                stats.rtt_us as f64 / 1000.0,
                send_loss_pct(&stats),
            );
            BenchResult {
                role: "sender",
                trans_type: self.tt,
                duration_s: elapsed.as_secs_f64(),
                bytes: self.offered,
                packets: self.offered_pkts,
                mbps_send: send_mbps,
                rtt_ms: stats.rtt_us as f64 / 1000.0,
                rttvar_ms: stats.rtt_var_us as f64 / 1000.0,
                loss_pct: send_loss_pct(&stats),
                retransmits: stats.retrans_packets,
                drops: stats.sent_dropped + stats.recv_dropped,
                ..Default::default()
            }
        } else {
            let window = self
                .first_data
                .map(|f| self.last_data.saturating_duration_since(f))
                .unwrap_or_default();
            let recv_mbps = mbps(self.delivered, window);
            log::info!(
                "receiver done: {recv_mbps:.1} Mbps delivered, {} bytes",
                self.delivered
            );
            BenchResult {
                role: "receiver",
                trans_type: self.tt,
                duration_s: window.as_secs_f64(),
                bytes: self.delivered,
                mbps_recv: recv_mbps,
                rtt_ms: stats.rtt_us as f64 / 1000.0,
                rttvar_ms: stats.rtt_var_us as f64 / 1000.0,
                loss_pct: recv_loss_pct(&stats),
                retransmits: stats.retrans_packets,
                drops: stats.sent_dropped + stats.recv_dropped,
                ..Default::default()
            }
        }
    }
}

fn send_loss_pct(s: &surto::conn::Stats) -> f64 {
    if s.sent_packets == 0 {
        return 0.0;
    }
    s.lost_packets as f64 * 100.0 / s.sent_packets as f64
}

fn recv_loss_pct(s: &surto::conn::Stats) -> f64 {
    let expected = s.recv_packets + s.recv_loss;
    if expected == 0 {
        return 0.0;
    }
    s.recv_loss as f64 * 100.0 / expected as f64
}

/// Microseconds until the next wake — the sooner of the connection's pacing/
/// timer deadline and the next periodic tick. `None` means work is already due
/// (don't block, spin to drain).
fn combined_wait_us(
    conn: &Connection,
    now: surto::clock::Timestamp,
    tick_us: i64,
) -> Option<i64> {
    let tick = tick_us - now.0;
    let timer = match conn.poll_timeout() {
        Some(t) => t.0 - now.0,
        None => 100_000, // bound the wait so close/idle is re-checked
    };
    let w = timer.min(tick);
    if w <= 0 { None } else { Some(w) }
}

// ===========================================================================
// Backend 1: readiness model (std UDP + libc::poll) — the epoll equivalent.
// ===========================================================================
fn run_poll(
    sock: UdpSocket,
    cfg: ConnConfig,
    sender: bool,
    tt: &str,
    dur: Duration,
) -> BenchResult {
    sock.set_nonblocking(true).expect("nonblocking");
    let fd = sock.as_raw_fd();
    let mut r = Run::new(Connection::new(cfg), sender, tt, dur);

    // Per-pass recv drain cap (control for the io_uring ring-size effect): a
    // smaller cap means smaller batches → ACKs flow sooner → the sender stays
    // fed. Defaults high so behaviour is unchanged unless swept.
    let recv_cap = env_usize("BENCH_RECV_RING", 65536);

    let mut sbuf = [0u8; MSS];
    let mut rbuf = [0u8; MSS];
    let hard_deadline = Instant::now() + dur + Duration::from_secs(30);

    while !r.done {
        if Instant::now() >= hard_deadline {
            break;
        }
        let now = r.clk.now();
        r.maybe_tick(now);

        r.fill(now);

        // Drain due outbound packets to the wire (synchronous backpressure on
        // EAGAIN via poll(POLLOUT) — mirrors tokio's send_to awaiting writable).
        let mut flushed = 0;
        while flushed < FLUSH_BUDGET {
            match r.conn.poll_transmit(now) {
                Some(p) => {
                    let n = p.marshal(&mut sbuf).expect("marshal");
                    send_blocking(fd, &sbuf[..n]);
                    flushed += 1;
                }
                None => break,
            }
        }

        // Drain available inbound datagrams, up to the per-pass cap.
        let mut drained = 0;
        while drained < recv_cap {
            match sock.recv(&mut rbuf) {
                Ok(n) => {
                    if let Ok(pkt) = Packet::parse(&rbuf[..n], None) {
                        r.conn.handle_packet(now, pkt);
                    }
                    drained += 1;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }

        r.drain_reads(now);
        r.check_events();
        if Instant::now() >= r.deadline {
            r.closing = true;
        }
        r.maybe_finish_close(now);
        if r.receiver_idle() {
            break;
        }
        if r.done {
            // Flush any control packets (e.g. SHUTDOWN) queued by the close.
            let now = r.clk.now();
            while let Some(p) = r.conn.poll_transmit(now) {
                let n = p.marshal(&mut sbuf).expect("marshal");
                send_blocking(fd, &sbuf[..n]);
            }
            break;
        }

        // Block until the next packet or deadline. ppoll gives nanosecond
        // granularity — a millisecond floor would wreck sub-ms LiveCC pacing.
        if let Some(us) = combined_wait_us(&r.conn, now, r.tick_us) {
            wait_in(fd, us.min(100_000));
        }
    }

    r.into_result()
}

/// Sends `buf` in full, waiting for writability on EAGAIN (loopback rarely
/// blocks, but at line rate the kernel UDP send buffer can fill).
fn send_blocking(fd: libc::c_int, buf: &[u8]) {
    loop {
        let n =
            unsafe { libc::send(fd, buf.as_ptr() as *const libc::c_void, buf.len(), 0) };
        if n >= 0 {
            return;
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::WouldBlock {
            poll_out(fd, 1000);
            continue;
        }
        return; // peer gone / fatal — drop, the protocol will retransmit/close
    }
}

/// Waits up to `us` microseconds for the socket to become readable (ppoll, so
/// the timeout has nanosecond resolution — matching the io_uring timespec wait).
fn wait_in(fd: libc::c_int, us: i64) {
    let ts = libc::timespec {
        tv_sec: (us / 1_000_000) as libc::time_t,
        tv_nsec: ((us % 1_000_000) * 1000) as libc::c_long,
    };
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    unsafe { libc::ppoll(&mut pfd, 1, &ts, std::ptr::null()) };
}

fn poll_out(fd: libc::c_int, timeout_ms: libc::c_int) {
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLOUT,
        revents: 0,
    };
    unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
}

// ===========================================================================
// Backend 2: completion model (raw io_uring, batched submit/reap).
// ===========================================================================
fn run_uring(
    sock: UdpSocket,
    cfg: ConnConfig,
    sender: bool,
    tt: &str,
    dur: Duration,
) -> BenchResult {
    let recv_ring = env_usize("BENCH_RECV_RING", 2048);
    let send_pool = env_usize("BENCH_SEND_POOL", 4096);
    let fd = types::Fd(sock.as_raw_fd());
    // SINGLE_ISSUER + COOP_TASKRUN: the recommended setup for a single-threaded
    // reactor — only one thread submits, and completion task-work runs
    // cooperatively on enter instead of via IPIs, cutting system-time overhead.
    let mut ring = IoUring::builder()
        .setup_single_issuer()
        .setup_coop_taskrun()
        .build(RING_ENTRIES)
        .expect("io_uring");
    let mut r = Run::new(Connection::new(cfg), sender, tt, dur);

    // Stable recv buffers, each kept armed in the kernel; user_data = index.
    let mut recv_bufs: Vec<Box<[u8; MSS]>> =
        (0..recv_ring).map(|_| Box::new([0u8; MSS])).collect();
    // Send buffer pool; user_data = SEND_TAG | index.
    let mut send_bufs: Vec<Box<[u8; MSS]>> =
        (0..send_pool).map(|_| Box::new([0u8; MSS])).collect();
    let mut send_free: Vec<usize> = (0..send_pool).collect();

    // Outbound packets awaiting a free send buffer (backpressure).
    let mut pending_tx: VecDeque<Packet> = VecDeque::new();
    // SQEs to submit on the next enter (sends + recv re-arms).
    let mut entries: Vec<io_uring::squeue::Entry> =
        Vec::with_capacity(recv_ring + send_pool);

    // Arm all recv buffers and submit once before the loop.
    for (i, b) in recv_bufs.iter_mut().enumerate() {
        let e = opcode::Recv::new(fd, b.as_mut_ptr(), MSS as u32)
            .build()
            .user_data(i as u64);
        entries.push(e);
    }
    push_all(&mut ring, &mut entries);
    ring.submit().expect("initial submit");

    let hard_deadline = Instant::now() + dur + Duration::from_secs(30);

    // Diagnostics (stderr only): how many io_uring_enter calls per datagram, and
    // the reap batch depth — the key signal for whether io_uring is amortizing.
    let dbg = std::env::var("BENCH_URING_DBG").is_ok();
    let mut enters: u64 = 0;
    let mut send_cqes: u64 = 0;
    let mut recv_cqes: u64 = 0;
    let mut max_batch: usize = 0;
    let mut reaped: Vec<(u64, i32)> = Vec::with_capacity(recv_ring + send_pool);

    while !r.done {
        if Instant::now() >= hard_deadline {
            break;
        }
        let now = r.clk.now();
        r.maybe_tick(now);

        r.fill(now);

        // Pull due outbound packets into the pending queue (bounded).
        let mut pulled = 0;
        while pulled < FLUSH_BUDGET {
            match r.conn.poll_transmit(now) {
                Some(p) => {
                    pending_tx.push_back(p);
                    pulled += 1;
                }
                None => break,
            }
        }

        // Marshal pending packets into free send buffers, enqueueing Send SQEs.
        while let Some(&idx) = send_free.last() {
            let Some(p) = pending_tx.pop_front() else {
                break;
            };
            let n = p.marshal(&mut send_bufs[idx][..]).expect("marshal");
            send_free.pop();
            let e = opcode::Send::new(fd, send_bufs[idx].as_ptr(), n as u32)
                .build()
                .user_data(SEND_TAG | idx as u64);
            entries.push(e);
        }

        r.drain_reads(now);
        r.check_events();
        if Instant::now() >= r.deadline {
            r.closing = true;
        }
        r.maybe_finish_close(now);
        if r.receiver_idle() {
            break;
        }

        // One enter per pass: flush queued SQEs and, when idle, wait up to the
        // next deadline for a completion. Avoid empty enters (no SQEs to submit
        // and work already due → just reap what the kernel has produced).
        let had = !entries.is_empty();
        push_all(&mut ring, &mut entries);
        if r.done {
            if had {
                ring.submit().ok();
                enters += 1;
            }
        } else {
            match combined_wait_us(&r.conn, now, r.tick_us) {
                None => {
                    // Work is due now — flush sends if any, never block.
                    if had {
                        ring.submit().ok();
                        enters += 1;
                    }
                }
                Some(us) => {
                    // Submit (any) SQEs and block up to `us` for >=1 completion.
                    let ts = types::Timespec::new()
                        .sec((us / 1_000_000) as u64)
                        .nsec(((us % 1_000_000) * 1000) as u32);
                    let sa = types::SubmitArgs::new().timespec(&ts);
                    enters += 1;
                    match ring.submitter().submit_with_args(1, &sa) {
                        Ok(_) => {}
                        Err(e) if e.raw_os_error() == Some(libc::ETIME) => {}
                        Err(e) if e.raw_os_error() == Some(libc::EINTR) => {}
                        Err(_) => {}
                    }
                }
            }
        }

        // Reap completions: free send buffers, parse received datagrams, re-arm.
        let now2 = r.clk.now();
        reaped.clear();
        for cqe in ring.completion() {
            reaped.push((cqe.user_data(), cqe.result()));
        }
        if reaped.len() > max_batch {
            max_batch = reaped.len();
        }
        for &(ud, res) in &reaped {
            if ud & SEND_TAG != 0 {
                let idx = (ud & !SEND_TAG) as usize;
                send_free.push(idx);
                send_cqes += 1;
            } else {
                let idx = ud as usize;
                recv_cqes += 1;
                if res > 0 {
                    let n = res as usize;
                    if let Ok(pkt) = Packet::parse(&recv_bufs[idx][..n], None) {
                        r.conn.handle_packet(now2, pkt);
                    }
                }
                // Re-arm this recv buffer.
                let e = opcode::Recv::new(fd, recv_bufs[idx].as_mut_ptr(), MSS as u32)
                    .build()
                    .user_data(idx as u64);
                entries.push(e);
            }
        }

        if r.done {
            // Flush close/control packets synchronously before exit.
            let now = r.clk.now();
            let mut sbuf = [0u8; MSS];
            while let Some(p) = r.conn.poll_transmit(now) {
                let n = p.marshal(&mut sbuf).expect("marshal");
                unsafe {
                    libc::send(fd.0, sbuf.as_ptr() as *const libc::c_void, n, 0);
                }
            }
            break;
        }
    }

    if dbg {
        let pkts = send_cqes.max(recv_cqes).max(1);
        log::debug!(
            "uring: enters={enters} send_cqes={send_cqes} recv_cqes={recv_cqes} \
             enters/pkt={:.2} max_reap_batch={max_batch}",
            enters as f64 / pkts as f64,
        );
    }

    r.into_result()
}

/// Pushes all queued SQEs into the submission ring, submitting to make room if
/// the ring fills. Clears `entries`.
fn push_all(ring: &mut IoUring, entries: &mut Vec<io_uring::squeue::Entry>) {
    let mut i = 0;
    while i < entries.len() {
        {
            let mut sq = ring.submission();
            while i < entries.len() {
                // SAFETY: every buffer referenced by an SQE is owned for the
                // run's lifetime (recv_bufs / send_bufs are boxed and live in
                // run_uring's stack frame across all submit/reap cycles).
                if unsafe { sq.push(&entries[i]) }.is_ok() {
                    i += 1;
                } else {
                    break;
                }
            }
        }
        if i < entries.len() {
            ring.submit().ok();
        }
    }
    entries.clear();
}

// ---------------------------------------------------------------------------
// Arg parsing (same flag styles as examples/bench.rs).
// ---------------------------------------------------------------------------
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

//! The async connection driver: one task owns the sans-io [`Connection`] and
//! pumps it from socket, timer, and application events.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{Mutex, mpsc, oneshot};

use super::mux::Mux;
use crate::clock::{Clock, Microseconds, RealClock, Timestamp};
use crate::conn::{
    ConnState, Connection, Error, Event, ExtendedStats, GroupConnInfo, SockOpt,
    SockOptValue, Stats,
};
use crate::msgctrl::{MsgCtrl, MsgCtrlRead};
use crate::packet::Packet;
use crate::seq::Number;

/// A driver-local periodic statistics callback. The protocol core stores
/// only its firing interval.
type StatsCallback = Box<dyn FnMut(Stats) + Send>;

/// SRT SYN interval — the periodic timer tick.
const TICK: Duration = Duration::from_millis(10);

/// A request from the application to send data. `mc` carries optional
/// per-message control overrides (`None` ⇒ a plain [`Connection::write`]); both
/// the plain and per-message paths share this command and the driver's blocking/
/// retry plumbing.
struct WriteCmd {
    data: Vec<u8>,
    mc: Option<MsgCtrl>,
    resp: oneshot::Sender<Result<usize, Error>>,
}

/// A delivered application message plus its per-message read metadata.
struct ReadItem {
    data: Vec<u8>,
    ctrl: MsgCtrlRead,
}

/// An out-of-band control request serviced by the driver against the live
/// [`Connection`]: runtime socket options, connection state, and poll events.
/// (Per-message writes ride [`WriteCmd`] to reuse the write blocking path.)
#[non_exhaustive]
enum CtrlCmd {
    /// Read a socket option.
    GetOption(SockOpt, oneshot::Sender<Result<SockOptValue, Error>>),
    /// Write a socket option.
    SetOption(SockOpt, SockOptValue, oneshot::Sender<Result<(), Error>>),
    /// Query the connection state.
    State(oneshot::Sender<ConnState>),
    /// Query the current poll event flags.
    Events(oneshot::Sender<u32>),
    /// Read interval stats (`stats(clear = true)`).
    StatsInterval(oneshot::Sender<Stats>),
    /// Read extended stats (with the `clear` flag).
    ExtendedStats(bool, oneshot::Sender<ExtendedStats>),
    /// Register/clear the periodic stats callback: the firing cadence (`None`
    /// unregisters) plus the closure the driver invokes.
    OnStats(Option<Microseconds>, Option<StatsCallback>),
    /// Read the next send sequence number (the group scheduling sequence).
    SchedSeqNo(oneshot::Sender<Number>),
    /// Override the next send sequence to the group's; reply is whether applied.
    OverrideSndSeq(Number, oneshot::Sender<bool>),
    /// Read the sender-side acknowledged boundary (replay-buffer prune).
    SendAckedSeq(oneshot::Sender<Number>),
    /// Reset the receiver to a new ISN (idle backup-link synchronization).
    ResetRecvState(Number, oneshot::Sender<()>),
    /// Read the sampled input rate, bytes/sec (failover rate transfer).
    RateEstimate(oneshot::Sender<i64>),
    /// Seed the input-rate estimate on a newly activated standby.
    SetRateEstimate(i64, oneshot::Sender<()>),
    /// Read the immutable group-bonding fields (once, at member registration).
    GroupInfo(oneshot::Sender<GroupConnInfo>),
}

/// An async SRT connection handle. The protocol logic runs in a background task
/// that owns the [`Connection`]; this handle talks to it over channels.
pub struct Conn {
    write_tx: mpsc::Sender<WriteCmd>,
    read_rx: Mutex<mpsc::Receiver<ReadItem>>,
    stats_tx: mpsc::Sender<oneshot::Sender<Stats>>,
    /// Out-of-band runtime control (socket options, state, events).
    ctrl_tx: mpsc::Sender<CtrlCmd>,
    /// Carries the graceful-close request; the oneshot fires once the driver has
    /// drained the send buffer, emitted SHUTDOWN, and exited.
    close_tx: mpsc::Sender<oneshot::Sender<()>>,
    /// Carries an out-of-band UMSG_PEERERROR request (the code) to the driver.
    peer_error_tx: mpsc::Sender<u32>,
    socket_id: u32,
    stream_id: String,
    peer_addr: Option<SocketAddr>,
    mux: Arc<Mux>,
}

impl Conn {
    /// Spawns the driver task for `connection`, wiring it to `mux` and its
    /// inbound packet channel `inbox`. `stream_id` is the peer's advertised id on
    /// the accept (listener) side, or this side's advertised id on the dial
    /// (caller) side; `peer_addr` is the remote address — both surfaced for
    /// routing/auditing.
    pub fn start(
        connection: Connection,
        mux: Arc<Mux>,
        inbox: mpsc::Receiver<Packet>,
        socket_id: u32,
        stream_id: String,
        peer_addr: Option<SocketAddr>,
    ) -> Conn {
        let (write_tx, write_rx) = mpsc::channel(16);
        let (read_tx, read_rx) = mpsc::channel(256);
        let (stats_tx, stats_rx) = mpsc::channel(4);
        let (close_tx, close_rx) = mpsc::channel(1);
        let (peer_error_tx, peer_error_rx) = mpsc::channel(4);
        let (ctrl_tx, ctrl_rx) = mpsc::channel(8);

        let driver = driver(
            connection,
            mux.clone(),
            inbox,
            write_rx,
            read_tx,
            stats_rx,
            close_rx,
            peer_error_rx,
            ctrl_rx,
        );
        #[cfg(feature = "tracing")]
        let driver = tracing::Instrument::instrument(
            driver,
            tracing::trace_span!("connection_driver", socket_id),
        );
        tokio::spawn(driver);
        ::log::debug!("connection started: socket_id={socket_id} peer={peer_addr:?}");

        Conn {
            write_tx,
            read_rx: Mutex::new(read_rx),
            stats_tx,
            ctrl_tx,
            close_tx,
            peer_error_tx,
            socket_id,
            stream_id,
            peer_addr,
            mux,
        }
    }

    /// The SRT `streamid`. On an accepted (listener-side) connection this is the
    /// id the peer advertised in its handshake (empty if it advertised none); on
    /// a dialed (caller-side) connection it is the id this side advertised, since
    /// the listener does not echo one back.
    pub fn stream_id(&self) -> &str {
        &self.stream_id
    }

    /// The remote peer's address, if known.
    pub fn peer_addr(&self) -> Option<SocketAddr> {
        self.peer_addr
    }

    /// Returns a snapshot of the connection's statistics.
    pub async fn stats(&self) -> Option<Stats> {
        let (tx, rx) = oneshot::channel();
        self.stats_tx.send(tx).await.ok()?;
        rx.await.ok()
    }

    /// Sends `data`, returning the number of bytes accepted. Blocks until the
    /// send buffer has room.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(
            socket_id = self.socket_id,
            bytes = data.len()
        ))
    )]
    pub async fn write(&self, data: &[u8]) -> Result<usize, Error> {
        let (resp, rx) = oneshot::channel();
        self.write_tx
            .send(WriteCmd {
                data: data.to_vec(),
                mc: None,
                resp,
            })
            .await
            .map_err(|_| Error::ConnectionBroken("connection closed"))?;
        rx.await
            .map_err(|_| Error::ConnectionBroken("connection closed"))?
    }

    /// Sends `data` with per-message control overrides
    /// ([`MsgCtrl`]): a custom source timestamp, a per-message send-buffer TTL,
    /// and the in-order delivery flag. See
    /// [`Connection::write_msg_ctrl`](crate::conn::Connection::write_msg_ctrl).
    /// Like [`write`](Self::write), blocks until the send buffer has room.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(
            socket_id = self.socket_id,
            bytes = data.len()
        ))
    )]
    pub async fn write_msg_ctrl(&self, data: &[u8], mc: MsgCtrl) -> Result<usize, Error> {
        let (resp, rx) = oneshot::channel();
        self.write_tx
            .send(WriteCmd {
                data: data.to_vec(),
                mc: Some(mc),
                resp,
            })
            .await
            .map_err(|_| Error::ConnectionBroken("connection closed"))?;
        rx.await
            .map_err(|_| Error::ConnectionBroken("connection closed"))?
    }

    /// Receives the next application message, or `None` once the connection has
    /// closed and all buffered data has been read.
    pub async fn read(&self) -> Option<Vec<u8>> {
        self.read_rx.lock().await.recv().await.map(|item| item.data)
    }

    /// Receives the next application message together with its per-message read
    /// metadata ([`MsgCtrlRead`]: boundary, last-fragment sequence number, message
    /// number), or `None` once the connection has closed and all buffered data
    /// has been read. See
    /// [`Connection::read_ctrl`](crate::conn::Connection::read_ctrl).
    pub async fn read_msg_ctrl(&self) -> Option<(Vec<u8>, MsgCtrlRead)> {
        self.read_rx
            .lock()
            .await
            .recv()
            .await
            .map(|item| (item.data, item.ctrl))
    }

    /// Receives the next message, then drains any further *immediately-available*
    /// messages without waiting, appending them to `out` up to `max`. Returns the
    /// number appended (0 once the connection has closed with nothing buffered).
    ///
    /// This batches the cross-task handoff: a downstream consumer on another
    /// thread pays one wakeup per batch instead of one per message. It is
    /// latency-neutral — it blocks only for the first message and then takes only
    /// what is already queued. Cancellation-safe (the initial `recv` does not
    /// drop a message if the future is cancelled).
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(
            socket_id = self.socket_id,
            max_messages = max
        ))
    )]
    pub async fn read_batch(&self, out: &mut Vec<Vec<u8>>, max: usize) -> usize {
        if max == 0 {
            return 0;
        }
        let mut rx = self.read_rx.lock().await;
        let before = out.len();
        match rx.recv().await {
            Some(item) => out.push(item.data),
            None => return 0,
        }
        while out.len() - before < max {
            match rx.try_recv() {
                Ok(item) => out.push(item.data),
                Err(_) => break, // empty or disconnected — take what we have
            }
        }
        out.len() - before
    }

    /// Closes the connection gracefully: the driver stops accepting new writes,
    /// drains the send buffer (lingers until every packet is acknowledged or the
    /// [`linger`](crate::config::Config::linger) deadline elapses), emits an SRT SHUTDOWN so the peer tears down
    /// immediately instead of waiting for its idle timeout, and then exits.
    ///
    /// Awaits the driver's confirmation, so on return the SHUTDOWN has been put
    /// on the wire. Idempotent and safe after the peer has already closed: a
    /// second call (or a call once the driver has gone) returns promptly without
    /// error.
    ///
    /// This is the graceful teardown path — prefer it over simply dropping the
    /// [`Conn`]. A bare drop unregisters the connection immediately (cutting off
    /// the ACKs the linger needs), so it stops without sending SHUTDOWN and the
    /// peer only notices via its idle timeout. Hold the handle across
    /// `close().await` to get the clean SHUTDOWN.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(socket_id = self.socket_id))
    )]
    pub async fn close(&self) {
        ::log::debug!("closing connection: socket_id={}", self.socket_id);
        let (tx, rx) = oneshot::channel();
        if self.close_tx.send(tx).await.is_ok() {
            let _ = rx.await;
        }
    }

    /// Sends a UMSG_PEERERROR to the peer, signalling that this side hit an
    /// unrecoverable processing error (e.g. a filesystem write failure during a
    /// file transfer). The peer surfaces it once to its next
    /// [`write`](Self::write) as [`Error::PeerError`], unblocking it to retry or
    /// close. The `code` rides the control header's type-specific field; use
    /// [`PEER_ERROR_FILE_SYSTEM`](crate::errors::PEER_ERROR_FILE_SYSTEM) for
    /// filesystem errors. A no-op if the connection has already closed. Delivery
    /// is best-effort: a code submitted after a graceful close has begun is still
    /// flushed if the linger drain has not yet completed, but not guaranteed.
    pub async fn send_peer_error(&self, code: u32) {
        let _ = self.peer_error_tx.send(code).await;
    }

    /// Reads a runtime socket option. `SockOpt::StreamId` is answered locally
    /// from the cached stream id; everything else is read from the live
    /// connection. Returns [`Error::ConnectionBroken`] if the connection has
    /// closed.
    pub async fn get_option(&self, opt: SockOpt) -> Result<SockOptValue, Error> {
        if opt == SockOpt::StreamId {
            return Ok(SockOptValue::Str(self.stream_id.clone()));
        }
        let (resp, rx) = oneshot::channel();
        self.ctrl_tx
            .send(CtrlCmd::GetOption(opt, resp))
            .await
            .map_err(|_| Error::ConnectionBroken("connection closed"))?;
        rx.await
            .map_err(|_| Error::ConnectionBroken("connection closed"))?
    }

    /// Changes a runtime socket option on the live connection. Returns
    /// [`Error::ReadOnlyOption`]/[`Error::InvalidOptionValue`] for an invalid
    /// request, or [`Error::ConnectionBroken`] if the connection has closed.
    pub async fn set_option(&self, opt: SockOpt, val: SockOptValue) -> Result<(), Error> {
        let (resp, rx) = oneshot::channel();
        self.ctrl_tx
            .send(CtrlCmd::SetOption(opt, val, resp))
            .await
            .map_err(|_| Error::ConnectionBroken("connection closed"))?;
        rx.await
            .map_err(|_| Error::ConnectionBroken("connection closed"))?
    }

    /// Returns the current [`ConnState`]. Reports [`ConnState::Closed`] once the
    /// driver has exited (the control channel is gone).
    pub async fn state(&self) -> ConnState {
        let (resp, rx) = oneshot::channel();
        if self.ctrl_tx.send(CtrlCmd::State(resp)).await.is_err() {
            return ConnState::Closed;
        }
        rx.await.unwrap_or(ConnState::Closed)
    }

    /// Returns the current poll event flags
    /// ([`EVENT_IN`](crate::conn::EVENT_IN)/[`EVENT_OUT`](crate::conn::EVENT_OUT)/
    /// [`EVENT_ERR`](crate::conn::EVENT_ERR)). Reports
    /// [`EVENT_ERR`](crate::conn::EVENT_ERR) once the driver has exited.
    pub async fn events(&self) -> u32 {
        let (resp, rx) = oneshot::channel();
        if self.ctrl_tx.send(CtrlCmd::Events(resp)).await.is_err() {
            return crate::conn::EVENT_ERR;
        }
        rx.await.unwrap_or(crate::conn::EVENT_ERR)
    }

    /// Returns counter deltas and bitrates since the previous call.
    /// [`stats`](Self::stats) returns cumulative totals instead.
    pub async fn stats_interval(&self) -> Option<Stats> {
        let (resp, rx) = oneshot::channel();
        self.ctrl_tx.send(CtrlCmd::StatsInterval(resp)).await.ok()?;
        rx.await.ok()
    }

    /// Returns [`ExtendedStats`] (base stats plus IIR-8 buffer averages and the
    /// smoothed send rate). `clear` selects interval vs cumulative counters.
    pub async fn extended_stats(&self, clear: bool) -> Option<ExtendedStats> {
        let (resp, rx) = oneshot::channel();
        self.ctrl_tx
            .send(CtrlCmd::ExtendedStats(clear, resp))
            .await
            .ok()?;
        rx.await.ok()
    }

    /// Calls the callback with interval statistics every `interval`.
    /// Pass `Some(interval)` and `Some(callback)` to register, or `None` for both
    /// to unregister. A zero interval defaults to one second.
    pub async fn on_stats(
        &self,
        interval: Option<Duration>,
        callback: Option<StatsCallback>,
    ) {
        let micros = interval.map(Microseconds::from_duration);
        let _ = self.ctrl_tx.send(CtrlCmd::OnStats(micros, callback)).await;
    }

    // Group management requests are serviced by the connection driver.
    // Closed connections return `None` or `false`.

    /// The next send sequence number (group scheduling sequence).
    pub(crate) async fn sched_seq_no(&self) -> Option<Number> {
        let (resp, rx) = oneshot::channel();
        self.ctrl_tx.send(CtrlCmd::SchedSeqNo(resp)).await.ok()?;
        rx.await.ok()
    }

    /// Overrides the next send sequence to the group's scheduling sequence so
    /// all members share one sequence space. Returns `true` if applied.
    pub(crate) async fn override_snd_seq(&self, seq: Number) -> bool {
        let (resp, rx) = oneshot::channel();
        if self
            .ctrl_tx
            .send(CtrlCmd::OverrideSndSeq(seq, resp))
            .await
            .is_err()
        {
            return false;
        }
        rx.await.unwrap_or(false)
    }

    /// The sender-side acknowledged boundary (oldest unacked send seq), for the
    /// group's replay-buffer prune.
    pub(crate) async fn send_acked_seq(&self) -> Option<Number> {
        let (resp, rx) = oneshot::channel();
        self.ctrl_tx.send(CtrlCmd::SendAckedSeq(resp)).await.ok()?;
        rx.await.ok()
    }

    /// Resets the receiver to `new_seq`, aligning an idle backup link with the
    /// active link's receive progress.
    pub(crate) async fn reset_recv_state(&self, new_seq: Number) {
        let (resp, rx) = oneshot::channel();
        if self
            .ctrl_tx
            .send(CtrlCmd::ResetRecvState(new_seq, resp))
            .await
            .is_ok()
        {
            let _ = rx.await;
        }
    }

    /// The current sampled input rate (bytes/sec), snapshotted from the active
    /// link before activating a standby.
    pub(crate) async fn rate_estimate(&self) -> i64 {
        let (resp, rx) = oneshot::channel();
        if self
            .ctrl_tx
            .send(CtrlCmd::RateEstimate(resp))
            .await
            .is_err()
        {
            return 0;
        }
        rx.await.unwrap_or(0)
    }

    /// Seeds the input-rate estimate on a newly activated standby so it inherits
    /// the active link's pacing.
    pub(crate) async fn set_rate_estimate(&self, rate_bps: i64) {
        let (resp, rx) = oneshot::channel();
        if self
            .ctrl_tx
            .send(CtrlCmd::SetRateEstimate(rate_bps, resp))
            .await
            .is_ok()
        {
            let _ = rx.await;
        }
    }

    /// The immutable group-bonding fields negotiated for this connection, read
    /// once when the group manager registers it as a member.
    pub(crate) async fn group_info(&self) -> Option<GroupConnInfo> {
        let (resp, rx) = oneshot::channel();
        self.ctrl_tx.send(CtrlCmd::GroupInfo(resp)).await.ok()?;
        rx.await.ok()
    }
}

impl std::fmt::Debug for Conn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Conn")
            .field("socket_id", &self.socket_id)
            .field("stream_id", &self.stream_id)
            .field("peer_addr", &self.peer_addr)
            .finish_non_exhaustive()
    }
}

impl Drop for Conn {
    fn drop(&mut self) {
        self.mux.unregister(self.socket_id);
    }
}

/// Applies a write command — plain or per-message — to the connection.
fn apply_write(
    c: &mut Connection,
    now: crate::clock::Timestamp,
    cmd: &WriteCmd,
) -> Result<usize, Error> {
    match &cmd.mc {
        Some(mc) => c.write_msg_ctrl(now, &cmd.data, mc),
        None => c.write(now, &cmd.data),
    }
}

/// Services an out-of-band control command against the live connection.
/// `stats_cb` is the driver-local periodic-callback slot, updated by
/// [`CtrlCmd::OnStats`].
fn handle_ctrl(
    c: &mut Connection,
    now: Timestamp,
    cmd: CtrlCmd,
    stats_cb: &mut Option<StatsCallback>,
) {
    match cmd {
        CtrlCmd::GetOption(opt, resp) => {
            let _ = resp.send(c.get_option(opt));
        }
        CtrlCmd::SetOption(opt, val, resp) => {
            let _ = resp.send(c.set_option(opt, val));
        }
        CtrlCmd::State(resp) => {
            let _ = resp.send(c.conn_state());
        }
        CtrlCmd::Events(resp) => {
            let _ = resp.send(c.poll_events());
        }
        CtrlCmd::StatsInterval(resp) => {
            let _ = resp.send(c.stats(now, true));
        }
        CtrlCmd::ExtendedStats(clear, resp) => {
            let _ = resp.send(c.extended_stats(now, clear));
        }
        CtrlCmd::OnStats(interval, cb) => {
            c.set_stats_interval(interval);
            *stats_cb = cb;
        }
        CtrlCmd::SchedSeqNo(resp) => {
            let _ = resp.send(c.sched_seq_no());
        }
        CtrlCmd::OverrideSndSeq(seq, resp) => {
            let _ = resp.send(c.override_snd_seq(seq));
        }
        CtrlCmd::SendAckedSeq(resp) => {
            let _ = resp.send(c.send_acked_seq());
        }
        CtrlCmd::ResetRecvState(seq, resp) => {
            c.reset_recv_state(seq);
            let _ = resp.send(());
        }
        CtrlCmd::RateEstimate(resp) => {
            let _ = resp.send(c.rate_estimate());
        }
        CtrlCmd::SetRateEstimate(rate, resp) => {
            c.set_rate_estimate(rate);
            let _ = resp.send(());
        }
        CtrlCmd::GroupInfo(resp) => {
            let _ = resp.send(c.group_conn_info());
        }
    }
}

/// The driver loop: owns the connection, flushes its outbound packets, delivers
/// received data, and services socket / timer / application / close events.
// One receiver per application command channel (write/stats/close/peer-error/
// ctrl) plus the connection, mux, and inbox — bundling them into a struct would
// only obscure the driver's plumbing.
#[allow(clippy::too_many_arguments)]
async fn driver(
    mut c: Connection,
    mux: Arc<Mux>,
    mut inbox: mpsc::Receiver<Packet>,
    mut write_rx: mpsc::Receiver<WriteCmd>,
    read_tx: mpsc::Sender<ReadItem>,
    mut stats_rx: mpsc::Receiver<oneshot::Sender<Stats>>,
    mut close_rx: mpsc::Receiver<oneshot::Sender<()>>,
    mut peer_error_rx: mpsc::Receiver<u32>,
    mut ctrl_rx: mpsc::Receiver<CtrlCmd>,
) {
    let clk = RealClock::new();
    let mut tick = tokio::time::interval(TICK);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    // A write that could not complete immediately, retried on the next wake.
    let mut pending: Option<WriteCmd> = None;

    let mut stats_cb: Option<StatsCallback> = None;

    // Graceful-close state. `closing` is set when the application requests a
    // close — explicitly via `Conn::close()`, or implicitly by dropping the
    // handle (write channel disconnects) or the reader going away. While closing
    // we stop accepting new writes and drain the send buffer until every packet
    // is acknowledged or `linger_deadline` passes, then emit SHUTDOWN and exit.
    // `close_ack` confirms an explicit close once SHUTDOWN has been flushed.
    let mut closing = false;
    let mut close_ack: Option<oneshot::Sender<()>> = None;
    let mut linger_deadline: Option<tokio::time::Instant> = None;

    // Per-iteration budgets so a large batch can't starve the other work: any
    // leftover inbound packets, writes, or outbound packets are serviced on the
    // immediately-following pass (the loop does not sleep while work remains).
    const FLUSH_BUDGET: usize = 512;
    const WRITE_BUDGET: usize = 1024;
    const INBOX_BUDGET: usize = 1024;

    // HSv4 initiators negotiate SRT features after the handshake. Queue their
    // control packets before the first transmission pass.
    c.init_hsv4_extensions(clk.now());

    'drive: loop {
        let now = clk.now();

        // 1. Ingest queued inbound packets in a batch (process ACKs promptly so
        //    the flow window opens), rather than one packet per wakeup.
        let mut inbox_n = 0;
        let mut inbox_closed = false;
        while inbox_n < INBOX_BUDGET {
            match inbox.try_recv() {
                Ok(p) => {
                    c.handle_packet(now, p);
                    inbox_n += 1;
                }
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    inbox_closed = true;
                    break;
                }
            }
        }

        // 1b. Service any queued runtime-control commands (socket options, state,
        //     events). Drained here as well as in the select arm so a busy loop
        //     (spinning to flush a backlog) still answers them promptly.
        while let Ok(cmd) = ctrl_rx.try_recv() {
            handle_ctrl(&mut c, now, cmd, &mut stats_cb);
        }

        if let Some(stats) = c.poll_stats(now)
            && let Some(cb) = stats_cb.as_mut()
        {
            cb(stats);
        }

        // 2. Ingest queued application writes in a batch, so a pipelining app can
        //    fill the send buffer fast instead of one message per wakeup. Stops
        //    early once the send buffer is full (WouldBlock). Suspended while
        //    closing: no new data is accepted, the existing buffer just drains.
        if !closing {
            if let Some(cmd) = pending.take() {
                match apply_write(&mut c, now, &cmd) {
                    Err(Error::WouldBlock) => pending = Some(cmd),
                    other => {
                        let _ = cmd.resp.send(other);
                    }
                }
            }
            let mut writes_n = 0;
            while pending.is_none() && writes_n < WRITE_BUDGET {
                match write_rx.try_recv() {
                    Ok(cmd) => {
                        match apply_write(&mut c, now, &cmd) {
                            Err(Error::WouldBlock) => pending = Some(cmd),
                            other => {
                                let _ = cmd.resp.send(other);
                            }
                        }
                        writes_n += 1;
                    }
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        // Application dropped its write handle — close gracefully.
                        closing = true;
                        break;
                    }
                }
            }
        }

        // 3. Flush due outbound packets (catch-up paced), bounded per pass.
        let mut flushed = 0;
        while flushed < FLUSH_BUDGET {
            match c.poll_transmit(now) {
                Some(p) => {
                    if let Err(error) = mux.send(&p).await {
                        ::log::debug!(
                            "datagram send failed: peer_socket_id={} error={error}",
                            p.header.destination_socket_id
                        );
                    }
                    flushed += 1;
                }
                None => break,
            }
        }

        // 4. Deliver readable data and detect terminal closure. A peer SHUTDOWN,
        //    idle timeout, or protocol failure surfaces as Event::Closed and is a
        //    hard stop (no linger, no SHUTDOWN back — the peer is already gone).
        let mut terminated = inbox_closed;
        while let Some(ev) = c.poll_event() {
            if ev == Event::Closed {
                terminated = true;
            }
        }
        while let Some((data, ctrl)) = c.read_ctrl(now) {
            if read_tx.send(ReadItem { data, ctrl }).await.is_err() {
                // Reader gone: nothing more to deliver. Close gracefully so the
                // peer still gets a SHUTDOWN rather than hard-stopping here.
                closing = true;
                break;
            }
        }

        if terminated {
            break 'drive;
        }

        // A zero linger closes immediately; otherwise drain until acknowledged or
        // the deadline expires. Control packets precede any remaining data.
        if closing {
            let deadline = *linger_deadline
                .get_or_insert_with(|| tokio::time::Instant::now() + c.linger());
            if c.send_buffer_empty() || tokio::time::Instant::now() >= deadline {
                // Flush a peer-error queued right as the close began (the select arm
                // stops draining once closing); poll_transmit emits it ahead of the
                // SHUTDOWN because it drains the control queue first.
                while let Ok(code) = peer_error_rx.try_recv() {
                    c.queue_peer_error(now, code);
                }
                c.queue_shutdown(now);
                while let Some(p) = c.poll_transmit(now) {
                    if let Err(error) = mux.send(&p).await {
                        ::log::debug!(
                            "close datagram send failed: peer_socket_id={} error={error}",
                            p.header.destination_socket_id
                        );
                    }
                }
                break 'drive;
            }
        }

        // 6. Wait for the next event or pacing/periodic deadline. If the flush
        //    hit its budget with packets still due, poll_timeout reports a past
        //    deadline → zero wait → the loop spins to drain the remainder. While
        //    lingering, cap the wait so the drain/deadline is re-checked promptly.
        let wait = c
            .poll_timeout()
            .map(|t| Duration::from_micros((t.0 - now.0).max(0) as u64))
            .unwrap_or(Duration::from_secs(3600));
        let wait = if closing { wait.min(TICK) } else { wait };
        let sleeper = tokio::time::sleep(wait);

        tokio::select! {
            maybe_pkt = inbox.recv() => {
                match maybe_pkt {
                    Some(p) => c.handle_packet(clk.now(), p),
                    None => break 'drive, // mux gone
                }
            }
            maybe_cmd = write_rx.recv(), if !closing && pending.is_none() => {
                match maybe_cmd {
                    Some(cmd) => {
                        let now = clk.now();
                        match apply_write(&mut c, now, &cmd) {
                            Err(Error::WouldBlock) => pending = Some(cmd),
                            other => { let _ = cmd.resp.send(other); }
                        }
                    }
                    None => closing = true, // application dropped its write handle
                }
            }
            // Out-of-band runtime-control request (socket options, state, events).
            // On a dropped handle (None) close gracefully — like the write/close/
            // peer-error arms — so the channel does not stay permanently ready and
            // busy-spin the loop while a write is parked in `pending`.
            maybe_ctrl = ctrl_rx.recv(), if !closing => {
                match maybe_ctrl {
                    Some(cmd) => handle_ctrl(&mut c, clk.now(), cmd, &mut stats_cb),
                    None => closing = true, // ctrl handle dropped
                }
            }
            // Once closing, stop polling close_rx: a disconnected channel would
            // return None immediately and busy-spin. The explicit-close oneshot
            // is captured here before `closing` is set.
            maybe_close = close_rx.recv(), if !closing => {
                if let Some(tx) = maybe_close {
                    close_ack = Some(tx);
                }
                closing = true;
            }
            // On a dropped stats handle (None) close gracefully, matching the
            // sibling arms — otherwise the channel stays permanently ready and
            // would busy-spin the loop while a write is parked in `pending`.
            maybe_stats = stats_rx.recv(), if !closing => {
                match maybe_stats {
                    Some(resp) => { let _ = resp.send(c.stats(clk.now(), false)); }
                    None => closing = true, // stats handle dropped
                }
            }
            // Out-of-band peer-error request. Guarded while closing (a dropped
            // sender would otherwise busy-spin returning None). The queued
            // control packet flushes on the next loop pass (step 3).
            maybe_peer_err = peer_error_rx.recv(), if !closing => {
                match maybe_peer_err {
                    Some(code) => c.queue_peer_error(clk.now(), code),
                    None => closing = true, // application dropped its handle
                }
            }
            _ = tick.tick() => c.handle_timeout(clk.now()),
            _ = sleeper => {} // pacing/timeout wake — loop re-flushes
        }
    }

    // Confirm an explicit close() now that SHUTDOWN has been flushed and the
    // driver is exiting. A dropped receiver (caller stopped awaiting) is fine.
    if let Some(tx) = close_ack {
        let _ = tx.send(());
    }
}
